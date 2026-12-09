"""Remove duplicate and surplus checkpoint files from published run folders.

A plan names every file it would delete or replace by a symlink and changes nothing;
applying the plan re-checks each file against the plan first.
"""
import argparse
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.environment import COMMON_ROOT
from experiments.paper_reproduction import PaperSPS, TrainSPS
from experiments.standard_8k import Standard8k
from training.checkpoint_files import ENDPOINT_NAMES, link_alias
from training.checkpointing import (
    MAX_CHECKPOINTS,
    _CHECKPOINT_RE,
    is_final_checkpoint_path,
    pending_milestone_step,
    surplus_snapshots,
)

# Launcher bookkeeping, caches and reports are not run folders.
SKIPPED = frozenset({
    "in_progress", "failed", ".launch-locks", "code", "hf", "dependencies", "nltk_data",
    "toolchain", "reports", "report", "outputs", "submissions", "submission-intents",
    "rejected-submissions",
})
_MILESTONE = re.compile(r"(?:latest|best|embedding_best|stage_endpoint|adaptation_final|draft_final|final|step_\d+)\.pt")
_CHUNK = 16 << 20


def checkpoint_files(root):
    """Regular checkpoint files below ``root``, grouped by folder."""
    grouped = defaultdict(list)
    for directory, subdirectories, files in os.walk(root):
        if Path(directory) == root:
            subdirectories[:] = [name for name in subdirectories if name not in SKIPPED]
        for name in files:
            path = Path(directory, name)
            if (_MILESTONE.fullmatch(name) or _CHECKPOINT_RE.match(name) or name == "ckpt.pt") and not path.is_symlink():
                grouped[Path(directory)].append(path)
    return grouped


def pinned_tokens():
    """Token counts of the snapshots that cross-run comparisons evaluate, per run folder."""
    pins = {}
    for run in Standard8k.experiment_configs() + PaperSPS.experiment_configs():
        target = getattr(run.recipe, "comparison_tokens", None) if isinstance(run, TrainSPS) else None
        if target:
            tokens_per_iter = run.recipe.global_batch_size * run.recipe.block_size
            milestone = pending_milestone_step(target, tokens_per_iter, 0)
            pins[str(Path(run.output).resolve())] = (milestone * tokens_per_iter,)
    return pins


def recorded_state(path):
    """What a checkpoint records as its training state, or None when it records no step."""
    try:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        return None
    if not isinstance(state, dict) or "step" not in state or torch.is_tensor(state["step"]):
        return None
    return tuple(json.dumps(state.get(key), sort_keys=True, default=str) for key in ("step", "best", "stage"))


def identical_states(left, right):
    """Whether two checkpoints hold the same pickle and the same tensor bytes.

    Entry names start with the archive's own file name, so they are compared without it.
    """
    with zipfile.ZipFile(left) as first, zipfile.ZipFile(right) as second:
        one = {info.filename.split("/", 1)[1]: info.filename for info in first.infolist()}
        two = {info.filename.split("/", 1)[1]: info.filename for info in second.infolist()}
        if set(one) != set(two):
            return False
        for short in sorted(one):
            with first.open(one[short]) as a, second.open(two[short]) as b:
                while True:
                    x, y = a.read(_CHUNK), b.read(_CHUNK)
                    if x != y:
                        return False
                    if not x:
                        break
    return True


def _entry(op, path, root, **extra):
    status = path.stat()
    return dict(op=op, path=str(path.relative_to(root)), size=status.st_size, mtime_ns=status.st_mtime_ns, **extra)


def build_plan(root, workers=8, log=print):
    """Files to delete or replace by a symlink below ``root``, with nothing changed."""
    root = Path(root)
    pins = pinned_tokens()
    folders = checkpoint_files(root)
    paths = [path for files in folders.values() for path in files]
    with ProcessPoolExecutor(workers) as pool:
        states = dict(zip(paths, pool.map(recorded_state, paths, chunksize=2)))
    actions, checks, skipped, unfinished = [], [], [], []
    for folder, files in sorted(folders.items()):
        log(f"{folder.relative_to(root)}: {len(files)} checkpoint files")
        if any(_CHECKPOINT_RE.match(path.name) or path.name == "ckpt.pt" for path in files):
            if not any(is_final_checkpoint_path(path) for path in files):
                unfinished.append(str(folder.relative_to(root)))
                continue
            surplus = surplus_snapshots(folder, MAX_CHECKPOINTS, pinned=pins.get(str(folder.resolve()), ()))
            actions += [_entry("unlink", path, root) for path in surplus]
            log("  keep " + " ".join(sorted(path.name for path in files if path not in surplus)))
            continue
        groups = defaultdict(list)
        for path in files:
            groups[states[path]].append(path)
        for state, members in groups.items():
            endpoints = [path for path in members if path.name in ENDPOINT_NAMES]
            if state is None or len(members) < 2 or not endpoints:
                continue
            endpoint = min(endpoints, key=lambda path: ENDPOINT_NAMES.index(path.name))
            checks += [(endpoint, path) for path in members if path is not endpoint]
    kept = []
    with ThreadPoolExecutor(workers) as pool:
        for (endpoint, path), same in zip(checks, pool.map(lambda pair: identical_states(*pair), checks)):
            if same:
                actions.append(_entry("link", path, root, target=endpoint.name,
                                      target_size=endpoint.stat().st_size, target_mtime_ns=endpoint.stat().st_mtime_ns))
            else:
                kept.append(_entry("kept", path, root))
                log(f"kept, differs from its endpoint: {path}")
    return dict(root=str(root), limit=MAX_CHECKPOINTS, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                actions=actions, kept=kept, skipped=list(SKIPPED), unfinished=unfinished)


def apply_plan(root, plan, journal=None):
    """Carry out a plan; return the actions done and the ones refused because a file changed."""
    root = Path(root)
    if plan["root"] != str(root):
        raise SystemExit(f"Plan was made for {plan['root']}, not {root}")
    done, refused = [], []
    for entry in plan["actions"]:
        path = root / entry["path"]
        reason = None
        status = path.lstat() if path.is_symlink() or path.exists() else None
        if status is None or path.is_symlink() or not path.is_file():
            reason = "missing or not a regular file"
        elif (status.st_size, status.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            reason = "changed since the plan"
        elif entry["op"] == "link":
            target = path.parent / entry["target"]
            status = target.stat() if target.is_file() else None
            if status is None or (status.st_size, status.st_mtime_ns) != (entry["target_size"], entry["target_mtime_ns"]):
                reason = "target changed since the plan"
        if reason:
            refused.append(dict(entry, reason=reason))
        elif entry["op"] == "unlink":
            path.unlink()
            done.append(entry)
        else:
            link_alias(path.parent / entry["target"], path)
            done.append(entry)
        if journal is not None:
            with open(journal, "a") as stream:
                stream.write(json.dumps(dict(entry, result=reason or "done")) + "\n")
    return done, refused


def summary(plan):
    """One line per top-level folder with what the plan deletes, links and keeps."""
    rows = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for entry in plan["actions"] + plan["kept"]:
        family = entry["path"].split(os.sep, 1)[0]
        rows[family][entry["op"]][0] += 1
        rows[family][entry["op"]][1] += entry["size"]
    lines = []
    for family, groups in sorted(rows.items(), key=lambda item: -sum(size for count, size in item[1].values())):
        cells = [f"{op} {count} ({size / 1e9:.1f} GB)" for op, (count, size) in sorted(groups.items())]
        lines.append(f"{family:38s} " + ", ".join(cells))
    linked = sum(entry["size"] for entry in plan["actions"] if entry["op"] == "link")
    unlinked = sum(entry["size"] for entry in plan["actions"] if entry["op"] == "unlink")
    lines.append(f"total: delete {unlinked / 1e9:.1f} GB, replace by symlinks {linked / 1e9:.1f} GB, "
                 f"kept {sum(entry['size'] for entry in plan['kept']) / 1e9:.1f} GB, "
                 f"unfinished folders skipped {len(plan['unfinished'])}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=COMMON_ROOT)
    parser.add_argument("--plan", type=Path, help="write the plan to this file and change nothing")
    parser.add_argument("--apply", type=Path, help="apply a plan written earlier")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if (args.plan is None) == (args.apply is None):
        parser.error("pass exactly one of --plan FILE and --apply FILE")
    if args.plan is not None:
        plan = build_plan(args.root, args.workers)
        args.plan.write_text(json.dumps(plan, indent=1))
        print(summary(plan), flush=True)
    else:
        plan = json.loads(args.apply.read_text())
        journal = args.apply.with_name(args.apply.stem + ".applied.jsonl")
        done, refused = apply_plan(args.root, plan, journal)
        freed = sum(entry["size"] for entry in done) / 1e9
        print(f"done {len(done)} actions freeing {freed:.1f} GB; refused {len(refused)}; journal {journal}", flush=True)
        for entry in refused:
            print(f"refused {entry['path']}: {entry['reason']}", flush=True)


if __name__ == "__main__":
    main()
