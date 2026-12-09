"""Checkpoint files: one training state is stored once and linked under its other names."""

import re
from pathlib import Path

import torch

# A state saved under one of these names is the real file and every other name that
# receives the same state is a symlink to it. These names are never rewritten once
# their step is reached, so a later save of a mutable name cannot change what they hold.
ENDPOINT_NAMES = ("final.pt", "stage_endpoint.pt", "adaptation_final.pt", "draft_final.pt")
_STEP_NAME = re.compile(r"step_\d+\.pt")


def write_state(state, path):
    """Save ``state`` so that a symlink at ``path`` is replaced, never written through."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def link_alias(target, alias):
    """Make ``alias`` a symlink to the sibling file ``target``; whatever ``alias`` was is gone."""
    alias = Path(alias)
    temporary = alias.with_name(alias.name + ".tmp")
    if temporary.is_symlink() or temporary.exists():
        temporary.unlink()
    temporary.symlink_to(Path(target).name)
    temporary.replace(alias)


def milestone_names(step, improved, frozen, *, steps=None, transition=None, eval_steps=()):
    """File names that receive the checkpoint of the milestone reached at ``step``."""
    names = ["embedding_best.pt" if frozen else "best.pt"] if improved else []
    names.append("latest.pt")
    if step == transition:
        names.append("stage_endpoint.pt")
    if step in eval_steps:
        names.append(f"step_{step}.pt")
    if step == steps:
        names.append("final.pt")
    return names


def write_milestone(state, directory, names):
    """Write the checkpoint of one milestone under every name in ``names``.

    An endpoint name, when the milestone has one, holds the real file and the other
    names become symlinks to it. A milestone without an endpoint name rewrites each
    of its names, because a name such as ``best.pt`` may still be replaced at a later
    milestone and must not be followed by the resumable ``latest.pt``.
    """
    directory = Path(directory)
    names = list(names)
    endpoint = next((name for name in ENDPOINT_NAMES if name in names), None)
    if endpoint is None:
        endpoint = next((name for name in names if _STEP_NAME.fullmatch(name)), None)
    if endpoint is None:
        for name in names:
            write_state(state, directory / name)
        return None
    write_state(state, directory / endpoint)
    for name in names:
        if name != endpoint:
            link_alias(endpoint, directory / name)
    return endpoint
