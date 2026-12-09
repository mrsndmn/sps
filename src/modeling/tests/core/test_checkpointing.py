from __future__ import annotations

from pathlib import Path

import torch

from training.checkpointing import (
    MAX_CHECKPOINTS,
    CheckpointManager,
    ROLLING_CHECKPOINT_NAME,
    keep_evenly_spaced,
    latest_checkpoint_path,
    prune_snapshots,
)


def _snapshot(path: Path, tokens: int, suffix: str = "") -> None:
    _touch(path / f"ckpt_tokens_{tokens}{suffix}.pt")


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint")


def test_latest_checkpoint_path_excludes_final_and_ignores_ckpt_alias(tmp_path: Path) -> None:
    _touch(tmp_path / "ckpt.pt")
    _touch(tmp_path / "ckpt_tokens_18000248832_pre_decay.pt")
    _touch(tmp_path / "ckpt_tokens_28001697792.pt")
    _touch(tmp_path / "ckpt_tokens_40000000000_final.pt")

    assert latest_checkpoint_path(tmp_path) == tmp_path / "ckpt_tokens_28001697792.pt"


def test_checkpoint_manager_resolves_explicit_filename(tmp_path: Path) -> None:
    _touch(tmp_path / "ckpt_tokens_28001697792.pt")
    manager = CheckpointManager(str(tmp_path), save_every=100)

    assert manager.resolve_checkpoint_path("ckpt_tokens_28001697792") == str(
        tmp_path / "ckpt_tokens_28001697792.pt"
    )


def test_save_checkpoint_does_not_write_ckpt_alias(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.ByteTensor([0]))
    manager = CheckpointManager(str(tmp_path), save_every=100)

    saved_path = manager.save_checkpoint(
        model_state={"weight": torch.tensor([1.0])},
        optimizer_state={},
        model_args={},
        iter_num=1,
        best_val_loss=1.0,
        tokens_seen=100,
        config={},
        wandb_run_id="run",
        next_eval_tokens=200,
    )

    assert saved_path == str(tmp_path / "ckpt_tokens_100.pt")
    assert (tmp_path / "ckpt_tokens_100.pt").exists()
    assert not (tmp_path / "ckpt.pt").exists()


def test_rolling_save_writes_ckpt_alias_only(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.ByteTensor([0]))
    manager = CheckpointManager(str(tmp_path), save_every=1_000_000_000, rolling_save_every=100_000_000)

    saved_path = manager.save_checkpoint(
        model_state={"weight": torch.tensor([1.0])},
        optimizer_state={},
        model_args={},
        iter_num=5,
        best_val_loss=1.0,
        tokens_seen=500_000_000,
        config={},
        wandb_run_id="run",
        is_rolling=True,
    )

    assert saved_path == str(tmp_path / ROLLING_CHECKPOINT_NAME)
    assert (tmp_path / "ckpt.pt").exists()
    # Rolling save must not create a named snapshot, and must advance only the
    # rolling cadence (not the named save_every cadence).
    assert not list(tmp_path.glob("ckpt_tokens_*.pt"))
    assert manager.last_rolling_save_tokens == 500_000_000
    assert manager.last_save_tokens == 0


def test_should_save_rolling_cadence_and_decay_gating() -> None:
    manager = CheckpointManager(
        "unused",
        save_every=1_000_000_000,
        rolling_save_every=100_000_000,
        decay_start_tokens=1_000_000_000,
        tokens_per_iter=1,
    )
    assert manager.should_save_rolling(50_000_000, iter_num=0) is False  # iter 0 never saves
    assert manager.should_save_rolling(50_000_000, iter_num=10) is False  # < cadence
    assert manager.should_save_rolling(100_000_000, iter_num=10) is True  # reached cadence
    manager.last_rolling_save_tokens = 100_000_000
    assert manager.should_save_rolling(150_000_000, iter_num=20) is False  # since last < cadence
    # Decay phase: keep current (named-only) behavior — no rolling refresh.
    assert manager.should_save_rolling(1_000_000_000, iter_num=99) is False
    assert manager.should_save_rolling(1_500_000_000, iter_num=99) is False


def test_resolve_prefers_rolling_pre_decay_and_named_in_decay(tmp_path: Path) -> None:
    _touch(tmp_path / "ckpt.pt")
    _touch(tmp_path / "ckpt_tokens_1000000000.pt")  # a 1B named snapshot
    decay_start = 18_000_000_000

    # Pre-decay: latest named (1B) is below decay start, so the rolling file wins.
    manager = CheckpointManager(str(tmp_path), save_every=1_000_000_000, decay_start_tokens=decay_start)
    assert manager.resolve_checkpoint_path() == str(tmp_path / "ckpt.pt")

    # Once a named checkpoint reaches the decay phase, it is the more advanced one.
    _touch(tmp_path / "ckpt_tokens_18000248832_pre_decay.pt")
    assert manager.resolve_checkpoint_path() == str(tmp_path / "ckpt_tokens_18000248832_pre_decay.pt")


def test_resolve_falls_back_to_named_without_rolling(tmp_path: Path) -> None:
    _touch(tmp_path / "ckpt_tokens_1000000000.pt")
    manager = CheckpointManager(str(tmp_path), save_every=1_000_000_000, decay_start_tokens=18_000_000_000)
    assert manager.resolve_checkpoint_path() == str(tmp_path / "ckpt_tokens_1000000000.pt")


def test_keep_evenly_spaced_prefers_even_gaps_and_keeps_anchors() -> None:
    assert keep_evenly_spaced([10, 20, 50, 60], 2, (), 70) == [20, 50]
    assert keep_evenly_spaced([10, 20, 50, 60], 3, (20,), 80) == [20, 50, 60]
    assert keep_evenly_spaced([10, 20], 5, (), 30) == [10, 20]


def test_prune_keeps_the_limit_with_snapshots_evenly_spaced(tmp_path: Path) -> None:
    for tokens in range(10, 160, 10):
        _snapshot(tmp_path, tokens)
    _snapshot(tmp_path, 165, "_pre_decay")
    _snapshot(tmp_path, 180, "_final")
    _touch(tmp_path / ROLLING_CHECKPOINT_NAME)

    prune_snapshots(tmp_path, MAX_CHECKPOINTS)

    names = {path.name for path in tmp_path.iterdir()}
    assert len(names) == MAX_CHECKPOINTS
    assert {"ckpt_tokens_165_pre_decay.pt", "ckpt_tokens_180_final.pt"} <= names
    plain = sorted(int(name[12:-3]) for name in names if name[12:-3].isdigit())
    assert plain == [20, 40, 60, 90, 120, 150]


def test_prune_counts_the_rolling_file_and_spares_the_resume_point(tmp_path: Path) -> None:
    for tokens in range(10, 90, 10):
        _snapshot(tmp_path, tokens)
    _touch(tmp_path / ROLLING_CHECKPOINT_NAME)

    prune_snapshots(tmp_path, 5, end=100)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "ckpt.pt", "ckpt_tokens_20.pt", "ckpt_tokens_40.pt", "ckpt_tokens_60.pt", "ckpt_tokens_80.pt"
    ]


def test_prune_keeps_pinned_snapshots(tmp_path: Path) -> None:
    free, pinned = tmp_path / "free", tmp_path / "pinned"
    for folder in (free, pinned):
        for tokens in (10, 100, 130, 135):
            _snapshot(folder, tokens)
        _snapshot(folder, 140, "_final")

    prune_snapshots(free, 4)
    prune_snapshots(pinned, 4, pinned=(130,))

    assert "ckpt_tokens_130.pt" not in {path.name for path in free.iterdir()}
    assert sorted(path.name for path in pinned.iterdir()) == [
        "ckpt_tokens_100.pt", "ckpt_tokens_130.pt", "ckpt_tokens_135.pt", "ckpt_tokens_140_final.pt"
    ]


def test_saving_the_final_checkpoint_prunes_to_the_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.ByteTensor([0]))
    for tokens in (100, 200, 300, 400):
        _snapshot(tmp_path, tokens)
    _touch(tmp_path / ROLLING_CHECKPOINT_NAME)
    manager = CheckpointManager(str(tmp_path), save_every=100, max_checkpoints=3)

    manager.save_checkpoint(
        model_state={"weight": torch.tensor([1.0])},
        optimizer_state={},
        model_args={},
        iter_num=5,
        best_val_loss=1.0,
        tokens_seen=500,
        config={},
        wandb_run_id="run",
        is_final=True,
    )

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "ckpt_tokens_200.pt", "ckpt_tokens_400.pt", "ckpt_tokens_500_final.pt"
    ]
