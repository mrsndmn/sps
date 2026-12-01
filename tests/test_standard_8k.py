from experiments.standard_8k import Standard8k, StandardTrain
from experiments.paper import recipes
from orchestration.named.registry import family_runs


def test_catalog_budgets_and_comparison_stream():
    runs = Standard8k.experiment_configs()
    corpus = runs[0]
    assert tuple(f for part in corpus.parts for f in part.files) == corpus.extra_files
    assert len(set(corpus.files)) == len(corpus.files)
    assert set(family_runs("standard-8k")) == {(r.name, r.phase) for r in runs}
    expected_billions = {"s": 26.494, "m": 28.325, "xl": 30.827}
    for run in runs:
        assert run.script == Standard8k.script and run.family == Standard8k.family
        if isinstance(run, StandardTrain):
            r = recipes[run.recipe.name]
            assert r.architecture == "standard" and r.block_size == 8192
            assert r.global_batch_size * r.block_size == 393216
            assert r.global_batch_size % (run.num_gpus * r.micro_batch_size) == 0
            assert r.max_tokens % 393216 == 0
            assert abs(r.max_tokens / 1e9 - expected_billions[run.name.split("-")[0]]) < .001
            assert r.comparison_length == 4096 and r.validation_batch_sequences == 24
            assert r.validation_file == str(corpus.prefix / "val.bin")
            assert (r.stop_after_steps == 8) == (run.phase == "probe")


def test_comparison_checkpoint_is_not_rewritten_on_resume():
    from training.checkpointing import pending_milestone_step

    batch = 393216
    target = 20_000_000_000
    step = pending_milestone_step(target, batch, 0)
    assert (step - 1) * batch < target <= step * batch
    assert pending_milestone_step(target, batch, step - 1) == step
    assert pending_milestone_step(target, batch, step) is None
    assert pending_milestone_step(None, batch, 0) is None


def test_auto_resume_keeps_milestone_across_a_rolling_replace(tmp_path):
    import os
    from training.checkpointing import CheckpointManager, retain_milestone_checkpoint

    manager = CheckpointManager(str(tmp_path), save_every=100, decay_start_tokens=900)
    rolling = tmp_path / "ckpt.pt"
    rolling.write_bytes(b"older")
    (tmp_path / "ckpt_tokens_100.pt").write_bytes(b"regular")
    pending = tmp_path / "ckpt.pt.tmp"
    pending.write_bytes(b"milestone")
    os.replace(pending, rolling)
    # Recover after a crash between the rolling replace and creation of the permanent name.
    retain_milestone_checkpoint(manager.resolve_checkpoint_path(), tmp_path, 200)
    retain_milestone_checkpoint(manager.resolve_checkpoint_path(), tmp_path, 200)
    pending.write_bytes(b"later")
    os.replace(pending, rolling)
    assert (tmp_path / "ckpt_tokens_200.pt").read_bytes() == b"milestone"
    assert manager.resolve_checkpoint_path() == str(rolling)
