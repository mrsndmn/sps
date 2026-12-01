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
