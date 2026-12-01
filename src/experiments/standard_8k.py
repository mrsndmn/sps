"""Full-attention controls with the training FLOP budgets of the paper SPS runs."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from experiments.environment import COMMON_ROOT
from experiments.paper_models import MRun, PaperRun, XLRun
from experiments.paper_reproduction import PaperSPS, PrepareFineWeb, TokenizePart, TrainSPS
from plotting.flops import _forward_flops


@dataclass(frozen=True, kw_only=True)
class Standard8k(PaperSPS):
    family = "standard-8k"
    script = "scripts/pilot/standard_8k.py"

    @classmethod
    def experiment_configs(cls):
        original = PaperSPS.experiment_configs()[0]
        corpus = StandardCorpus(name="data", num_gpus=1, prefix=original.output,
                                prefix_files=original.files)
        runs = [corpus, *corpus.parts]
        for size, model, micro, nodes, warmup in (
            ("s", PaperRun, 3, 1, 50_000_000),
            ("m", MRun, 2, 1, 100_000_000),
            ("xl", XLRun, 1, 4, 100_000_000),
        ):
            run = StandardTrain(name=size, corpus=corpus, model=model, micro_batch_size=micro,
                                num_nodes=nodes, num_gpus=4 * nodes, warmup_tokens=warmup,
                                chunk_size_units=1024, validation_batch_sequences=24,
                                ddp_timeout_seconds=900)
            runs.extend((replace(run, name=size + "-probe", stop_after_steps=8), run))
        return runs


@dataclass(frozen=True, kw_only=True)
class StandardCorpus(PrepareFineWeb, Standard8k):
    require_prepared_inputs = True
    data_root: Path = COMMON_ROOT / "standard-8k"
    extra_files: tuple[str, ...] = tuple(f"sample/100BT/{i:03}_00003.parquet" for i in range(9))

    @property
    def parts(self):
        return [StandardPart(name=f"part-{i}", corpus=self, files=(file,), num_gpus=1)
                for i, file in enumerate(self.extra_files, 1)]


@dataclass(frozen=True, kw_only=True)
class StandardPart(TokenizePart, Standard8k):
    pass


@dataclass(frozen=True, kw_only=True)
class StandardRecipe(PaperRun):
    global_batch_size: int = 48
    comparison_tokens: int = 20_000_000_000
    comparison_length: int = 4096
    validation_file: str


@dataclass(frozen=True, kw_only=True)
class StandardTrain(TrainSPS, Standard8k):
    @property
    def phase(self):
        return "probe" if self.stop_after_steps else "train"

    @property
    def recipe(self):
        base = self.model(name=f"standard_8k_{self.name}", architecture="standard",
                          tags=("standard", "8k", self.name))
        # SPS has two backbone slots per token, both attending the persistent history at w=0.
        dims = (base.n_layer, base.hidden_size)
        sps = _forward_flops(*dims, pass_mult=2, score_mult=2, context=base.block_size)
        standard = _forward_flops(*dims, pass_mult=1, score_mult=1, context=2 * base.block_size)
        recipe = StandardRecipe(**asdict(base), validation_file=str(self.corpus.prefix / "val.bin"))
        batch = recipe.global_batch_size * 2 * base.block_size
        budget = round(base.max_tokens * sps / standard / batch) * batch
        return replace(recipe, block_size=2 * base.block_size, max_tokens=budget,
                       warmup_tokens=round(self.warmup_tokens * budget / base.max_tokens),
                       lr_decay_tokens=round(base.lr_decay_tokens * budget / base.max_tokens),
                       micro_batch_size=self.micro_batch_size, chunk_size_units=self.chunk_size_units,
                       validation_batch_sequences=self.validation_batch_sequences, distributed_validation=True,
                       ddp_timeout_seconds=self.ddp_timeout_seconds, stop_after_steps=self.stop_after_steps)
