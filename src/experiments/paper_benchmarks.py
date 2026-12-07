"""Serial evaluation of each final zero-window paper SPS checkpoint."""
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch
from experiments.paper_reproduction import PaperSPS, TrainSPS


@dataclass(frozen=True)
class Benchmark:
    name: str
    repo: str
    revision: str
    file: str
    count: int
    metric: str
    examples_file: str = ""
    shots: int = 0

    def path(self, filename=None):
        folder = "datasets--" + self.repo.replace("/", "--")
        return HF_HOME / "hub" / folder / "snapshots" / self.revision / (filename or self.file)


def paper_tasks():
    """The fixed benchmark protocol shared by every arm scored on this harness."""
    return (
        Benchmark("arc_easy", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                  "ARC-Easy/test-00000-of-00001.parquet", 2376, "acc_norm"),
        Benchmark("hellaswag", "Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76",
                  "data/validation-00000-of-00001.parquet", 10042, "acc_norm"),
        Benchmark("lambada_openai", "EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4",
                  "default/test/default.parquet", 5153, "acc"),
        Benchmark("mmlu", "cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe",
                  "all/test-00000-of-00001.parquet", 14042, "acc", "all/dev-00000-of-00001.parquet", 5),
        Benchmark("gsm8k", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
                  "main/test-00000-of-00001.parquet", 1319, "exact_match_strict",
                  "main/train-00000-of-00001.parquet", 5),
    )


@dataclass(frozen=True)
class PaperBenchmarks:
    training: TrainSPS
    tasks: tuple[Benchmark, ...]
    context: int = 4096
    generation_tokens: int = 256
    chunk_size: int = 64
    runtime_commit: str = "94f7e11b17c2290beb00d8d97600dce9487f7d61"
    architecture: str = "PaperSPSForCausalLM"
    script: ClassVar[str] = "scripts/evaluation/paper_benchmarks.py"

    @property
    def name(self):
        return self.training.name

    @property
    def root(self) -> Path:
        return self.training.corpus.data_root

    @property
    def runtime(self) -> Path:
        return self.root / "vllm-runtime"

    @property
    def model(self):
        return self.root / "vllm" / self.name

    @property
    def output(self):
        return self.root / "benchmarks" / "base-v1" / self.name

    @classmethod
    def experiment_configs(cls):
        return [cls(run, paper_tasks()) for run in PaperSPS.experiment_configs()
                if isinstance(run, TrainSPS) and run.name in ("s", "m", "xl-4x4")]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, "eval", cls.script, (run.name,))


@dataclass(frozen=True)
class BaseModelBenchmarks:
    """Score a pinned pretrained checkpoint under the unchanged paper protocol."""

    name: str
    model: Path
    root: Path
    tasks: tuple[Benchmark, ...]
    architecture: str
    context: int = 4096
    generation_tokens: int = 256
    chunk_size: int = 64
    runtime_commit: str = "94f7e11b17c2290beb00d8d97600dce9487f7d61"
    script: ClassVar[str] = "scripts/evaluation/paper_benchmarks.py"
    runtime: ClassVar[Path] = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"

    @property
    def output(self):
        return self.root / "benchmarks" / "base-v1" / self.name

    @classmethod
    def experiment_configs(cls):
        base = HF_HOME / "hub/models--Qwen--Qwen3-1.7B-Base/snapshots"
        return [cls("qwen3-1.7b-base", base / "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
                    COMMON_ROOT / "qwen3-base-paper-benchmarks-v1", paper_tasks(), "Qwen3ForCausalLM")]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, "eval", cls.script, (run.name,))
