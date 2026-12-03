"""Qwen3-1.7B zero-window SPS projection comparisons."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch
from experiments.paper_benchmarks import PaperBenchmarks
from experiments.qwen_adapter_run import family_config as parent


@dataclass(frozen=True)
class SlotRun:
    mode: str
    phase: str
    gpus: int
    steps: int
    dependency: str | None
    batch: int = 256
    context: int = 512
    start_row: int = parent.START * 32
    lr: float = 1e-5
    betas: tuple = (0.9, 0.95)
    decay: float = 0.01
    clip: float = 1.0
    kd_weight: float = 0.5
    temperature: float = 1.0
    seed: int = 1337
    interval: int = 128
    source: str = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
    train_sha: str = "4e0d20d2154361cc2bf8b22ecc2f3216297ba85d1988c014b888ef192446396d"
    root: ClassVar = COMMON_ROOT / "qwen3-base-slot-projections-v1"
    data: ClassVar = COMMON_ROOT / "qwen3-base-1.7b-ce-50k/runs/data"
    runtime: ClassVar = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
    script: ClassVar = "scripts/adaptation/qwen_slot.py"

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B-Base/snapshots" / self.source

    @property
    def output(self):
        return self.root / self.mode / self.phase

    @classmethod
    def experiment_configs(cls):
        return [
            cls(mode, phase, gpus, steps, dependency)
            for mode in ("q_sps", "qkv_sps")
            for phase, gpus, steps, dependency in (
                ("probe", 4, 1, None),
                ("train", 4, 3277, "probe"),
                ("eval", 1, 3277, "train"),
            )
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.mode, run.phase, cls.script, (run.mode, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": parent.SUITE}

    def benchmarks(self):
        template = PaperBenchmarks.experiment_configs()[0]
        return SlotBench(
            self.mode,
            self.root / self.mode / "train/model",
            template.tasks,
            template.context,
            template.generation_tokens,
            template.chunk_size,
            template.runtime_commit,
        )


@dataclass(frozen=True)
class SlotBench:
    name: str
    model: Path
    tasks: tuple
    context: int
    generation_tokens: int
    chunk_size: int
    runtime_commit: str
