"""MTP continuation of the trained Qwen3 slot projection arms."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch
from experiments.paper_benchmarks import PaperBenchmarks
from experiments.qwen_adapter_run import family_config as parent
from experiments.qwen_slot import SlotBench


@dataclass(frozen=True)
class SlotMTPRun:
    mode: str
    phase: str
    gpus: int
    steps: int
    dependency: str | None
    horizons: int = 4
    batch: int = 256
    context: int = 512
    stage_fraction: float = 0.2
    embed_lr: float = 1e-2
    sps_lr: float = 1e-5
    betas: tuple = (0.9, 0.95)
    decay: float = 0.01
    clip: float = 1.0
    seed: int = 1337
    interval: int = 128
    val_rows: int = 32
    backend: str = "flex_attention"
    timeout_hours: float = 36.0
    sweep_rows: int = 96
    sweep_tokens: int = 128
    source: str = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
    train_sha: str = "4e0d20d2154361cc2bf8b22ecc2f3216297ba85d1988c014b888ef192446396d"
    parent_shas: ClassVar = {
        "q_sps": "6b065309fa072e6afb24920ceb391a0c3414f45388a8534df195753371e0c05f",
        "qkv_sps": "f2ec092a1a49a3b4c70c903b572402e8b2f34de24118c6290a1e67cfff9ec025",
    }
    root: ClassVar = COMMON_ROOT / "qwen3-base-slot-mtp-v1"
    data: ClassVar = COMMON_ROOT / "qwen3-base-1.7b-ce-50k/runs/data"
    runtime: ClassVar = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
    script: ClassVar = "scripts/adaptation/qwen_slot_mtp.py"

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B-Base/snapshots" / self.source

    @property
    def parent_export(self):
        return (
            COMMON_ROOT / "qwen3-base-slot-projections-v1" / self.mode / "train" / "model"
        )

    @property
    def output(self):
        return self.root / self.mode / self.phase

    @property
    def stage_steps(self):
        return round(self.steps * self.stage_fraction)

    def benchmarks(self):
        template = PaperBenchmarks.experiment_configs()[0]
        return SlotBench(
            self.mode,
            self.root / self.mode / "train" / "model",
            template.tasks,
            template.context,
            template.generation_tokens,
            template.chunk_size,
            template.runtime_commit,
        )

    @classmethod
    def experiment_configs(cls):
        return [
            cls(mode, phase, gpus, steps, dependency)
            for mode in ("q_sps", "qkv_sps")
            for phase, gpus, steps, dependency in (
                ("probe", 8, 8, None),
                ("train", 8, 3277, "probe"),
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
