"""Anchored drafting on the from-scratch causal and SPS transformers."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT
from experiments.launch import Launch

ARTIFACTS = COMMON_ROOT
DATA = ARTIFACTS / "paper-sps-scale-reproduction/data/fineweb-edu"
CHECKPOINTS = {
    "ar": ARTIFACTS / "standard-8k/out/standard_8k_xl/ckpt_tokens_30826954752_final.pt",
    "sps": ARTIFACTS
    / "paper-sps-scale-reproduction/out/repro_xl-4x4_sps_w0_20b/ckpt_tokens_20000145408_final.pt",
}
DATA_BYTES = {"train": 51676277206, "val": 528653082}
# Two ranks share each step, so a rank takes twice the rows of the first runs on
# four ranks and the full run needs twice their time.
PHASES = (("probe", 8, 0.75), ("train", 300, 4.0))
# The attention weights whose copies the draft trains: the fused query, key and
# value projection of every block, or that projection and the output projection.
# These models have no attention norms, so `qkvon` is the trainable set of Orthrus.
TRAINABLE = ("qkv", "qkvon")


@dataclass(frozen=True)
class DraftProbe:
    arm: str
    phase: str
    steps: int
    timeout_hours: float
    trainable: str = "qkv"
    # One instance of two GPUs: four are not available in the cluster.
    nodes: int = 1
    gpus: int = 2
    horizons: int = 8
    anchors: int = 128
    batch: int = 64
    group: int = 4
    context: int = 2048
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    decay: float = 0.0
    warmup: float = 0.05
    clip: float = 1.0
    seed: int = 1337
    interval: int = 25
    val_rows: int = 32
    chunk: int = 256
    data_bytes: tuple[int, ...] = (51676277206, 528653082)
    root: ClassVar = COMMON_ROOT / "sps-xl-anchored-v1"
    script: ClassVar = "scripts/adaptation/sps_xl_anchors.py"

    @property
    def name(self):
        # The first cells keep their names; a cell with more trainable weights says so.
        return self.arm if self.trainable == "qkv" else f"{self.trainable}-{self.arm}"

    @property
    def checkpoint(self):
        return CHECKPOINTS[self.arm]

    @property
    def data(self):
        return DATA

    @property
    def output(self):
        return self.root / self.name / self.phase

    @classmethod
    def experiment_configs(cls):
        return [
            cls(arm, phase, steps, timeout, trainable=trainable)
            for trainable in TRAINABLE
            for arm in CHECKPOINTS
            for phase, steps, timeout in PHASES
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, cls.script, (run.name, run.phase))
