"""Instruction tuning of the from-scratch AR and SPS XL models on the chat corpus."""

from dataclasses import asdict, dataclass, replace
from typing import ClassVar

from experiments.launch import Launch
from experiments.sps_xl_anchors import CHECKPOINTS
from experiments.xl_chat_data import CONTEXT, ROOT, SCRIPT, SUITE

ARMS = ("ar", "sps")


@dataclass(frozen=True)
class ChatSftTrain:
    arm: str
    phase: str
    gpus: int = 4
    nodes: int = 1
    context: int = CONTEXT
    batch: int = 32
    micro: int = 2
    lr: float = 2e-5
    min_lr_ratio: float = 0.1
    warmup: float = 0.03
    betas: tuple = (0.9, 0.95)
    decay: float = 0.0
    clip: float = 1.0
    epochs: int = 2
    interval: int = 500
    probe_steps: int = 8
    compile: bool = True
    seed: int = 1337
    timeout_hours: float = 12.0
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm}")
        if self.phase not in ("probe", "train"):
            raise ValueError(f"Unknown phase {self.phase}")
        if self.batch % (self.gpus * self.nodes * self.micro):
            raise ValueError("The global batch must split into whole micro-batches per rank")

    @property
    def name(self):
        return f"{self.arm}-sft" if self.phase == "train" else f"{self.arm}-sft-probe"

    @property
    def checkpoint(self):
        return CHECKPOINTS[self.arm]

    @property
    def data_dir(self):
        return self.root / "data"

    @property
    def output(self):
        return self.root / "sft" / self.arm / self.phase

    def recipe(self):
        """The fields the probe and the train phase of one arm must share."""
        return asdict(replace(self, phase="train"))


class XlChatTrain:
    @classmethod
    def experiment_configs(cls):
        return [ChatSftTrain(arm, phase) for arm in ARMS for phase in ("probe", "train")]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
