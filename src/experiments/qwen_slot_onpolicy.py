"""On-policy trace generation and packing for the anchored slot-MTP corpus.

The family generates greedy (T=0) traces of the frozen Qwen3-1.7B on the
Nemotron-v2 prompts already selected for `qwen_slot_orthrus`, then packs them
into the same corpus format, so anchored slot-MTP can train on the model's own
responses in a paired comparison with the corpus-trained runs.
"""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch
from experiments.qwen_slot_orthrus import SlotOrthrusData

ROOT = COMMON_ROOT / "qwen3-instruct-slot-onpolicy-v1"
SHARDS = 8
CONCURRENCY = 256
SCRIPT = "scripts/adaptation/qwen_slot_onpolicy.py"
SUITE = "ar-sps-qwen3-1.7b-instruct"
RUNTIME = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
RUNTIME_COMMIT = "e22cdf4a3882bcc11a021d2cb789ded571d29f42"

# Selection parameters are the corpus's own, imported from the Orthrus family so
# the on-policy prompts are identical to the corpus-trained runs.
_SEL = SlotOrthrusData


@dataclass(frozen=True)
class TraceSelect:
    phase: str = "select"
    name: str = "select"
    shards: int = SHARDS
    gpus: int = 1
    nodes: int = 1
    dataset: str = _SEL.dataset
    revision: str = _SEL.revision
    files: tuple = _SEL.files
    limits: tuple = _SEL.limits
    reserve: int = _SEL.reserve
    hash_salt: str = _SEL.hash_salt
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / "traces" / "prompts"


@dataclass(frozen=True)
class TraceShard:
    index: int
    shards: int = SHARDS
    concurrency: int = CONCURRENCY
    gpus: int = 1
    nodes: int = 1
    phase: str = "trace"
    context: int = _SEL.context
    source: str = _SEL.source
    runtime_commit: str = RUNTIME_COMMIT
    runtime: ClassVar = RUNTIME
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def name(self):
        return f"shard-{self.index}"

    @property
    def output(self):
        return self.root / "traces" / f"shard-{self.index}"

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / self.source

    @property
    def prompts(self):
        return self.root / "traces" / "prompts" / f"shard-{self.index}.jsonl"


@dataclass(frozen=True)
class TracePack:
    phase: str = "pack"
    name: str = "pack"
    shards: int = SHARDS
    gpus: int = 1
    nodes: int = 1
    dataset: str = _SEL.dataset
    revision: str = _SEL.revision
    source: str = _SEL.source
    files: tuple = _SEL.files
    limits: tuple = _SEL.limits
    reserve: int = _SEL.reserve
    split_salt: str = _SEL.split_salt
    context: int = _SEL.context
    train_rows: int = _SEL.train_rows
    holdout_rows: int = _SEL.holdout_rows
    workers: int = _SEL.workers
    train_fraction: float = _SEL.train_fraction
    val_boundary: float = _SEL.val_boundary
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / "data-onpolicy"

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / self.source


class QwenSlotOnpolicy:
    @classmethod
    def experiment_configs(cls):
        return [
            TraceSelect(),
            *(TraceShard(index) for index in range(SHARDS)),
            TracePack(),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
