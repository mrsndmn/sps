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
from experiments.qwen_slot_orthrus import CONFIGURATIONS, SlotOrthrusData
import experiments.qwen_slot_orthrus as orthrus

ROOT = COMMON_ROOT / "qwen3-instruct-slot-onpolicy-v1"
CORPUS_DATA = orthrus.ROOT / "data"
SHARDS = 8
CONCURRENCY = 512
SCRIPT = "scripts/adaptation/qwen_slot_onpolicy.py"
SUITE = "ar-sps-qwen3-1.7b-instruct"
RUNTIME = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
RUNTIME_COMMIT = "e22cdf4a3882bcc11a021d2cb789ded571d29f42"
CONFIG = "distinct_causal"
SOURCE = orthrus.SOURCE
ONPOLICY_DATA_SHA = (
    "5e56d9c5728ce3d031311f36cb1d8e6f6a08ea64b063f51d495ef5040407b3e2",
    "14b807dd67c3551438707fa47ec1356c95f9a18d774cd9a7cf7b237b754b8ed5",
    "e34484ed17bd3b3a87abe565a2dae5491453f6410df4d9e933d64d2aa2e49137",
    "d62119f785a1d04b849e6e0a88c40452515d1045079598031b72b5c12c396490",
    "e0bcd6284dfbc593586dfaab4835b27af45c896e53383443a10381c5149ee2b2",
    "9ceb4ea764aa4f9de176b15af16061841b19e4739fc093d606df96cecff08ca8",
)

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


@dataclass(frozen=True)
class _OnpolicyTraining:
    config: str = CONFIG
    phase: str = "short"
    gpus: int = 16
    nodes: int = 4
    steps: int = 300
    interval: int = 50
    epochs: int = 1
    horizons: int = 32
    anchors: int = 256
    batch: int = 128
    context: int = 2048
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    decay: float = 0.0
    warmup: float = 0.05
    clip: float = 1.0
    seed: int = 1337
    val_rows: int = 32
    chunk: int = 512
    backend: str = "flex_attention"
    mode: str = "qkv_sps"
    source: str = SOURCE
    timeout_hours: float = 6.0
    attempt: str = ""
    data_sha: tuple[str, ...] = ONPOLICY_DATA_SHA
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def name(self):
        return self.config

    @property
    def embeddings(self):
        return CONFIGURATIONS[self.config][0]

    @property
    def mask(self):
        return CONFIGURATIONS[self.config][1]

    @property
    def trainable(self):
        return CONFIGURATIONS[self.config][2]

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / self.source

    @property
    def data(self):
        return self.root / "data-onpolicy"

    @property
    def evaluation_sets(self):
        return (("onpolicy", self.data), ("corpus", CORPUS_DATA))

    @property
    def output(self):
        return self.root / self.config / (self.phase + self.attempt)


@dataclass(frozen=True)
class OnpolicyShort(_OnpolicyTraining):
    """Short run of the Orthrus-recipe drafter on the on-policy corpus."""


@dataclass(frozen=True)
class OnpolicyTrain(_OnpolicyTraining):
    """Full equal-compute run on the on-policy corpus (2.45 epochs)."""

    phase: str = "train"
    steps: int = 7374
    interval: int = 1000
    epochs: int = 3
    timeout_hours: float = 96.0


@dataclass(frozen=True)
class BaselineShortEval:
    """Cross-evaluation of the off-policy short checkpoint on the on-policy rows."""

    config: str = CONFIG
    phase: str = "eval"
    name: str = "baseline-short"
    gpus: int = 1
    nodes: int = 1
    val_rows: int = 32
    horizons: int = 32
    anchors: int = 256
    context: int = 2048
    seed: int = 1337
    chunk: int = 512
    backend: str = "flex_attention"
    mode: str = "qkv_sps"
    source: str = SOURCE
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def embeddings(self):
        return CONFIGURATIONS[self.config][0]

    @property
    def mask(self):
        return CONFIGURATIONS[self.config][1]

    @property
    def trainable(self):
        return CONFIGURATIONS[self.config][2]

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / self.source

    @property
    def checkpoint(self):
        return orthrus.ROOT / self.config / "short" / "final.pt"

    @property
    def evaluation_sets(self):
        return (("onpolicy", self.root / "data-onpolicy"), ("corpus", CORPUS_DATA))

    @property
    def output(self):
        return self.root / "baseline-short-eval"


class QwenSlotOnpolicy:
    @classmethod
    def experiment_configs(cls):
        return [
            TraceSelect(),
            *(TraceShard(index) for index in range(SHARDS)),
            TracePack(),
            OnpolicyShort(),
            OnpolicyTrain(),
            BaselineShortEval(),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
