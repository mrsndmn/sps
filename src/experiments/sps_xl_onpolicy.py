"""On-policy trace generation for the pretrained causal and zero-window SPS XL models."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT
from experiments.launch import Launch
from experiments.sps_xl_anchors import CHECKPOINTS, DATA

ROOT = COMMON_ROOT / "sps-xl-onpolicy-v1"
SCRIPT = "scripts/adaptation/sps_xl_onpolicy.py"
SUITE = "ar-sps-qwen3-1.7b-instruct"
ARMS = ("ar", "sps")
SHARDS = 4
CONCURRENCY = 512
PROMPT_TOKENS = 1024
GENERATE_TOKENS = 1024
TRAIN_PROMPTS = 8192
LARGE_TAG = "10x"
LARGE_TRAIN_PROMPTS = TRAIN_PROMPTS * 10
LARGE_SHARDS = 12
VAL_PROMPTS = 32
TEST_PROMPTS = 32
HELDOUT_PROMPTS = VAL_PROMPTS + TEST_PROMPTS
SEED = 1337
DATA_BYTES = {"train": 51676277206, "val": 528653082}
EOS_TOKEN_ID = 50256
PAD_TOKEN_ID = 50303
PREDICT_TOKEN_ID = 50257
RUNTIME = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
RUNTIME_COMMIT = "e22cdf4a3882bcc11a021d2cb789ded571d29f42"


def _trace_root(root, tag):
    return root / (f"traces-{tag}" if tag else "traces")


def _data_root(root, tag):
    return root / (f"data-onpolicy-{tag}" if tag else "data-onpolicy")


@dataclass(frozen=True)
class ExportBackbone:
    arm: str
    phase: str = "prepare"
    gpus: int = 1
    nodes: int = 1
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def name(self):
        return f"export-{self.arm}"

    @property
    def checkpoint(self):
        return CHECKPOINTS[self.arm]

    @property
    def output(self):
        return self.root / "exports" / self.arm


@dataclass(frozen=True)
class TracePrompts:
    phase: str = "prepare"
    name: str = "prompts"
    tag: str = ""
    gpus: int = 1
    nodes: int = 1
    data: ClassVar = DATA
    data_bytes: tuple = (DATA_BYTES["train"], DATA_BYTES["val"])
    train_prompts: int = TRAIN_PROMPTS
    val_prompts: int = VAL_PROMPTS
    test_prompts: int = TEST_PROMPTS
    prompt_tokens: int = PROMPT_TOKENS
    generate_tokens: int = GENERATE_TOKENS
    window_tokens: int = PROMPT_TOKENS + GENERATE_TOKENS
    # The off-policy eval uses the first 64 rows of val.bin.
    skip_val_rows: int = 64
    seed: int = SEED
    shards: int = SHARDS
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return _trace_root(self.root, self.tag) / "prompts"


@dataclass(frozen=True)
class TraceShard:
    arm: str
    index: int
    tag: str = ""
    phase: str = "trace"
    gpus: int = 1
    nodes: int = 1
    shards: int = SHARDS
    concurrency: int = CONCURRENCY
    prompt_tokens: int = PROMPT_TOKENS
    generate_tokens: int = GENERATE_TOKENS
    context: int = PROMPT_TOKENS + GENERATE_TOKENS
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = True
    runtime: ClassVar = RUNTIME
    runtime_commit: ClassVar = RUNTIME_COMMIT
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def name(self):
        prefix = f"{self.arm}-{self.tag}" if self.tag else self.arm
        return f"{prefix}-shard-{self.index}"

    @property
    def export(self):
        return self.root / "exports" / self.arm

    @property
    def prompts(self):
        return _trace_root(self.root, self.tag) / "prompts" / "prompts.npy"

    @property
    def splits(self):
        return _trace_root(self.root, self.tag) / "prompts" / "splits.npy"

    @property
    def output(self):
        return _trace_root(self.root, self.tag) / self.arm / f"shard-{self.index}"


@dataclass(frozen=True)
class TracePack:
    arm: str
    tag: str = ""
    phase: str = "pack"
    gpus: int = 1
    nodes: int = 1
    context: int = PROMPT_TOKENS + GENERATE_TOKENS
    shards: int = SHARDS
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def name(self):
        suffix = f"-{self.tag}" if self.tag else ""
        return f"pack-{self.arm}{suffix}"

    @property
    def output(self):
        return _data_root(self.root, self.tag) / self.arm

    @property
    def prompts(self):
        return _trace_root(self.root, self.tag) / "prompts" / "prompts.npy"

    @property
    def splits(self):
        return _trace_root(self.root, self.tag) / "prompts" / "splits.npy"

    @property
    def shard_outputs(self):
        return tuple(
            _trace_root(self.root, self.tag) / self.arm / f"shard-{index}"
            for index in range(self.shards)
        )


@dataclass(frozen=True)
class DraftTrain:
    arm: str
    trainable: str = "qkvon"
    tag: str = ""
    variant: str = ""
    phase: str = "train"
    gpus: int = 4
    nodes: int = 1
    steps: int = 300
    interval: int = 50
    epochs: int = 3
    horizons: int = 8
    anchors: int = 128
    batch: int = 64
    group: int = 4
    context: int = PROMPT_TOKENS + GENERATE_TOKENS
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    decay: float = 0.0
    warmup: float = 0.05
    clip: float = 1.0
    seed: int = SEED
    val_rows: int = 32
    chunk: int = 256
    timeout_hours: float = 4.0
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT
    corpus_dir: ClassVar = DATA

    @property
    def name(self):
        suffix = f"-{self.tag}" if self.tag else ""
        variant = f"-{self.variant}" if self.variant else ""
        return f"{self.arm}-{self.trainable}{suffix}{variant}"

    @property
    def checkpoint(self):
        return CHECKPOINTS[self.arm]

    @property
    def data_dir(self):
        return _data_root(self.root, self.tag) / self.arm

    @property
    def evaluation_sets(self):
        return (("onpolicy", self.data_dir), ("corpus", self.corpus_dir))

    @property
    def output(self):
        return self.root / "draft" / self.name / self.phase


class SpsXlOnpolicy:
    @classmethod
    def experiment_configs(cls):
        return [
            *(ExportBackbone(arm) for arm in ARMS),
            TracePrompts(),
            *(TraceShard(arm, index) for arm in ARMS for index in range(SHARDS)),
            *(TracePack(arm) for arm in ARMS),
            *(DraftTrain(arm) for arm in ARMS),
            TracePrompts(
                name="prompts-10x",
                tag=LARGE_TAG,
                train_prompts=LARGE_TRAIN_PROMPTS,
                shards=LARGE_SHARDS,
            ),
            *(
                TraceShard(arm, index, tag=LARGE_TAG, shards=LARGE_SHARDS)
                for arm in ARMS
                for index in range(LARGE_SHARDS)
            ),
            *(
                TracePack(arm, tag=LARGE_TAG, shards=LARGE_SHARDS)
                for arm in ARMS
            ),
            *(
                DraftTrain(
                    arm,
                    tag=LARGE_TAG,
                    nodes=2,
                    gpus=8,
                    steps=3000,
                    interval=250,
                    epochs=3,
                    timeout_hours=20.0,
                )
                for arm in ARMS
            ),
            # 32 horizons with 32 anchors keep the pair budget and attention shape
            # of the 8-horizon run inside one four-GPU node.
            *(
                DraftTrain(
                    arm,
                    tag=LARGE_TAG,
                    variant="h32",
                    nodes=1,
                    gpus=4,
                    steps=3000,
                    interval=250,
                    epochs=3,
                    horizons=32,
                    anchors=32,
                    timeout_hours=48.0,
                )
                for arm in ARMS
            ),
            *(
                DraftTrain(
                    arm,
                    tag=LARGE_TAG,
                    variant="h16",
                    nodes=1,
                    gpus=4,
                    steps=3000,
                    interval=250,
                    epochs=3,
                    horizons=16,
                    anchors=64,
                    timeout_hours=48.0,
                )
                for arm in ARMS
            ),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
