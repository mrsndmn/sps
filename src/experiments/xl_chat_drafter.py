"""On-policy chat traces of the instruction-tuned XL models and their anchored drafters."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.launch import Launch
from experiments.sps_xl_onpolicy import CONCURRENCY, DraftTrain, RUNTIME, RUNTIME_COMMIT
from experiments.xl_chat_data import CONTEXT, DATASET, REVISION, ROOT, SCRIPT, SUITE

ARMS = ("ar", "sps")
SHARDS = 8
TRAIN_PROMPTS = 150_000
HELDOUT_PROMPTS = 64


@dataclass(frozen=True)
class ChatTracePrompts:
    phase: str = "select"
    name: str = "select"
    gpus: int = 1
    nodes: int = 1
    dataset: str = DATASET
    revision: str = REVISION
    context: int = CONTEXT
    max_prompt_tokens: int = CONTEXT // 2
    train_prompts: int = TRAIN_PROMPTS
    heldout_prompts: int = HELDOUT_PROMPTS
    shards: int = SHARDS
    ngram: int = 8
    workers: int = 16
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / "traces" / "prompts"

    @property
    def prompts_file(self):
        return self.output / "prompts.jsonl"


@dataclass(frozen=True)
class ChatTraceShard:
    arm: str
    index: int
    phase: str = "trace"
    gpus: int = 1
    nodes: int = 1
    shards: int = SHARDS
    concurrency: int = CONCURRENCY
    context: int = CONTEXT
    max_tokens: int = CONTEXT // 2
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = True
    runtime: ClassVar = RUNTIME
    runtime_commit: ClassVar = RUNTIME_COMMIT
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if self.arm not in ARMS or not 0 <= self.index < self.shards:
            raise ValueError("Unknown arm or shard")

    @property
    def name(self):
        return f"trace-{self.arm}-{self.index}"

    @property
    def export(self):
        return self.root / "exports" / f"sft-{self.arm}"

    @property
    def prompts_file(self):
        return self.root / "traces" / "prompts" / "prompts.jsonl"

    @property
    def output(self):
        return self.root / "traces" / self.arm / f"shard-{self.index}"


@dataclass(frozen=True)
class ChatTracePack:
    arm: str
    phase: str = "pack"
    gpus: int = 1
    nodes: int = 1
    shards: int = SHARDS
    context: int = CONTEXT
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm}")

    @property
    def name(self):
        return f"pack-{self.arm}"

    @property
    def output(self):
        return self.root / "data-onpolicy-chat" / self.arm

    @property
    def prompts_file(self):
        return self.root / "traces" / "prompts" / "prompts.jsonl"

    @property
    def shard_outputs(self):
        return tuple(self.root / "traces" / self.arm / f"shard-{index}" for index in range(self.shards))


@dataclass(frozen=True)
class ChatDraftTrain(DraftTrain):
    """The anchored `qkvon` drafter of a chat model on its own chat traces.

    `loss` selects the objective: `kl` distils the teacher's full distribution, `ce` is the
    hard-label cross-entropy on the trace tokens that the released Orthrus code uses, with
    horizon h weighing `horizon_decay ** (h - 1)` when `horizon_decay` is set.
    """

    tag: str = "chat"
    gpus: int = 4
    nodes: int = 1
    steps: int = 1500
    interval: int = 250
    epochs: int = 4
    timeout_hours: float = 12.0
    loss: str = "kl"
    horizon_decay: float | None = None
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if self.loss not in ("kl", "ce"):
            raise ValueError(f"Unknown loss {self.loss}")
        if self.horizon_decay is not None and self.loss != "ce":
            raise ValueError("Horizon weights apply to the CE loss only")
        if self.horizon_decay is not None and not 0 < self.horizon_decay <= 1:
            raise ValueError("horizon_decay must lie in (0, 1]")
        if self.batch % (self.gpus * self.group):
            raise ValueError("The global batch must split into whole groups per rank")

    @property
    def checkpoint(self):
        return self.root / "sft" / self.arm / "train" / "final.pt"


@dataclass(frozen=True)
class ChatDraftEval(ChatDraftTrain):
    """A trained chat drafter scored on its model's answers to the 512 held-out chat prompts.

    The anchors per row keep the pair budget of the training cells: 64 for eight horizons,
    16 for thirty-two.
    """

    phase: str = "eval"
    gpus: int = 1
    nodes: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.phase != "eval" or self.anchors * self.horizons != 512:
            raise ValueError("An evaluation scores 512 anchor-horizon pairs per row on one GPU")

    @property
    def name(self):
        return f"eval-{self.arm}-{self.trainable}-chat{'-' + self.variant if self.variant else ''}"

    @property
    def train_name(self):
        return f"{self.arm}-{self.trainable}-chat{'-' + self.variant if self.variant else ''}"

    @property
    def draft(self):
        return self.root / "draft" / self.train_name / "train" / "final.pt"

    @property
    def prompts_file(self):
        return self.root / "data" / "prompts.jsonl"

    @property
    def generations(self):
        return self.root / "generations" / f"sft-{self.arm}" / "smoltalk"

    @property
    def output(self):
        return self.root / "draft" / self.train_name / "eval512"


def eval_cells(arm, variants, **objective):
    """Evaluation cells that carry their training cells' objective for the record."""
    return [
        ChatDraftEval(arm, variant=variant, horizons=32, anchors=16, **objective) if variant else ChatDraftEval(arm, anchors=64)
        for variant in variants
    ]


class XlChatDrafter:
    @classmethod
    def experiment_configs(cls):
        return [
            ChatTracePrompts(),
            *(ChatTraceShard(arm, index) for arm in ARMS for index in range(SHARDS)),
            *(ChatTracePack(arm) for arm in ARMS),
            *(ChatDraftTrain(arm) for arm in ARMS),
            # 32 horizons with 32 anchors keep the pair budget and attention shape of the h8 run;
            # the wider drafter runs on two nodes of four GPUs.
            *(ChatDraftTrain(arm, variant="h32", horizons=32, anchors=32, gpus=8, nodes=2) for arm in ARMS),
            *(cell for arm in ARMS for cell in eval_cells(arm, ("", "h32"))),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
