"""Instruct Qwen3-1.7B speculative decoding benchmark: greedy trajectories and decode metrics.

Four generation tasks shared with the Orthrus paper; each arm runs each task as
one single-request job that records every trajectory together with decode time
and the speculative counters. Scoring that needs a sandbox is left to a later
step; the stored trajectories are its input.
"""

from dataclasses import dataclass
from typing import ClassVar

from experiments import qwen_slot_orthrus
from experiments import qwen_slot_onpolicy
from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch

BACKBONE = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EAGLE = "AngelSlim/Qwen3-1.7B_eagle3"
EAGLE_REVISION = "94441b48acc5804677ae12259617c83323b543a9"
ORTHRUS = "chiennv/Orthrus-Qwen3-1.7B"
ORTHRUS_REVISION = "7dc9735acb89bb17dd2f3c5689928707c1fb0868"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
)
# The served names of the slot export and of its two-pass proposer.
ANCHORED_ARCHITECTURE = "AnchoredSlotQwen3ForCausalLM"
ANCHORED_PROPOSER = "workloads.serving.qwen_slot_anchored.AnchoredSlotProposer"
# The served name of the Orthrus checkpoint and of its two-pass proposer.
ORTHRUS_ARCHITECTURE = "OrthrusQwen3ForCausalLM"
ORTHRUS_PROPOSER = "workloads.serving.orthrus.OrthrusProposer"
ROOT = COMMON_ROOT / "qwen3-instruct-spec-bench-v1"
# The slot arms serve the training family's own exports, one per configuration.
SLOT_ROOT = qwen_slot_orthrus.ROOT
ONPOLICY_ROOT = qwen_slot_onpolicy.ROOT
SCRIPT = "scripts/evaluation/spec_bench.py"


@dataclass(frozen=True)
class Task:
    name: str
    dataset: str
    revision: str
    file: str
    max_tokens: int
    instruction: str
    # Whether the score needs code execution, which runs outside these jobs.
    executed: bool = False


TASKS = (
    Task(
        "gsm8k",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
        1024,
        "Solve the problem step by step, then give the final numeric answer on a"
        " new last line in the form '#### <answer>'.",
    ),
    Task(
        "math500",
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "test.jsonl",
        2048,
        "Solve the problem step by step, then give the final answer on a new"
        " last line in the form '\\boxed{<answer>}'.",
    ),
    Task(
        "humaneval",
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "openai_humaneval/test-00000-of-00001.parquet",
        1024,
        "Complete the Python function described above. Reply with a single Python"
        " code block containing the complete function definition and nothing else.",
        executed=True,
    ),
    Task(
        "mbpp",
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "full/test-00000-of-00001.parquet",
        1024,
        "Write a Python function that solves the task. Reply with a single Python"
        " code block containing the function definition and nothing else.",
        executed=True,
    ),
)


@dataclass(frozen=True)
class Arm:
    name: str
    # None serves the plain model; the others name the drafting mechanism.
    method: str | None
    drafts: int
    export: str | None = None
    # Which training family holds the export: "orthrus" or "onpolicy".
    export_root: str = "orthrus"
    # Per-task shard counts for long tasks; tasks absent here run as one shard.
    shards: tuple[tuple[str, int], ...] = ()
    # Training phase directory holding ``model/`` and ``trained.json``.
    export_phase: str = "train"


ARMS = (
    Arm("ar", None, 0),
    Arm("eagle3-3", "eagle3", 3),
    Arm("eagle3-8", "eagle3", 8),
    # Orthrus's own greedy loop: a block of 32 rows drafts up to 31 successors
    # of the pending token, then the backbone verifies them.
    Arm("orthrus-31", "orthrus", 31),
    Arm("orthrus-8", "orthrus", 8),
    # One trained export serves as the anchored loop. A causal export is exact
    # when its group is cut at the last read slot, so eight drafts are served
    # too; a bidirectional group always needs every trained slot.
    *(
        Arm(f"slot-anchored-{config}-{drafts}", "anchored_slots", drafts, config)
        for config in qwen_slot_orthrus.CONFIGURATIONS
        for drafts in ((8, 31) if qwen_slot_orthrus.CONFIGURATIONS[config][1] == "causal" else (31,))
    ),
    # The equal-compute on-policy run. Long benchmarks are four row shards that
    # are merged after all shards finish; short tasks run as one job.
    Arm(
        "slot-anchored-onpolicy-31",
        "anchored_slots",
        31,
        "distinct_causal",
        "onpolicy",
        (("gsm8k", 4), ("math500", 4)),
    ),
    Arm(
        "slot-anchored-onpolicy-short-31",
        "anchored_slots",
        31,
        "distinct_causal",
        "onpolicy",
        (("gsm8k", 4), ("math500", 4)),
        export_phase="short",
    ),
)


@dataclass(frozen=True)
class SpecBenchData:
    phase: str = "prepare"
    name: str = "data"
    gpus: int = 1
    tasks: tuple[Task, ...] = TASKS
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / self.name


@dataclass(frozen=True)
class SpecBenchWeights:
    """The Orthrus checkpoint, audited against the backbone and served under our names."""

    phase: str = "prepare"
    name: str = "orthrus-weights"
    gpus: int = 1
    repository: str = ORTHRUS
    revision: str = ORTHRUS_REVISION
    # The single weight file; its config is read beside it.
    file: str = "model.safetensors"
    tokenizer: tuple[str, ...] = TOKENIZER_FILES
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / REVISION

    @property
    def output(self):
        return self.root / self.name


@dataclass(frozen=True)
class SpecBenchEval:
    arm: str
    task: str
    phase: str = "eval"
    gpus: int = 1
    context: int = 4096
    shard: int = 0
    tasks: tuple[Task, ...] = TASKS
    arms: tuple[Arm, ...] = ARMS
    runtime: ClassVar = COMMON_ROOT / "paper-sps-scale-reproduction/vllm-runtime"
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def shards(self):
        return dict(self.definition.shards).get(self.task, 1)

    @property
    def name(self):
        if self.shards == 1:
            return f"{self.arm}-{self.task}"
        return f"{self.arm}-{self.task}-shard{self.shard}of{self.shards}"

    @property
    def definition(self):
        return next(arm for arm in self.arms if arm.name == self.arm)

    @property
    def settings(self):
        return next(task for task in self.tasks if task.name == self.task)

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / REVISION

    @property
    def data(self):
        return self.root / "data"

    @property
    def weights(self):
        return self.root / "orthrus-weights"

    @property
    def output(self):
        base = self.root / self.arm / self.task
        if self.shards == 1:
            return base
        return base.parent / f"{self.task}-shard-{self.shard}-of-{self.shards}"

    @classmethod
    def experiment_configs(cls):
        return [
            SpecBenchData(),
            SpecBenchWeights(),
            *(
                cls(arm.name, task.name, shard=shard)
                for arm in ARMS
                for task in TASKS
                for shard in range(dict(arm.shards).get(task.name, 1))
            ),
            *(
                SpecBenchMerge(arm.name, task.name)
                for arm in ARMS
                for task in TASKS
                if dict(arm.shards).get(task.name, 1) > 1
            ),
        ]

    @classmethod
    def launches(cls, family):
        yield Launch("data", "prepare", cls.script, ("data", "prepare"))
        yield Launch("orthrus-weights", "prepare", cls.script, ("orthrus-weights", "prepare"))
        for run in cls.experiment_configs():
            if isinstance(run, cls):
                args = (run.arm, run.task)
                if run.shards > 1:
                    args = (*args, "--shard", str(run.shard))
                yield Launch(run.name, "eval", cls.script, args)
            elif isinstance(run, SpecBenchMerge):
                yield Launch(run.name, "merge", cls.script, (run.arm, run.task, "--merge"))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": "ar-sps-qwen3-1.7b-instruct"}


@dataclass(frozen=True)
class SpecBenchMerge:
    """Combine the row shards of one long benchmark into the full result."""

    arm: str
    task: str
    phase: str = "merge"
    gpus: int = 1
    context: int = 4096
    tasks: tuple[Task, ...] = TASKS
    arms: tuple[Arm, ...] = ARMS
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def shards(self):
        return dict(self.definition.shards).get(self.task, 1)

    @property
    def name(self):
        return f"{self.arm}-{self.task}"

    @property
    def definition(self):
        return next(arm for arm in self.arms if arm.name == self.arm)

    @property
    def settings(self):
        return next(task for task in self.tasks if task.name == self.task)

    @property
    def data(self):
        return self.root / "data"

    @property
    def output(self):
        return self.root / self.arm / self.task

    @property
    def shard_outputs(self):
        return tuple(
            self.root / self.arm / f"{self.task}-shard-{index}-of-{self.shards}"
            for index in range(self.shards)
        )
