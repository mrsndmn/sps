"""Loop and stop-rate evaluation of the base and instruction-tuned XL chat models."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT
from experiments.launch import Launch
from experiments.sps_xl_onpolicy import RUNTIME, RUNTIME_COMMIT
from experiments.xl_chat_data import CONTEXT, ROOT, SCRIPT, SUITE

BASE_EXPORTS = COMMON_ROOT / "sps-xl-onpolicy-v1/exports"
MODELS = ("base-ar", "base-sps", "sft-ar", "sft-sps")
PROMPT_SETS = ("smoltalk", "no-robots")
PROMPT_FILES = {"smoltalk": "prompts.jsonl", "no-robots": "prompts-no-robots.jsonl"}


@dataclass(frozen=True)
class ChatExport:
    model: str
    phase: str = "export"
    gpus: int = 1
    nodes: int = 1
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if not self.model.startswith("sft-"):
            raise ValueError("Only instruction-tuned models need an export here")

    @property
    def name(self):
        return f"export-{self.model}"

    @property
    def arm(self):
        return self.model.removeprefix("sft-")

    @property
    def checkpoint(self):
        return self.root / "sft" / self.arm / "train" / "final.pt"

    @property
    def output(self):
        return self.root / "exports" / self.model


@dataclass(frozen=True)
class ChatGenerate:
    model: str
    prompts: str
    phase: str = "generate"
    gpus: int = 1
    nodes: int = 1
    concurrency: int = 512
    context: int = CONTEXT
    max_tokens: int = CONTEXT // 2
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = True
    runtime: ClassVar = RUNTIME
    runtime_commit: ClassVar = RUNTIME_COMMIT
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    def __post_init__(self):
        if self.model not in MODELS or self.prompts not in PROMPT_SETS:
            raise ValueError("Unknown model or prompt set")

    @property
    def name(self):
        return f"generate-{self.model}-{self.prompts}"

    @property
    def arm(self):
        return self.model.split("-", 1)[1]

    @property
    def export(self):
        if self.model.startswith("base-"):
            return BASE_EXPORTS / self.arm
        return self.root / "exports" / self.model

    @property
    def prompts_file(self):
        return self.root / "data" / PROMPT_FILES[self.prompts]

    @property
    def output(self):
        return self.root / "generations" / self.model / self.prompts


@dataclass(frozen=True)
class ChatLoops:
    phase: str = "loops"
    name: str = "loops"
    gpus: int = 1
    nodes: int = 1
    min_loop_tokens: int = 24
    copies: int = 3
    samples: int = 20
    loop_rate_target: float = 0.10
    stop_rate_target: float = 0.90
    seed: int = 1337
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / "loops"


class XlChatEval:
    @classmethod
    def experiment_configs(cls):
        return [
            *(ChatExport(model) for model in MODELS if model.startswith("sft-")),
            *(ChatGenerate(model, prompts) for model in MODELS for prompts in PROMPT_SETS),
            ChatLoops(),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
