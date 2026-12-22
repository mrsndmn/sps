"""The chat corpus of the from-scratch models: smoltalk under the XL chat template."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT
from experiments.launch import Launch

ROOT = COMMON_ROOT / "xl-chat-sft-v1"
SCRIPT = "scripts/adaptation/xl_chat_sft.py"
SUITE = "ar-sps-qwen3-1.7b-instruct"
DATASET = "HuggingFaceTB/smoltalk"
REVISION = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
NO_ROBOTS = "HuggingFaceH4/no_robots"
NO_ROBOTS_REVISION = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
SPLIT_SALT = "xl-chat-sft-v1"
CONTEXT = 2048


@dataclass(frozen=True)
class ChatCorpus:
    phase: str = "prepare"
    name: str = "corpus"
    gpus: int = 1
    nodes: int = 1
    dataset: str = DATASET
    revision: str = REVISION
    no_robots: str = NO_ROBOTS
    no_robots_revision: str = NO_ROBOTS_REVISION
    context: int = CONTEXT
    max_prompt_tokens: int = CONTEXT // 2
    train_conversations: int = 150_000
    validation_conversations: int = 256
    loop_prompts: int = 512
    ood_prompts: int = 500
    heldout_fraction: float = 0.01
    split_salt: str = SPLIT_SALT
    ngram: int = 8
    workers: int = 16
    seed: int = 1337
    root: ClassVar = ROOT
    script: ClassVar = SCRIPT

    @property
    def output(self):
        return self.root / "data"


class XlChatData:
    @classmethod
    def experiment_configs(cls):
        return [ChatCorpus()]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
