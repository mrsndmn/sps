"""Orthrus-recipe anchored slot drafting on the post-trained Qwen3-1.7B."""

from dataclasses import dataclass
from typing import ClassVar

from experiments.environment import COMMON_ROOT, HF_HOME
from experiments.launch import Launch

# Cell name: horizon embeddings, attention mask, trainable attention modules. The
# `qkvon` cells add the trainable set of Orthrus to the embeddings: the output
# projection and the query and key norms of each layer.
CONFIGURATIONS = {
    "distinct_causal": ("distinct", "causal", "qkv"),
    "shared_causal": ("shared", "causal", "qkv"),
    "shared_bidirectional": ("shared", "bidirectional", "qkv"),
    "distinct_bidirectional": ("distinct", "bidirectional", "qkv"),
    "qkvon_distinct_causal": ("distinct", "causal", "qkvon"),
    "qkvon_shared_causal": ("shared", "causal", "qkvon"),
    "qkvon_shared_bidirectional": ("shared", "bidirectional", "qkvon"),
    "qkvon_distinct_bidirectional": ("distinct", "bidirectional", "qkvon"),
}
SOURCE = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
DATASET = "nvidia/Nemotron-Post-Training-Dataset-v2"
REVISION = "5c89e01dd720ae0f4058445ed49c5fb68a03c76e"
FILES = tuple(
    f"data/{domain}-{index:05d}-of-{count:05d}.parquet"
    for domain, count in (("chat", 12), ("math", 2), ("code", 2))
    for index in range(count)
)
BATCH = 128
EPOCHS = 2
GPUS_PER_NODE = 4
PROBE_NODES = 8
TRAIN_NODES = 4
DATA_FILES = ("train", "train.mask", "val", "val.mask", "test", "test.mask")
ROOT = COMMON_ROOT / "qwen3-instruct-slot-orthrus-v3"


@dataclass(frozen=True)
class Phase:
    name: str
    steps: int
    dependencies: tuple[str, ...]
    timeout_hours: float
    interval: int
    # A suffix opens a fresh output when a phase has to be repeated on new code.
    attempt: str = ""
    # Several nodes split `gpus` evenly; one process is started per GPU.
    nodes: int = 1
    gpus: int = 8


# The probe is repeated on the current code across nodes before any full run is
# allowed; the launcher checks it once for the whole family. A full run depends
# on the corpus and on the reviewed selection only, and takes fewer instances so
# that it starts sooner.
PHASES = (
    Phase(
        "probe",
        8,
        (),
        1.0,
        50,
        attempt="-r3",
        nodes=PROBE_NODES,
        gpus=PROBE_NODES * GPUS_PER_NODE,
    ),
    Phase("short", 300, ("probe",), 18.0, 50),
    Phase(
        "train",
        EPOCHS * (471_952 // BATCH),
        (),
        96.0,
        1000,
        nodes=TRAIN_NODES,
        gpus=TRAIN_NODES * GPUS_PER_NODE,
    ),
)


@dataclass(frozen=True)
class SlotOrthrusData:
    phase: str = "prepare"
    name: str = "data"
    gpus: int = 1
    nodes: int = 1
    context: int = 2048
    train_rows: int = 471_952
    holdout_rows: int = 2048
    limits: tuple[int, ...] = (200_000, 200_000, 175_000)
    reserve: int = 400_000
    workers: int = 32
    train_fraction: float = 0.98
    val_boundary: float = 0.99
    hash_salt: str = "orthrus-qwen3-1.7b-selection"
    split_salt: str = "orthrus-qwen3-1.7b-split"
    dataset: str = DATASET
    revision: str = REVISION
    source: str = SOURCE
    files: tuple[str, ...] = FILES
    root: ClassVar = ROOT
    script: ClassVar = "scripts/adaptation/qwen_slot_orthrus.py"

    @property
    def snapshot(self):
        return HF_HOME / "hub/models--Qwen--Qwen3-1.7B/snapshots" / self.source

    @property
    def output(self):
        return self.root / self.name


@dataclass(frozen=True)
class SlotOrthrusRun:
    config: str
    phase: str
    gpus: int
    steps: int
    dependencies: tuple[str, ...]
    timeout_hours: float = 96.0
    mode: str = "qkv_sps"
    epochs: int = EPOCHS
    nodes: int = 1
    horizons: int = 32
    anchors: int = 256
    batch: int = BATCH
    context: int = 2048
    lr: float = 2e-4
    betas: tuple = (0.9, 0.95)
    decay: float = 0.0
    warmup: float = 0.05
    clip: float = 1.0
    seed: int = 1337
    interval: int = 50
    val_rows: int = 32
    chunk: int = 512
    backend: str = "flex_attention"
    source: str = SOURCE
    attempt: str = ""
    data_sha: tuple[str, ...] = (
        "d58e7fb9e177222e53a9b62abc8410dd151dcf6d74d459434eddcaa55e310a1b",
        "cbc5927770234e471c4bd205f61f13422b3fac6f6844a83b816ff483fee2f9bd",
        "31c320209da040001e6a61afdf5f05a693ad1f3751aeac7b4dd13a05ccda690d",
        "1aa4e46d913313224082cc5d0ed88535c11c0b0d08e7eb193a8cfc9a9533aeea",
        "b21594063cf5c2926f685840b727fb05bed60f8bce74cdd4b83fd6b00bc46e67",
        "585a9d23ca44ea12460a9b8a32f5fcec9f127d61452c260359dbbaaf528892f5",
    )
    root: ClassVar = ROOT
    script: ClassVar = "scripts/adaptation/qwen_slot_orthrus.py"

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
        return self.root / "data"

    @property
    def output(self):
        return self.root / self.config / (self.phase + self.attempt)

    @classmethod
    def experiment_configs(cls):
        return [
            SlotOrthrusData(),
            *(
                cls(
                    config,
                    phase.name,
                    phase.gpus,
                    phase.steps,
                    phase.dependencies,
                    phase.timeout_hours,
                    interval=phase.interval,
                    attempt=phase.attempt,
                    nodes=phase.nodes,
                )
                for config in CONFIGURATIONS
                for phase in PHASES
            ),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": "ar-sps-qwen3-1.7b-instruct"}


def check_corpus(run):
    """Fail before work starts while the corpus digests are not recorded in code."""
    if run.phase != "prepare" and len(run.data_sha) != len(DATA_FILES):
        raise RuntimeError(
            f"Fill data_sha of {run.name} from the data manifest before {run.phase}"
        )
