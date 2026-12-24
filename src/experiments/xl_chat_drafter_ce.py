"""The h32 chat drafters trained with the hard-label cross-entropy of the Orthrus code."""

from experiments.launch import Launch
from experiments.xl_chat_drafter import ARMS, ChatDraftTrain, eval_cells
from experiments.xl_chat_data import SUITE

HORIZONS = 32
ANCHORS = 32
GPUS, NODES = 8, 2
DECAY = 0.8


class XlChatDrafterCE:
    @classmethod
    def experiment_configs(cls):
        return [
            *(
                ChatDraftTrain(arm, variant="h32-ce", horizons=HORIZONS, anchors=ANCHORS, gpus=GPUS, nodes=NODES, loss="ce")
                for arm in ARMS
            ),
            *(
                ChatDraftTrain(arm, variant="h32-cew", horizons=HORIZONS, anchors=ANCHORS, gpus=GPUS, nodes=NODES, loss="ce", horizon_decay=DECAY)
                for arm in ARMS
            ),
            *(cell for arm in ARMS for cell in eval_cells(arm, ("h32-ce",), loss="ce")),
            *(cell for arm in ARMS for cell in eval_cells(arm, ("h32-cew",), loss="ce", horizon_decay=DECAY)),
        ]

    @classmethod
    def launches(cls, family):
        for run in cls.experiment_configs():
            yield Launch(run.name, run.phase, run.script, (run.name, run.phase))

    @classmethod
    def launch_environment(cls, family):
        return {"SPS_EXPERIMENT_SUITE": SUITE}
