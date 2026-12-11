"""The MLSpace payload shared by the families that train with torchrun or across nodes."""

import shlex

from experiments.environment import PYTHON


def training_payload(jobs, run, stage, family):
    """One torchrun on a single node, or one MPI process per GPU across nodes."""
    per_node = run.gpus // run.nodes
    body = jobs.payload(
        "train", run.name, stage, "d.tarasov", "mrsndmn", training_gpus=per_node
    )
    worker = [run.script, run.name, run.phase, "--worker"]
    if run.phase == "prepare":
        commands = [[str(PYTHON), *worker, "prepare"]]
    elif run.nodes > 1:
        # MLSpace starts `per_node` processes on every node as MPI ranks, and the
        # publication wrapper hands every rank its rendezvous environment.
        body.update(n_workers=run.nodes, processes_per_worker=per_node)
        body["env_variables"].update(
            SPS_MPI_NODES=str(run.nodes), SPS_MPI_GPUS_PER_NODE=str(per_node)
        )
        commands = [[str(PYTHON), *worker, "train"]]
    else:
        commands = [
            [
                str(PYTHON),
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={run.gpus}",
                *worker,
                "train",
            ]
        ]
    body.update(
        script=" && ".join(shlex.join(cmd) for cmd in commands),
        job_desc=f"sps-{family} {run.name} {run.phase} #d.tarasov @mrsndmn",
    )
    return body
