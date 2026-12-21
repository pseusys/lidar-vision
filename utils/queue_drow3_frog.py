#!/usr/bin/env python3
"""DROW3 (`T=1`) retrained on FROG the way the FROG authors trained it, one seed (owner, 2026-12-16: "Ideally, we should
replicate the FROG authors experiment").

The FROG paper (section 5.2.3) trains DROW3 with DR-SPAAM's code "with minimal modifications": Adam at batch 8 for 5
epochs, the learning rate decaying exponentially from 1e-3 to 1e-6, a 56-point cutout 1.0 m wide. That is DR-SPAAM's
DROW recipe (`queue_drow_validation.DRSPAAM_RECIPE`, which DROW3 was validated on here) with FROG for its data and 5
epochs for 40. The paper states neither the person radius nor which weights were kept, and their FROG configuration is
not published, so the recipe's own stand: 0.35 m and the last weights. It trains on FROG's official partition, every
training frame, and the last weights are scored on FROG's test.

    python queue_drow3_frog.py --list
    python queue_drow3_frog.py

No time cap (owner, 2026-12-21: "Please don't put up any automatic stop caps"): only the memory and disk guard can stop
a job. About 8 hours. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from queue_drow_validation import DRSPAAM_RECIPE, RESULTS
from queue_phase4 import GATE
from run_queue import REPO, Guard, Job, main

GUARD = Guard()
WEIGHTS = REPO / "checkpoints" / "drow_t1_drspaam_frog.pth"
TRAINED, SCORED = "drow3_frog", "drow3_frog_test"


def _on_frog(recipe: tuple) -> tuple:
    """DR-SPAAM's DROW recipe with FROG's data and the FROG paper's 5 epochs."""
    flags = list(recipe)
    flags[flags.index("--dataset") + 1] = "frog"
    flags[flags.index("--epochs") + 1] = "5"
    return tuple(flags)


RECIPE = _on_frog(DRSPAAM_RECIPE)

#: Not the recipe but the host: cached, FROG's training cutouts would hold ~17 GB (106,400 annotated frames x 720 beams
#: x 56 points) on a host with 16, and the run saves its whole state after each epoch, so a stopped run loses only the one in
#: progress.
HOST = ("--no-frame-cache", "--resumable")

JOBS = [Job(name=TRAINED, outputs=(WEIGHTS,), cli=("train.py", *RECIPE, *HOST, "--out", str(WEIGHTS))),
        Job(name=SCORED, outputs=(RESULTS / "drow_t1_drspaam_frog_test.json",), needs=(TRAINED,),
            cli=("evaluate.py", "--dataset", "frog", "--split", "test", "--drow", str(WEIGHTS), "--no-bench",
                 "--out", str(RESULTS / "drow_t1_drspaam_frog_test.json")))]


if __name__ == "__main__":
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)       # `train.py` saves into an existing directory only
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
