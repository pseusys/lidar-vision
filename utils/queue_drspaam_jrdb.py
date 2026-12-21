#!/usr/bin/env python3
"""DR-SPAAM retrained on JRDB's two 2D lasers on its own JRDB recipe, one seed: the JRDB cell measured here beside the
authors' published figure, as DROW3's was.

Their `base_dr_spaam_jrdb_cfg.yaml` (read 2026-12-21) is their DROW3 JRDB file (`queue_jrdb_cutout.JRDB_RECIPE`,
validated here) with what DR-SPAAM changes: the network and ten scans, a 17-beam attention window that wraps round
the circle (`window_size: 17`, `panoramic_scan: True`, so `--drspaam-window 17 --panoramic`), batch 4 for 20 epochs,
and the learning rate held to epoch 5. The cutout is the network's own, so DROW3's `--drow-cutout` goes. It trains on
the same 14 recordings as TAKHeLiPeD's JRDB row, and the last weights are scored on test streaming, the published
algorithm.

    python queue_drspaam_jrdb.py --list
    python queue_drspaam_jrdb.py

No time cap (owner, 2026-12-21: "Please don't put up any automatic stop caps"): only the memory and disk guard can stop
a job. About 22 hours of training, then the streaming score. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_drow_validation import RESULTS
from queue_drspaam_drow import _dr_spaams
from queue_jrdb_cutout import JRDB_RECIPE
from queue_phase4 import GATE
from run_queue import REPO, Guard, Job, main

GUARD = Guard()
WEIGHTS = REPO / "checkpoints_jrdb" / "drspaam_jrdb_recipe.pth"
TRAINED, SCORED = "drspaam_jrdb_recipe", "drspaam_jrdb_recipe_streaming"
#: Where their DR-SPAAM JRDB file differs from their DROW3 one, beyond the network and its ten scans.
THEIRS = {"--batch-size": "4", "--epochs": "20", "--lr-decay-from-epoch": "5"}


def _on_their_jrdb_file(recipe: tuple) -> tuple:
    flags = list(_dr_spaams(recipe))
    for flag, value in THEIRS.items():
        flags[flags.index(flag) + 1] = value
    return (*flags, "--drspaam-window", "17", "--panoramic")


RECIPE = _on_their_jrdb_file(JRDB_RECIPE)

#: Not the recipe but the host: at ten scans a cutout frame is ~2.4 MB (1,091 beams x 10 scans x 56 points), so caching
#: train's frames would need ~43 GB; the run saves its whole state after each epoch, so a stopped run loses only the
#: one in progress.
HOST = ("--no-frame-cache", "--resumable")
OUT = RESULTS / "drspaam_jrdb_recipe_test_streaming.json"

JOBS = [Job(name=TRAINED, outputs=(WEIGHTS,), cli=("train.py", *RECIPE, *HOST, "--out", str(WEIGHTS))),
        Job(name=SCORED, outputs=(OUT,), needs=(TRAINED,),
            cli=("evaluate.py", "--dataset", "jrdb", "--split", "test", "--drspaam", str(WEIGHTS), "--eval-time-frame",
                 "10", "--stream", "--no-bench", "--out", str(OUT)))]


if __name__ == "__main__":
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)       # `train.py` saves into an existing directory only
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
