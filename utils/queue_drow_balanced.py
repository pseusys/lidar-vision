#!/usr/bin/env python3
"""DROW's `balanced` partition -- geometry- and label-balanced -- trained and read at one seed (decided 2026-12-04).

`geometry-balanced` balanced the share of enclosed scans alone and left walkers at 1.0% of val's labels and 3.3% of
test's; `balanced` holds every class's share as well (`drow_geometry_partition.py`). It is trained exactly as phase 4
trained `geometry-balanced` -- the official recipe with densified bursts, two fold networks, the val pick, the
featureless out-of-fold memory at 64 slots -- and read the same way: calibrated on val, scored, and read per class.
Latency is not re-timed: the sensor is DROW's, already in phase 4's matched sweep.

    python queue_drow_balanced.py --list
    python queue_drow_balanced.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import (CHECKPOINTS, DROW_DECODE, DROW_FROZEN, DROW_NAME, GATE, GB, GB_LEVERS, RESULTS, VAL_CHOSEN, drow_stage2,
                          memory_of, stage3, val_chosen)
from run_queue import Job, main

NAME = f"{DROW_NAME}_bal"
BAL = ("--frog-mode", "balanced-densified")
LEVERS = (*GB_LEVERS[: -len(GB)], *BAL)
MEMORY = f"{NAME}_day_oof_nofeat_slots64_stage3_s0"

FULL, FOLDS = CHECKPOINTS / f"{NAME}_s0", [CHECKPOINTS / f"{NAME}_day{k}_s0" for k in range(2)]
TRAINING = [drow_stage2(NAME, *LEVERS, seed=0),
            *(drow_stage2(f"{NAME}_day{k}", *LEVERS, "--fold", str(k), "--folds", "2", "--fold-by", "day", seed=0) for k in range(2))]
CHOSEN = [val_chosen(run, "--dataset", "drow", *BAL, needs=(run.name,)) for run in (FULL, *FOLDS)]
MEMORY_JOB = stage3(MEMORY, FULL / VAL_CHOSEN, [run / VAL_CHOSEN for run in FOLDS], "--dataset", "drow", *DROW_FROZEN, *BAL,
                    seed=0, needs=tuple(j.name for j in CHOSEN))
CALIBRATION = Job(name=f"{MEMORY}_calibrated", outputs=(RESULTS / f"phase4_calibration_{MEMORY}.json",), needs=(MEMORY,),
                  cli=("calibrate_rescore.py", "--memory", str(memory_of(MEMORY)), "--stage2", str(FULL / VAL_CHOSEN),
                       "--out", str(RESULTS / f"phase4_calibration_{MEMORY}.json"), "--write"))
SCORE = Job(name=f"{MEMORY}_scored", outputs=(RESULTS / f"phase4_score_{MEMORY}.json",), needs=(CALIBRATION.name,),
            cli=("train_takheliped.py", "score", "--dataset", "drow", *BAL, "--stage2", str(FULL / VAL_CHOSEN),
                 "--memory", str(memory_of(MEMORY)), "--test-strides", "1", "5", "--out", str(RESULTS / f"phase4_score_{MEMORY}.json")))
CLASSES = Job(name=f"{NAME}_s0_classes", outputs=(RESULTS / f"phase4_classes_{NAME}_s0.json",), needs=(CHOSEN[0].name,),
              cli=("merge_radius_sweep.py", "--stage2", str(FULL / VAL_CHOSEN), "--dataset", "drow", "--frog-mode", "balanced",
                   "--score-at", *DROW_DECODE, "--out", str(RESULTS / f"phase4_classes_{NAME}_s0.json")))
JOBS = [*TRAINING, *CHOSEN, MEMORY_JOB, CALIBRATION, SCORE, CLASSES]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
