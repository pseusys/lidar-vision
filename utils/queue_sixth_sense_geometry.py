#!/usr/bin/env python3
"""Sixth-Sense's `geometry-balanced` partition trained and read at one seed (decided 2026-12-04).

Sessions whole and every split's enclosed share balanced (`utils/sixth_sense_partition.py`). Its test is no longer the
OptiTrack recording alone, so it is scored on the crop against the head camera's tracker -- train's and val's own setup
-- which `queue_sixth_sense_balanced.py` and the val-setup reading of 2026-12-04 read for `balanced` and official. One seed, as every second
partition: read and decided on before anything more runs.

    python queue_sixth_sense_geometry.py --list
    python queue_sixth_sense_geometry.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import (BEST, GATE, RESULTS, SIXTH_SENSE, _sixth_sense_runs, memory_of, sixth_sense, sixth_sense_score,
                          sixth_sense_stage3_name)
from run_queue import Job, main

NAME = "sixth_sense_geometry_field_k5_enclose"
GEO = ("--frog-mode", "geometry-balanced")
FLAGS, TRACKER = (*SIXTH_SENSE, *GEO), ("--dataset", "sixth-sense-tracker", *GEO)
SEED = 0

TRAINING, MEMORY_JOB = sixth_sense(SEED, name=NAME, flags=FLAGS)
MEMORY = MEMORY_JOB.name
STAGE2 = _sixth_sense_runs(SEED, NAME)[0] / BEST
CALIBRATION = Job(name=f"{MEMORY}_calibrated", outputs=(RESULTS / f"sixth_sense_calibration_{MEMORY}.json",), needs=(MEMORY,),
                  cli=("calibrate_rescore.py", "--memory", str(memory_of(sixth_sense_stage3_name(SEED, NAME))), "--stage2", str(STAGE2),
                       "--out", str(RESULTS / f"sixth_sense_calibration_{MEMORY}.json"), "--write"))
SCORES = [sixth_sense_score(SEED, "crop", TRACKER, whole, STAGE2, (CALIBRATION.name,), NAME, "geometry_tracker_") for whole in (True, False)]
JOBS = [*TRAINING, MEMORY_JOB, CALIBRATION, *SCORES]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
