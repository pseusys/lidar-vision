#!/usr/bin/env python3
"""Sixth-Sense's test read in train's and val's own setup: six scores, no training (decided 2026-12-03).

Every seed's calibrated memory and its stage 2 scored on the camera's crop against the head camera's tracker labels --
the field of view and the label source train and val carry -- beside phase 4's crop and wrapped-circle scores against
OptiTrack. The condition, fixed before the run (`TODO.md`): the memory ahead of stage 2 here means a label or view
transfer issue, and Sixth-Sense is reported on this crop like every other dataset; still behind means it is not one.

    python queue_sixth_sense_tracker.py --list
    python queue_sixth_sense_tracker.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import BEST, SEEDS, _sixth_sense_runs, sixth_sense_score
from queue_stage2_screens import SCREENS_GATE
from run_queue import main

TRACKER = ("--dataset", "sixth-sense-tracker")
JOBS = [sixth_sense_score(seed, "crop", TRACKER, memory, _sixth_sense_runs(seed)[0] / BEST, (), tag="tracker_")
        for seed in (0, *SEEDS["sixth-sense"]) for memory in (True, False)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
