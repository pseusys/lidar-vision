#!/usr/bin/env python3
"""Sixth-Sense's `balanced` partition trained and read at one seed, as phase 4 read the official one (owner, 2026-12-04).

One seed, as every second partition is: a new split is a screen, read and decided on before anything more runs (owner,
2026-12-04: "we normally only test one seed... let's run one seed, then check the results").

`balanced` removes official's one flaw: its val is the session of a training recording made 18 minutes earlier in the
same room, so model selection and calibration were tuned on a near-replay of training (`sixth_sense_dataset.py`,
`SIXTH_SENSE_PARTITIONS`). Each seed trains phase 4's Sixth-Sense recipe on it -- stage 2, two fold networks, the
memory -- and is read as phase 4 read Sixth-Sense: calibrated on the new val, its crop scored against OptiTrack and
against the head camera's tracker, its wrapped circle scored, and its camera window read. Test is official's, so every
reading compares with phase 4's.

    python queue_sixth_sense_balanced.py --list
    python queue_sixth_sense_balanced.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import BEST, GATE, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, _sixth_sense_runs, sixth_sense, sixth_sense_readings, sixth_sense_score
from run_queue import main

NAME = "sixth_sense_balanced_field_k5_enclose"
BAL = ("--frog-mode", "balanced")
FLAGS, CIRCLE, TRACKER = (*SIXTH_SENSE, *BAL), (*SIXTH_SENSE_CIRCLE, *BAL), ("--dataset", "sixth-sense-tracker", *BAL)
ALL_SEEDS = (0,)

TRAINING, READINGS = [], []
for seed in ALL_SEEDS:
    jobs, memory = sixth_sense(seed, name=NAME, flags=FLAGS)
    TRAINING += [*jobs, memory]
    calibration, stamp, scores, window = sixth_sense_readings(seed, trained=True, name=NAME, tag="balanced_", flags=FLAGS, circle=CIRCLE)
    tracker = [sixth_sense_score(seed, "crop", TRACKER, whole, _sixth_sense_runs(seed, NAME)[0] / BEST, (calibration.name,), NAME,
                                 "balanced_tracker_") for whole in (True, False)]
    READINGS += [calibration, stamp, *scores, window, *tracker]
JOBS = [*TRAINING, *READINGS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
