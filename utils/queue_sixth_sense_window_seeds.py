#!/usr/bin/env python3
"""Sixth-Sense's memory trained on the full circle, finalised on seeds 0 and 2, read on the test the owner chose
(2026-12-06: `-stall-unscored` reports Sixth-Sense's test).

Seed 1 screened it (`queue_sixth_sense_window_memory.py`): trained on the full circle, its loss and val's AP inside
the camera's window, it is the one reading of the memory that gains inside the window once the stalled front laser's
rows are left unscored. Here seeds 0 and 2 train the same memory on their own wrapped networks, so the reading has a
seed spread, and every figure is read on `official-stall-unscored`, filed under `results/sixth_sense_stall/` where the
stall queue filed seed 1's. Phase 4's circle readings of stage 2 and of its own memory are the same commands, which the
stall queue already re-read for every seed, so they are not run again. `sixth_sense_window.py` has no stall variant and
is left out; the scores on the `sixth-sense-window` view are the readings inside the window. Seed 1's circle ranking is
re-read on this test too, which the stall queue did not do.

    python queue_sixth_sense_window_seeds.py --list
    python queue_sixth_sense_window_seeds.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace
from typing import List

from queue_phase4 import GATE
from queue_sixth_sense_stall import _without, re_read, released
from queue_sixth_sense_window_memory import SCREEN, WindowMemory, window_memory
from run_queue import Job, main

SEEDS = (0, 2)
VARIANT = "stall-unscored"


def on_the_chosen_test(job: Job) -> Job:
    """`job` read on `official-stall-unscored`, filed beside the stall queue's figures, still waiting on what it read."""
    return replace(re_read(job, VARIANT), needs=job.needs)


def finalised(window: WindowMemory) -> List[Job]:
    """One seed's wrap stamps, memory and calibration, and each of its readings no other queue has made on this test."""
    done = released()
    scores = [on_the_chosen_test(j) for j in window.scores if _without(j.cli, "--out") not in done]
    return [*window.stamps, window.training, window.calibration, *scores, on_the_chosen_test(window.ranking)]


JOBS = [*(job for seed in SEEDS for job in finalised(window_memory(seed))), replace(on_the_chosen_test(SCREEN.ranking), needs=())]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
