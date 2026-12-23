#!/usr/bin/env python3
"""Sixth-Sense's cells in one queue (decided 2026-12-18): its authors' network trained on DROW, JRDB and FROG
(`queue_sixth_sense_model.py`), and DROW3, DR-SPAAM and LFE trained on Sixth-Sense (`queue_sixth_sense_third_party.py`),
each job as its own queue declares it, under the one resource guard both share.

The runner takes the jobs a dependency level at a time, in the order declared within a level: every export and the two
cutout trainings first, then every training on what was exported and every reading of a finished training, then the
scorings. A job that fails leaves the jobs that need it unstarted and the others running.

    python queue_sixth_sense_cells.py --list
    python queue_sixth_sense_cells.py

34 h if every job ran to its estimate, the guard's limit for each 1.5x that; nothing starts that would end past the
hard stop. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
import queue_sixth_sense_model
import queue_sixth_sense_third_party
from queue_phase4 import GATE
from run_queue import main

GUARD = queue_sixth_sense_model.GUARD
JOBS = [*queue_sixth_sense_model.JOBS, *queue_sixth_sense_third_party.JOBS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
