#!/usr/bin/env python3
"""JRDB read from a knee-height slice of its two Velodynes -- Li2Former's JRDB input -- as a second JRDB partition, one
seed (decided 2026-11-26; started 2026-12-11).

Li2Former's 81.4% and its baseline rows on JRDB (DROW3 76.5%, DR-SPAAM 76.8%) were measured on this kind of slice, not
on the robot's 2D lasers this project trains JRDB on, so no number here could be set beside theirs. `knee-slice`
(`utils/extract_jrdb_knee.py`) is the same split from that slice. This trains phase 4's JRDB seed 0 on it with nothing
else changed -- stage 2, its two fold networks, the featureless out-of-fold memory -- then calibrates and scores the
memory as phase 4 reads JRDB's.

    python queue_jrdb_knee.py --list
    python queue_jrdb_knee.py

About four hours, as a JRDB seed takes. The slice must be extracted first (`memory/commands.md`). Launch detached
through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import BEST, GATE, JRDB, JRDB_NAME, RESULTS, jrdb, memory_of
from run_queue import Job, main

NAME = f"{JRDB_NAME}_knee"
KNEE = (*JRDB, "--frog-mode", "knee-slice")

_jobs, MEMORY = jrdb(0, NAME, KNEE)
STAGE2 = _jobs[0].outputs[0].parent / BEST
CALIBRATION, SCORE = RESULTS / f"knee_calibration_{MEMORY.name}.json", RESULTS / f"knee_score_{MEMORY.name}.json"
JOBS = [*_jobs, MEMORY,
        Job(name=f"{MEMORY.name}_calibrated", outputs=(CALIBRATION,), needs=(MEMORY.name,),
            cli=("calibrate_rescore.py", "--memory", str(memory_of(MEMORY.name)), "--stage2", str(STAGE2),
                 "--out", str(CALIBRATION), "--write")),
        Job(name=f"{MEMORY.name}_scored", outputs=(SCORE,), needs=(f"{MEMORY.name}_calibrated",),
            cli=("train_takheliped.py", "score", *KNEE, "--stage2", str(STAGE2), "--memory", str(memory_of(MEMORY.name)),
                 "--test-strides", "1", "5", "--out", str(SCORE)))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
