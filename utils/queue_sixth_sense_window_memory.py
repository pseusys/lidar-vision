#!/usr/bin/env python3
"""Sixth-Sense's memory trained on the full circle, its loss inside the camera's window, screened at one seed (owner,
2026-12-04).

Trained on the camera's crop, the memory loses on Sixth-Sense's test because the head pans: a person who left the
window starts a new slot when they come back, a fixed object finds its old one, and the memory learns to read an old
slot as a person. Fed the full circle at test, the same weights lose far less inside the window (seed 1: -9.5 pp
against -12.4 on the crop). Here the memory is also trained that way: phase 4's memory in everything but what it reads,
the `sixth-sense-window` dataset -- every candidate round the circle from the crop-trained stage 2 and its fold
networks wrapped (`stamp_circular.py`), the loss and val's AP inside the window alone, where the labels are.

Seed 1, as the features screen: the seed still losing inside the window and on the full circle. Read inside the window
(OptiTrack and the head camera's tracker) and over the full circle, beside stage 2 alone and phase 4's memory on the
same wrapped network -- whose window figures `sixth_sense_window.py` already gave, which checks the new scorer -- plus
the window reading and the circle's ranking split for the new memory.

    python queue_sixth_sense_window_memory.py --list
    python queue_sixth_sense_window_memory.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import (FLOOR, GATE, JRDB_FROZEN, RESULTS, WRAPPED, _sixth_sense_runs, memory_of, sixth_sense_readings,
                          sixth_sense_stage3_name, stage3)
from queue_sixth_sense_features import SEED, STAMP as FOLD0_STAMP
from run_queue import Job, main

FULL, FOLDS = _sixth_sense_runs(SEED)
STAGE2 = FULL / WRAPPED
_, FULL_STAMP, _, _ = sixth_sense_readings(SEED, trained=False)
FOLD1_STAMP = Job(name=f"{FOLDS[1].name}_circular", outputs=(FOLDS[1] / WRAPPED,), cli=("stamp_circular.py", str(FOLDS[1] / "step2_calibration.best.pth")))
STAMPS = (FULL_STAMP, FOLD0_STAMP, FOLD1_STAMP)

NAME = f"sixth_sense_field_k5_enclose_window_oof_nofeat_long_slots64_stage3_s{SEED}"
WINDOW_MEMORY, PHASE4_MEMORY = memory_of(NAME), memory_of(sixth_sense_stage3_name(SEED))
MEMORY_JOB = stage3(NAME, STAGE2, [run / WRAPPED for run in FOLDS], "--dataset", "sixth-sense-window", *FLOOR, *JRDB_FROZEN,
                    "--chunk-s", "10", seed=SEED, needs=tuple(j.name for j in STAMPS))
CALIBRATION = Job(name=f"{NAME}_calibrated", outputs=(RESULTS / f"sixth_sense_window_memory_calibration_s{SEED}.json",), needs=(NAME,),
                  cli=("calibrate_rescore.py", "--memory", str(WINDOW_MEMORY), "--stage2", str(STAGE2),
                       "--out", str(RESULTS / f"sixth_sense_window_memory_calibration_s{SEED}.json"), "--write"))

#: What each reading is: stage 2 alone, the new memory, phase 4's crop-trained memory -- and what it waits on.
READ = (("stage2", None, ()), ("window_trained", WINDOW_MEMORY, (CALIBRATION.name,)), ("phase4", PHASE4_MEMORY, ()))
VIEWS = (("window", "sixth-sense-window"), ("window_tracker", "sixth-sense-window-tracker"), ("circle", "sixth-sense-circle"))


def score(view: str, dataset: str, what: str, memory, needs: tuple) -> Job:
    out = RESULTS / f"sixth_sense_window_memory_score_{view}_{what}_s{SEED}.json"
    return Job(name=out.stem, outputs=(out,), needs=(FULL_STAMP.name, *needs),
               cli=("train_takheliped.py", "score", "--dataset", dataset, "--stage2", str(STAGE2),
                    *(("--memory", str(memory)) if memory else ()), "--test-strides", "1", "5", "--out", str(out)))


SCORES = [score(view, dataset, what, memory, needs) for view, dataset in VIEWS for what, memory, needs in READ]
WINDOW_OUT = RESULTS / f"sixth_sense_window_memory_window_s{SEED}.json"
WINDOW = Job(name=WINDOW_OUT.stem, outputs=(WINDOW_OUT,), needs=(CALIBRATION.name,),
             cli=("sixth_sense_window.py", "--stage2", str(STAGE2), "--memory", str(WINDOW_MEMORY), "--out", str(WINDOW_OUT)))
RANKING_OUT = RESULTS / f"sixth_sense_ranking_window_memory_circle_test_s{SEED}.json"
RANKING = Job(name=RANKING_OUT.stem, outputs=(RANKING_OUT,), needs=(CALIBRATION.name,),
              cli=("sixth_sense_ranking.py", "--stage2", str(STAGE2), "--memory", str(WINDOW_MEMORY), "--dataset", "sixth-sense-circle",
                   "--split", "test", "--out", str(RANKING_OUT)))
JOBS = [*STAMPS, MEMORY_JOB, CALIBRATION, *SCORES, WINDOW, RANKING]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
