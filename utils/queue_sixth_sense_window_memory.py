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
the window reading and the circle's ranking split for the new memory. `window_memory(seed)` builds any seed's jobs;
seeds 0 and 2 run from `queue_sixth_sense_window_seeds.py`, on the test the owner chose.

    python queue_sixth_sense_window_memory.py --list
    python queue_sixth_sense_window_memory.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from queue_phase4 import (FLOOR, GATE, JRDB_FROZEN, RESULTS, WRAPPED, _sixth_sense_runs, memory_of, sixth_sense_readings,
                          sixth_sense_stage3_name, stage3)
from queue_sixth_sense_features import SEED
from run_queue import Job, main

#: The views each memory is read in, by the name their files take.
VIEWS = (("window", "sixth-sense-window"), ("window_tracker", "sixth-sense-window-tracker"), ("circle", "sixth-sense-circle"))


@dataclass(frozen=True)
class WindowMemory:
    """One seed's memory trained on the full circle, and everything read from it."""

    stage2: Path
    memory: Path
    phase4: Path
    stamps: Tuple[Job, ...]
    training: Job
    calibration: Job
    scores: Tuple[Job, ...]
    window: Job
    ranking: Job

    @property
    def jobs(self) -> List[Job]:
        return [*self.stamps, self.training, self.calibration, *self.scores, self.window, self.ranking]


def window_memory(seed: int) -> WindowMemory:
    """`seed`'s crop-trained stage 2 and fold networks wrapped round the circle, the memory trained on them, calibrated,
    and read: stage 2 alone, the new memory and phase 4's in each of `VIEWS`, the window reading, the circle's ranking."""
    full, folds = _sixth_sense_runs(seed)
    stage2 = full / WRAPPED
    _, full_stamp, _, _ = sixth_sense_readings(seed, trained=False)
    stamps = (full_stamp, *(Job(name=f"{run.name}_circular", outputs=(run / WRAPPED,), cli=("stamp_circular.py", str(run / "step2_calibration.best.pth")))
                            for run in folds))
    name = f"sixth_sense_field_k5_enclose_window_oof_nofeat_long_slots64_stage3_s{seed}"
    memory, phase4 = memory_of(name), memory_of(sixth_sense_stage3_name(seed))
    training = stage3(name, stage2, [run / WRAPPED for run in folds], "--dataset", "sixth-sense-window", *FLOOR, *JRDB_FROZEN,
                      "--chunk-s", "10", seed=seed, needs=tuple(j.name for j in stamps))
    calibrated = RESULTS / f"sixth_sense_window_memory_calibration_s{seed}.json"
    calibration = Job(name=f"{name}_calibrated", outputs=(calibrated,), needs=(name,),
                      cli=("calibrate_rescore.py", "--memory", str(memory), "--stage2", str(stage2), "--out", str(calibrated), "--write"))

    def score(view: str, dataset: str, what: str, read, needs: tuple) -> Job:
        out = RESULTS / f"sixth_sense_window_memory_score_{view}_{what}_s{seed}.json"
        return Job(name=out.stem, outputs=(out,), needs=(full_stamp.name, *needs),
                   cli=("train_takheliped.py", "score", "--dataset", dataset, "--stage2", str(stage2),
                        *(("--memory", str(read)) if read else ()), "--test-strides", "1", "5", "--out", str(out)))

    #: What each reading is -- stage 2 alone, the new memory, phase 4's crop-trained memory -- and what it waits on.
    readings = (("stage2", None, ()), ("window_trained", memory, (calibration.name,)), ("phase4", phase4, ()))
    scores = tuple(score(view, dataset, what, read, needs) for view, dataset in VIEWS for what, read, needs in readings)
    window_out = RESULTS / f"sixth_sense_window_memory_window_s{seed}.json"
    window = Job(name=window_out.stem, outputs=(window_out,), needs=(calibration.name,),
                 cli=("sixth_sense_window.py", "--stage2", str(stage2), "--memory", str(memory), "--out", str(window_out)))
    ranking_out = RESULTS / f"sixth_sense_ranking_window_memory_circle_test_s{seed}.json"
    ranking = Job(name=ranking_out.stem, outputs=(ranking_out,), needs=(calibration.name,),
                  cli=("memory_ranking.py", "--stage2", str(stage2), "--memory", str(memory), "--dataset", "sixth-sense-circle",
                       "--split", "test", "--out", str(ranking_out)))
    return WindowMemory(stage2, memory, phase4, stamps, training, calibration, scores, window, ranking)


SCREEN = window_memory(SEED)
STAGE2, WINDOW_MEMORY, PHASE4_MEMORY, MEMORY_JOB = SCREEN.stage2, SCREEN.memory, SCREEN.phase4, SCREEN.training
JOBS = SCREEN.jobs

if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
