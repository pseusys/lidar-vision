#!/usr/bin/env python3
"""Sixth-Sense's memory reading stage 2's decoder features, screened at one seed (owner, 2026-12-04).

The memory has been featureless since phase 3, and on Sixth-Sense's test it treats a fixed object that stage 2 takes for
a person the way it treats a person standing still. Whether stage 2's decoder features tell the two apart is read here:
phase 4's memory at this seed in everything but `--candidate-features`. A memory reading the features has learned only
the networks that produced them, so fold network 0 serves it at val and test, and everything it is compared with is
read on that same network -- fold 0 alone, and phase 4's featureless memory, which serves any stage 2. The two
memories then differ in the features alone.

Seed 1, the seed still losing inside the camera window (-9.5 pp) and on the full circle (-5.1 pp); seeds 0 and 2 are
near even there and could not show a fix. Each of the three is read on the crop (OptiTrack and the head camera's
tracker), on the full circle with fold 0 wrapped round it, inside the camera window of the full circle
(`sixth_sense_window.py`), and split by `sixth_sense_ranking.py` on the crop and on the circle.

    python queue_sixth_sense_features.py --list
    python queue_sixth_sense_features.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_phase4 import (BEST, FLOOR, GATE, JRDB_FROZEN, RESULTS, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, SLOTS, WRAPPED,
                          _sixth_sense_runs, memory_of, sixth_sense_stage3_name)
from run_queue import CHECKPOINTS, Job, main

SEED = 1
FULL, FOLDS = _sixth_sense_runs(SEED)
FOLD0, FOLD0_CIRCULAR = FOLDS[0] / BEST, FOLDS[0] / WRAPPED
NAME = f"sixth_sense_field_k5_enclose_oof_feat_long_slots64_stage3_s{SEED}"
FEATURES, FEATURELESS = memory_of(NAME), memory_of(sixth_sense_stage3_name(SEED))
TRACKER = ("--dataset", "sixth-sense-tracker")

MEMORY_JOB = Job(name=NAME, outputs=(CHECKPOINTS / NAME / "step3a_results.json",),
                 cli=("train_takheliped.py", "step3a", *SIXTH_SENSE, *FLOOR, *JRDB_FROZEN, "--chunk-s", "10",
                      "--stage2", str(FOLD0), "--fold-stage2", *(str(run / BEST) for run in FOLDS), "--candidate-features",
                      *SLOTS, "--seed", str(SEED), "--out-dir", str(CHECKPOINTS / NAME), "--resume"))
STAMP = Job(name=f"{FOLDS[0].name}_circular", outputs=(FOLD0_CIRCULAR,), cli=("stamp_circular.py", str(FOLD0)))
CALIBRATION = Job(name=f"{NAME}_calibrated", outputs=(RESULTS / f"sixth_sense_calibration_{NAME}.json",), needs=(NAME,),
                  cli=("calibrate_rescore.py", "--memory", str(FEATURES), "--stage2", str(FOLD0),
                       "--out", str(RESULTS / f"sixth_sense_calibration_{NAME}.json"), "--write"))

#: What each reading is: stage 2 alone, the new memory, phase 4's featureless memory -- and what it waits on.
READ = (("stage2", None, ()), ("features", FEATURES, (CALIBRATION.name,)), ("featureless", FEATURELESS, ()))
VIEWS = (("crop", SIXTH_SENSE, FOLD0, ()), ("tracker_crop", TRACKER, FOLD0, ()),
         ("circle_wrapped", SIXTH_SENSE_CIRCLE, FOLD0_CIRCULAR, (STAMP.name,)))


def score(view: str, flags: tuple, stage2, what: str, memory, needs: tuple) -> Job:
    out = RESULTS / f"sixth_sense_fold0_score_{view}_{what}_s{SEED}.json"
    return Job(name=out.stem, outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), *(("--memory", str(memory)) if memory else ()),
                    "--test-strides", "1", "5", "--out", str(out)))


def window(what: str, memory, needs: tuple) -> Job:
    out = RESULTS / f"sixth_sense_fold0_window_{what}_s{SEED}.json"
    return Job(name=out.stem, outputs=(out,), needs=(STAMP.name, *needs),
               cli=("sixth_sense_window.py", "--stage2", str(FOLD0_CIRCULAR), "--memory", str(memory), "--out", str(out)))


def ranking(view: str, what: str, memory, needs: tuple) -> Job:
    crop = view == "test_optitrack"
    out = RESULTS / f"sixth_sense_ranking_fold0_{view}_{what}_s{SEED}.json"
    return Job(name=out.stem, outputs=(out,), needs=needs if crop else (STAMP.name, *needs),
               cli=("sixth_sense_ranking.py", "--stage2", str(FOLD0 if crop else FOLD0_CIRCULAR), "--memory", str(memory),
                    "--dataset", "sixth-sense" if crop else "sixth-sense-circle", "--split", "test",
                    *(("--other-labels", "sensor") if crop else ()), "--out", str(out)))


SCORES = [score(view, flags, stage2, what, memory, (*view_needs, *needs))
          for view, flags, stage2, view_needs in VIEWS for what, memory, needs in READ]
WINDOWS = [window(what, memory, needs) for what, memory, needs in READ if memory]
RANKINGS = [ranking(view, what, memory, needs) for view in ("test_optitrack", "circle_test") for what, memory, needs in READ if memory]
JOBS = [MEMORY_JOB, STAMP, CALIBRATION, *SCORES, *WINDOWS, *RANKINGS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
