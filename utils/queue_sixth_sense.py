#!/usr/bin/env python3
"""Sixth-Sense as a fourth dataset, one seed, before phase 4 (owner, 2026-11-26).

JRDB's recipe, flag for flag, on the camera's 64-ray crop of the fused scan (`--dataset sixth-sense`): the per-beam
stage 2 with the synthetic room, two fold networks by recording index, the featureless out-of-fold memory at 64 slots
with the 45-epoch floor. The range is the fused scan's own 10 m. Then phase 4's readings:

- the score calibration fitted on val (`calibrate_rescore.py --write`);
- the test, with the same weights: on the crop (`sixth-sense`), on the full circle against OptiTrack
  (`sixth-sense-circle`), the scope of the authors' figures, and on the circle with the wrap on at inference -- the
  whole detector and stage 2 alone;
- the wrapped circle scored inside the camera's window (`sixth_sense_window.py`), added 2026-11-27;
- the plug-ins' condition, added 2026-11-27: the frozen FROG stage 2 at one seed, since the test room is in training;
- last, alone on the host, the CPU latency on each view, 2,000 consecutive test scans at batch 1.

The seed is built by `queue_phase4.sixth_sense`, which trains seeds 1-2 the same way; this file is seed 0's record.

    python queue_sixth_sense.py --list
    python queue_sixth_sense.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_jrdb import BEST
from queue_phase4 import (RESULTS, SIXTH_SENSE as CROP, SIXTH_SENSE_CIRCLE as CIRCLE, SIXTH_SENSE_RECIPE, WRAPPED as WRAPPED_NAME,
                          memory_of, sixth_sense, sixth_sense_readings, sixth_sense_score, sixth_sense_stage3_name)
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

SEED = 0
FULL = CHECKPOINTS / f"sixth_sense_field_k5_enclose_s{SEED}"
STAGE2, MEMORY = sixth_sense(SEED)
MEMORY_NAME = sixth_sense_stage3_name(SEED)
CALIBRATION, STAMP, _SCORES, WINDOW = sixth_sense_readings(SEED)
#: The crop-trained stage 2 read round the full circle (`stamp_circular`): circular padding is adopted for full-circle
#: scans (owner, 2026-11-26), and the crop it trained on has no seam, so the wrap is switched on at scoring alone.
WRAPPED = FULL / WRAPPED_NAME
#: Seed 0 was also scored round the circle without the wrap, before the owner adopted it there (2026-11-27).
SCORES = _SCORES[:2] + [sixth_sense_score(SEED, "circle", CIRCLE, memory, FULL / BEST, (CALIBRATION.name,)) for memory in (True, False)] + _SCORES[2:]

#: The plug-ins' condition on a fourth dataset (2026-11-27): Sixth-Sense's test room is in training (`lab`, the day
#: before), so by section 4.1 of `docs/ARCHITECTURE.md` its stage 2 should not need the per-beam norm, kernel 5 or the
#: synthetic room. The frozen FROG stage 2 with Sixth-Sense's range and labels, one seed, read by stage 2 alone.
CONDITION_DIR = CHECKPOINTS / f"sixth_sense_frozen_stage2_s{SEED}"
CONDITION = Job(name=CONDITION_DIR.name, outputs=(CONDITION_DIR / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *CROP, *SIXTH_SENSE_RECIPE, "--seed", str(SEED), "--out-dir", str(CONDITION_DIR),
                     "--resume"))
CONDITION_STAMP = Job(name=f"{CONDITION_DIR.name}_circular", outputs=(CONDITION_DIR / WRAPPED_NAME,), needs=(CONDITION.name,),
                      cli=("stamp_circular.py", str(CONDITION_DIR / BEST)))


def _condition_score(view: str, flags: tuple, stage2, needs: tuple) -> Job:
    out = RESULTS / f"sixth_sense_condition_score_{view}_stage2.json"
    return Job(name=f"sixth_sense_condition_score_{view}_stage2", outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), "--test-strides", "1", "5", "--out", str(out)))


CONDITION_SCORES = [_condition_score("crop", CROP, CONDITION_DIR / BEST, (CONDITION.name,)),
                    _condition_score("circle", CIRCLE, CONDITION_DIR / BEST, (CONDITION.name,)),
                    _condition_score("circle_wrapped", CIRCLE, CONDITION_DIR / WRAPPED_NAME, (CONDITION.name, CONDITION_STAMP.name))]

LATENCY = [Job(name=f"sixth_sense_latency_{view}_cpu", outputs=(RESULTS / f"sixth_sense_latency_{view}" / "latency_cpu_t4.json",),
               needs=(CALIBRATION.name, STAMP.name),
               cli=("tracking_baselines.py", "latency", *flags, "--stage2", str(stage2), "--memory", str(memory_of(MEMORY_NAME)),
                    "--device", "cpu", "--threads", "4", "--frames", "2000", "--out", str(RESULTS / f"sixth_sense_latency_{view}")))
           for view, flags, stage2 in (("crop", CROP, FULL / BEST), ("circle", CIRCLE, WRAPPED))]

JOBS = [*STAGE2, MEMORY, CALIBRATION, STAMP, *SCORES, WINDOW, CONDITION, CONDITION_STAMP, *CONDITION_SCORES, *LATENCY]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
