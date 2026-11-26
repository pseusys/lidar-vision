#!/usr/bin/env python3
"""Sixth-Sense as a fourth dataset, one seed, before phase 4 (owner, 2026-11-26).

JRDB's recipe, flag for flag, on the camera's 64-ray crop of the fused scan (`--dataset sixth-sense`): the per-beam
stage 2 with the synthetic room, two fold networks by recording index, the featureless out-of-fold memory at 64 slots
with the 45-epoch floor. The range is the fused scan's own 10 m. Then phase 4's readings:

- the score calibration fitted on val (`calibrate_rescore.py --write`);
- the test, twice with the same weights: on the crop (`sixth-sense`), the headline, and on the full circle against
  OptiTrack (`sixth-sense-circle`), the scope of the authors' figures -- the whole detector and stage 2 alone;
- last, alone on the host, the CPU latency on each view, 2,000 consecutive test scans at batch 1.

    python queue_sixth_sense.py --list
    python queue_sixth_sense.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_jrdb import BEST, FROZEN
from queue_phase2 import ENCLOSED
from queue_phase4 import FLOOR, RESULTS, memory_of, stage3
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

SEED = 0
NAME = "sixth_sense_field_k5_enclose"
CROP = ("--dataset", "sixth-sense")
CIRCLE = ("--dataset", "sixth-sense-circle")
#: JRDB's stage-2 recipe (`queue_jrdb.RECIPE`) with the fused scan's own 10 m in place of JRDB's 25 m.
RECIPE =("--max-range-m", "10", "--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3", "--label-radius", "0.4")

FULL = CHECKPOINTS / f"{NAME}_s{SEED}"
FOLDS = [CHECKPOINTS / f"{NAME}_fold{k}_s{SEED}" for k in range(2)]
STAGE2 = [Job(name=run.name, outputs=(run / "step2_results.json",),
              cli=("train_takheliped.py", "step2", *CROP, *RECIPE, *ENCLOSED, *fold, "--seed", str(SEED), "--out-dir", str(run), "--resume"))
          for run, fold in [(FULL, ()), *((run, ("--fold", str(k), "--folds", "2")) for k, run in enumerate(FOLDS))]]

MEMORY_NAME = f"{NAME}_oof_nofeat_long_slots64_stage3_s{SEED}"
MEMORY = stage3(MEMORY_NAME, FULL / BEST, [run / BEST for run in FOLDS], *CROP, *FLOOR, *FROZEN, "--chunk-s", "10",
                seed=SEED, needs=tuple(run.name for run in (FULL, *FOLDS)))

CALIBRATION = Job(name=f"{MEMORY_NAME}_calibrated", outputs=(RESULTS / f"sixth_sense_calibration_{MEMORY_NAME}.json",),
                  needs=(MEMORY_NAME,),
                  cli=("calibrate_rescore.py", "--memory", str(memory_of(MEMORY_NAME)), "--stage2", str(FULL / BEST),
                       "--out", str(RESULTS / f"sixth_sense_calibration_{MEMORY_NAME}.json"), "--write"))


#: The crop-trained stage 2 read round the full circle (`stamp_circular`): circular padding is adopted for full-circle
#: scans (owner, 2026-11-26), and the crop it trained on has no seam, so the wrap is switched on at scoring alone.
WRAPPED = FULL / "step2_calibration.best.circular.pth"
STAMP = Job(name=f"{FULL.name}_circular", outputs=(WRAPPED,), needs=(FULL.name,), cli=("stamp_circular.py", str(FULL / BEST)))


def score(view: str, flags: tuple, memory: bool, stage2=FULL / BEST, needs: tuple = (CALIBRATION.name,)) -> Job:
    """The test scored on one view, by the whole detector or by stage 2 alone."""
    what = "whole" if memory else "stage2"
    out = RESULTS / f"sixth_sense_score_{view}_{what}.json"
    return Job(name=f"sixth_sense_score_{view}_{what}", outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2),
                    *(("--memory", str(memory_of(MEMORY_NAME))) if memory else ()),
                    "--test-strides", "1", "5", "--out", str(out)))


SCORES = [score(view, flags, memory) for view, flags in (("crop", CROP), ("circle", CIRCLE)) for memory in (True, False)] + \
         [score("circle_wrapped", CIRCLE, memory, WRAPPED, (CALIBRATION.name, STAMP.name)) for memory in (True, False)]

LATENCY = [Job(name=f"sixth_sense_latency_{view}_cpu", outputs=(RESULTS / f"sixth_sense_latency_{view}" / "latency_cpu_t4.json",),
               needs=(CALIBRATION.name, STAMP.name),
               cli=("tracking_baselines.py", "latency", *flags, "--stage2", str(stage2), "--memory", str(memory_of(MEMORY_NAME)),
                    "--device", "cpu", "--threads", "4", "--frames", "2000", "--out", str(RESULTS / f"sixth_sense_latency_{view}")))
           for view, flags, stage2 in (("crop", CROP, FULL / BEST), ("circle", CIRCLE, WRAPPED))]

JOBS = [*STAGE2, MEMORY, CALIBRATION, STAMP, *SCORES, *LATENCY]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
