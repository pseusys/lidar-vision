#!/usr/bin/env python3
"""DROW3 (`T=1`), DR-SPAAM and LFE on Sixth-Sense, one seed each (decided 2026-12-16): the row's third-party cells, which
until now only its authors' own model filled.

Each network trains on the recipe DR-SPAAM's repository gives it for DROW, the only one either publishes, flag for flag
(`queue_drow_validation.DRSPAAM_RECIPE`, `queue_drspaam_drow.RECIPE`); only the data changes. It trains on the official
partition's 64-ray camera crop, as TAKHeLiPeD's Sixth-Sense row does, and its last weights are read on the test
recording's full circle against OptiTrack, the stalled front laser's rows kept as input and left unscored, as that
row's other cells are read. DR-SPAAM is read both windowed and streaming, as on DROW. A cutout at the circle's seam is
padded, not wrapped round it, as their code reads JRDB's full circle.

LFE's two heads are trained by their own scripts as on DROW and JRDB (`queue_lfe_drow.lfe_jobs`), on the crop widened to
66 rays -- their network's pools take a multiple of 6, and the camera's 65 deg round up to it (decided 2026-12-18) -- and
their test scripts read the same full circle, which their network takes at any width (`lfe_on_drow.py`). Their PPN
trainer keeps the scans holding three people or more: 2,149 of the 66-ray crop's 42,701 training rows, and 37 of
val's 6,180 (their `DataLoader` on the written files, 2026-12-18).

    python queue_sixth_sense_third_party.py --list
    python queue_sixth_sense_third_party.py

Every job carries an estimate: the resource guard stops one past 1.5x it, and starts none that would end past the hard
stop. Each training's `--time-budget-h` is that same limit, so a run projected past it after its first epoch stops
there, its state kept. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from dataclasses import replace

import queue_drspaam_drow
from lfe_upstream import SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_CROP_SCAN, SIXTH_SENSE_DATA
from queue_drow_validation import DRSPAAM_RECIPE, RESULTS
from queue_lfe_drow import lfe_jobs
from queue_phase4 import GATE
from run_queue import HARD_STOP, REPO, Guard, Job, main

RUNS = REPO / "checkpoints_sixth_sense"
GUARD = Guard(hard_stop=HARD_STOP)
TRAIN_PARTITION, TEST_PARTITION = "official", "official-stall-unscored"


def _on_sixth_sense(recipe: tuple, dataset: str = "sixth-sense") -> tuple:
    """A DROW recipe with Sixth-Sense for its data -- the crop, or `sixth-sense-window`'s circle with the loss in the
    crop -- every other flag as published."""
    flags = list(recipe)
    flags[flags.index("--dataset") + 1] = dataset
    return (*flags, "--frog-mode", TRAIN_PARTITION)


def _trained(name: str, recipe: tuple, estimate_h: float, *flags: str, dataset: str = "sixth-sense") -> Job:
    weights = RUNS / f"{name}.pth"
    budget = GUARD.time_factor * estimate_h
    return Job(name=name, outputs=(weights,), estimate_h=estimate_h,
               cli=("train.py", *_on_sixth_sense(recipe, dataset), *flags, "--resumable", "--time-budget-h", f"{budget:g}",
                    "--out", str(weights)))


def _read(trained: Job, detector: str, form: str, estimate_h: float, *flags: str) -> Job:
    out = RESULTS / f"{trained.name}_test_circle{form}.json"
    return Job(name=f"{trained.name}_circle{form}", outputs=(out,), needs=(trained.name,), estimate_h=estimate_h,
               cli=("evaluate.py", "--dataset", "sixth-sense-circle", "--split", "test", "--frog-mode", TEST_PARTITION,
                    f"--{detector}", str(trained.outputs[0]), *flags, "--no-bench", "--out", str(out)))


#: DROW3 took 5.2 h on DROW, whose train split has about three times the beams of the crop's ~40,000 rows of 64.
DROW3 = _trained("drow3_sixth_sense", DRSPAAM_RECIPE, 4)
#: DR-SPAAM took ~25 min an epoch on DROW, uncached; ten-scan cutout frames of the crop's ~40,000 rows would take ~6 GB.
DR_SPAAM = _trained("drspaam_sixth_sense", queue_drspaam_drow.RECIPE, 12, "--no-frame-cache")

#: Hours each step of LFE's chain is given, on the CPU: on DROW's 450 beams an epoch took 26 s for the segmentation head
#: and 16 s for PPN, at most 100 epochs each, and the crop is 66 rays; the test scripts read the circle's 8,335 scans.
LFE_HOURS = {"export": 0.25, "seg": 1.0, "ppn": 1.0, "seg_on_test": 0.25, "ppn_on_test": 0.5,
             "seg_test_scored": 0.25, "ppn_test_scored": 0.25}
LFE = [replace(job, estimate_h=LFE_HOURS[job.name.removeprefix("lfe_sixth-sense_")])
       for job in lfe_jobs("sixth-sense", SIXTH_SENSE_DATA, ("test",), scan=SIXTH_SENSE_CROP_SCAN,
                           test_scan=SIXTH_SENSE_CIRCLE_SCAN)]

JOBS = [*LFE, DROW3, _read(DROW3, "drow", "", 0.5),
        DR_SPAAM, _read(DR_SPAAM, "drspaam", "_windowed", 1.5, "--eval-time-frame", "10"),
        _read(DR_SPAAM, "drspaam", "_streaming", 3, "--eval-time-frame", "10", "--stream")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
