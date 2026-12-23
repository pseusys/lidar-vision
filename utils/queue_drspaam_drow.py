#!/usr/bin/env python3
"""DR-SPAAM retrained on DROW on its released recipe, one seed (decided 2026-12-11): the like-for-like temporal reference.

Until now DR-SPAAM on DROW was its published weights scored here (69.08% streaming). Their `base_dr_spaam_drow_cfg.yaml`
is their DROW3 config with two changes: the network is DR-SPAAM (embedding 128, alpha 0.5, an 11-beam attention window,
56-point cutouts, which `DrSpaamDetector` carries) and it reads ten consecutive scans. DROW3's run of that recipe is
validated here (`queue_drow_validation.py`, 63.20%), so this is that run with those two changes. The first epoch is
timed: `--time-budget-h 30` stops the run after it, state kept, if 40 epochs would take longer, and the queue stops
for a decision; inside the budget it runs on by itself. The last weights are scored on test both windowed, a ten-scan
window re-encoded per frame, and streaming, the published algorithm.

    python queue_drspaam_drow.py --list
    python queue_drspaam_drow.py

Unmeasured until the first epoch: 10-30 hours of training, then about 3 hours of streaming evaluation. Launch detached
through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_drow_validation import DRSPAAM_RECIPE, DROW_RUNS, RESULTS
from queue_phase4 import GATE
from run_queue import Job, main

BUDGET_H = 30
WEIGHTS = DROW_RUNS / "drspaam_drow_recipe.pth"


def _dr_spaams(recipe: tuple) -> tuple:
    """DROW3's recipe with DR-SPAAM's network and its ten scans; the cutout is the network's own, so no `--drow-cutout`."""
    flags = list(recipe)
    flags[flags.index("--detector") + 1] = "drspaam"
    flags[flags.index("--time-frame") + 1] = "10"
    del flags[flags.index("--drow-cutout"):flags.index("--drow-cutout") + 2]
    return tuple(flags)


RECIPE = _dr_spaams(DRSPAAM_RECIPE)


def _scored(form: str, *flags: str) -> Job:
    out = RESULTS / f"drspaam_drow_recipe_test_{form}.json"
    return Job(name=f"drspaam_drow_recipe_{form}", outputs=(out,), needs=("drspaam_drow_recipe",),
               cli=("evaluate.py", "--dataset", "drow", "--split", "test", "--drspaam", str(WEIGHTS), "--eval-time-frame", "10",
                    *flags, "--no-bench", "--out", str(out)))


#: Uncached: at ten scans a cutout frame is ~1 MB, so caching DROW train's 17,665 would need ~17 GB of this host's 16.
JOBS = [Job(name="drspaam_drow_recipe", outputs=(WEIGHTS,),
            cli=("train.py", *RECIPE, "--no-frame-cache", "--resumable", "--time-budget-h", str(BUDGET_H),
                 "--out", str(WEIGHTS))),
        _scored("windowed"), _scored("streaming", "--stream")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
