#!/usr/bin/env python3
"""The near-range merge chosen on val, one seed (decided 2026-11-28): the first half, the sweeps.

On JRDB at 0-1 m the whole detector misses fewer people than the cutout but reports 0.216 false positives a frame against
its 0.019, 0.095 of them beside a person -- one near person decoded twice. Wider median windows and drawing near scans
more often did not reach it (`memory/rejected-ideas.md`). So the person's merge radius widens near the robot
(`DecodeSettings.near_m`, `near_radius_m`), chosen on val over `NEAR_M` x `NEAR_RADII` with the default winning a tie,
the per-class radius held at 0.5 m and nothing suppressed across classes, so the change is the near merge's alone:

1. JRDB's enclosed stage 2, the one its 77.32% memory reads, and its two fold networks stamped beside it for the retrain;
2. JRDB's circular stage 2, phase 4's, read at stage 2 alone;
3. DROW's adopted stage 2 and its folds, where the near band has no over-report to remove -- the check that it costs
   nothing there.

Each writes test band by band, default against chosen. `queue_near_merge_e2e.py` then reads what val chose.

    python queue_near_merge.py --list
    python queue_near_merge.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path

from queue_combined_drow import COMBINED, FOLDS
from queue_jrdb import BEST
from queue_out_of_fold import FULL
from queue_phase2 import FOLD_RUNS
from queue_phase4 import RESULTS
from queue_position_norm_k5 import VAL_CHOSEN
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

NEAR_M = ("1", "1.5", "2")
NEAR_RADII = ("0.6", "0.8", "1", "1.2")
EDGES = ("1", "1.5", "3", "5", "10")
JRDB_CIRCULAR = CHECKPOINTS / "jrdb_field_k5_enclose_circular_s0" / BEST


def near_sweep(name: str, stage2: Path, dataset: str, *flags: str, stamp: tuple = ()) -> Job:
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,),
               cli=("merge_radius_sweep.py", "--stage2", str(stage2), "--dataset", dataset, *flags, "--radii", "0.5", "--cross", "0",
                    "--near-m", *NEAR_M, "--near-radii", *NEAR_RADII, "--range-edges", *EDGES,
                    *(("--stamp", *map(str, stamp)) if stamp else ()), "--out", str(out)))


JOBS = [
    near_sweep("near_merge_jrdb", FULL, "jrdb", stamp=tuple(run / BEST for run in FOLD_RUNS)),
    near_sweep("near_merge_jrdb_circular", JRDB_CIRCULAR, "jrdb"),
    near_sweep("near_merge_drow", COMBINED / VAL_CHOSEN, "drow", "--frog-mode", "official", stamp=tuple(run / VAL_CHOSEN for run in FOLDS)),
]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
