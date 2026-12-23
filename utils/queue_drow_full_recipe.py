#!/usr/bin/env python3
"""DROW's whole proposed configuration, once, before phase 3 (decided 2026-11-25), seed 0.

The combined stage 2 (the transplant, beam roll and the densified bursts) under the featureless out-of-fold memory read
75.09%; since then 64 slots were found to cost no accuracy on any dataset, and DROW's stage 3s were seen stopping on
their one-recording val at epochs 8-9, the failure that understated JRDB until it got a training floor. This is that arm
with `--slots 64` and `--min-epochs 45`, on the stage 2s and candidate caches already on disk. If it holds, it is phase
4's DROW seed 0.

    python queue_drow_full_recipe.py --list
    python queue_drow_full_recipe.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""

from queue_combined_drow import COMBINED, DENSIFIED, FOLDS, NAME
from queue_out_of_fold import NO_FEATURES
from queue_position_norm_k5 import VAL_CHOSEN
from queue_pre_phase3 import GATE, LONG, SEED, drow_stage3
from run_queue import main

JOBS = [drow_stage3(f"{NAME}_day_oof_nofeat_slots64_long_stage3_s{SEED}", COMBINED / VAL_CHOSEN,
                    "--fold-stage2", *(str(run / VAL_CHOSEN) for run in FOLDS), *NO_FEATURES, *DENSIFIED, "--slots", "64", *LONG)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
