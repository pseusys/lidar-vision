#!/usr/bin/env python3
"""Stage 2's coarse temporal convolution on DROW's combined recipe, end to end (decided 2026-11-24), seed 0.

The convolution restored from e76aa94 reads the bottleneck of four past frames spread over 2.5 s -- eight DROW frames
apart, the spacing that spanned 0.8 s on FROG -- each turned onto the current sectors by odometry. It is screened on the
stage 2 phase 3 would adopt for DROW (the transplant, beam roll and the densified bursts) and read end to end with the
in-fold memory, against that recipe's own in-fold 75.06%; the CPU cost is measured afterwards by the matched sweep.

    python queue_temporal_drow.py --list
    python queue_temporal_drow.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""

from queue_combined_drow import DENSIFIED, LEVERS, NAME
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import CHECKPOINTS, GATE, SEED, drow_stage2, drow_stage3
from run_queue import main

TEMPORAL = ("--temporal-span-s", "2.5")
TEMPORAL_NAME = f"{NAME}_temporal2p5"

STAGE2 = CHECKPOINTS / f"{TEMPORAL_NAME}_s{SEED}"
JOBS = [drow_stage2(TEMPORAL_NAME, *LEVERS, *TEMPORAL),
        val_chosen(STAGE2, "--dataset", "drow", *DENSIFIED, needs=(STAGE2.name,)),
        drow_stage3(f"{TEMPORAL_NAME}_stage3_s{SEED}", STAGE2 / VAL_CHOSEN, *DENSIFIED, needs=(f"{STAGE2.name}_val_chosen",))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
