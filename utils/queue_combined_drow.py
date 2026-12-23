#!/usr/bin/env python3
"""DROW's three stage-2 levers in one stage 2, end to end (decided 2026-11-23), seed 0.

Each lever topped DROW's stage-2 spread alone -- the transplant (+3.43 pp; 73.66% end to end), beam roll (+3.13 pp;
69.94%) and the densified bursts (+3.66 pp; 67.53%) -- and each acts on something different: wall geometry, beam
position, label density. This queue puts them in one stage 2 and reads it two ways:

- **under the featureless out-of-fold memory**, the recipe that is every dataset's best whole detector -- two day
  folds of the same combined stage 2 supply its training candidates, and the full combined stage 2 runs at test;
- **under the in-fold memory**, as the single-lever runs were read, so the combination is compared with the
  transplant's 73.66% on equal terms.

    python queue_combined_drow.py --list
    python queue_combined_drow.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""

from queue_out_of_fold import NO_FEATURES
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import CHECKPOINTS, GATE, SEED, drow_stage2, drow_stage3
from run_queue import main

DENSIFIED = ("--frog-mode", "official-densified")
LEVERS = ("--enclose", "0", "--transplant", "0.5", "--roll-deg", "30", *DENSIFIED)
NAME = "drow_softmax_k5_transplant_roll30_densified"

COMBINED = CHECKPOINTS / f"{NAME}_s{SEED}"
FOLDS = [CHECKPOINTS / f"{NAME}_day{k}_s{SEED}" for k in range(2)]
STAGE2 = [drow_stage2(NAME, *LEVERS),
          *(drow_stage2(f"{NAME}_day{k}", *LEVERS, "--fold", str(k), "--folds", "2", "--fold-by", "day") for k in range(2))]
AVERAGES = [val_chosen(run, "--dataset", "drow", *DENSIFIED, needs=(run.name,)) for run in (COMBINED, *FOLDS)]

OUT_OF_FOLD = f"{NAME}_day_oof_nofeat_stage3_s{SEED}"
IN_FOLD = f"{NAME}_stage3_s{SEED}"
STAGE3 = [drow_stage3(OUT_OF_FOLD, COMBINED / VAL_CHOSEN, "--fold-stage2", *(str(run / VAL_CHOSEN) for run in FOLDS), *NO_FEATURES,
                      *DENSIFIED, needs=tuple(f"{run.name}_val_chosen" for run in (COMBINED, *FOLDS))),
          drow_stage3(IN_FOLD, COMBINED / VAL_CHOSEN, *DENSIFIED, needs=(f"{COMBINED.name}_val_chosen",))]

JOBS = [*STAGE2, *AVERAGES, *STAGE3]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
