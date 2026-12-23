#!/usr/bin/env python3
"""The range paste carried past DROW's stage 2 (decided 2026-12-09): DROW's whole detector, and JRDB's stage 2.

One seed of DROW stage 2 with `--paste 0.5` found held-out walkers at 2-4 m 53.3% / 40.9% against 35.0% / 17.0% on
`official` / `balanced`, with person AP 64.47% / 59.95% against 60.64% / 60.27% (`queue_drow_paste.py`). Two questions
come before seeds:

- **Does it survive the memory?** DROW's seed-0 whole detector (`queue_drow_full_recipe.py`: the featureless
  out-of-fold memory at 64 slots with the 45-epoch floor) trained again on the pasted stage 2. Its two day folds are
  trained with the paste as well, since the memory learns from their candidates. It is then calibrated and scored as
  phase 4 read seed 0 (`queue_phase4.py`).
- **Does it carry to another dataset?** JRDB's seed-0 stage 2 (`queue_phase4.jrdb`: the synthetic room, circular
  padding) with the paste, read on persons, JRDB's one class, against 71.81%.

The pasted stage 2 and val's choice of its weights are the screen's own jobs, on file, and are skipped as done.

    python queue_paste_drow_jrdb.py --list
    python queue_paste_drow_jrdb.py

About 25 min a DROW day fold, 25 min JRDB's stage 2, six hours DROW's memory, half an hour its readings. Launch
detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_combined_drow import DENSIFIED, LEVERS, NAME
from queue_drow_paste import PASTE, screened
from queue_jrdb import JRDB, LIMIT, RECIPE as JRDB_RECIPE
from queue_out_of_fold import NO_FEATURES
from queue_phase2 import ENCLOSED
from queue_phase4 import CHECKPOINTS, GATE, JRDB_CIRCULAR, JRDB_NAME, RESULTS, memory_of
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import LONG, drow_stage2, drow_stage3
from run_queue import Job, main

# ---- DROW: the screened stage 2, its two day folds with the paste, and seed 0's memory on them
SCREENED = screened("official")[:2]
FULL = CHECKPOINTS / f"{NAME}_paste_s0"
FOLDS = [CHECKPOINTS / f"{NAME}_paste_day{k}_s0" for k in range(2)]
FOLD_STAGE2 = [drow_stage2(f"{NAME}_paste_day{k}", *LEVERS, *PASTE, "--fold", str(k), "--folds", "2", "--fold-by", "day")
               for k in range(2)]
FOLD_CHOSEN = [val_chosen(run, "--dataset", "drow", *DENSIFIED, needs=(run.name,)) for run in FOLDS]
MEMORY = drow_stage3(f"{NAME}_paste_day_oof_nofeat_slots64_long_stage3_s0", FULL / VAL_CHOSEN,
                     "--fold-stage2", *(str(run / VAL_CHOSEN) for run in FOLDS), *NO_FEATURES, *DENSIFIED, "--slots", "64", *LONG,
                     needs=tuple(f"{run.name}_val_chosen" for run in (FULL, *FOLDS)))
CALIBRATED = Job(name=f"{MEMORY.name}_calibrated", outputs=(RESULTS / f"paste_calibration_{MEMORY.name}.json",), needs=(MEMORY.name,),
                 cli=("calibrate_rescore.py", "--memory", str(memory_of(MEMORY.name)), "--stage2", str(FULL / VAL_CHOSEN),
                      "--out", str(RESULTS / f"paste_calibration_{MEMORY.name}.json"), "--write"))
SCORED = Job(name=f"{MEMORY.name}_scored", outputs=(RESULTS / f"paste_score_{MEMORY.name}.json",), needs=(CALIBRATED.name,),
             cli=("train_takheliped.py", "score", "--dataset", "drow", *DENSIFIED, "--stage2", str(FULL / VAL_CHOSEN),
                  "--memory", str(memory_of(MEMORY.name)), "--test-strides", "1", "5",
                  "--out", str(RESULTS / f"paste_score_{MEMORY.name}.json")))

# ---- JRDB: phase 4's seed-0 stage 2 with the paste
JRDB_RUN = CHECKPOINTS / f"{JRDB_NAME}_paste_s0"
JRDB_STAGE2 = Job(name=JRDB_RUN.name, outputs=(JRDB_RUN / "step2_results.json",),
                  cli=("train_takheliped.py", "step2", *JRDB, *LIMIT, *JRDB_RECIPE, *ENCLOSED, *JRDB_CIRCULAR, *PASTE,
                       "--seed", "0", "--out-dir", str(JRDB_RUN), "--resume"))

JOBS = [*SCREENED, *FOLD_STAGE2, JRDB_STAGE2, *FOLD_CHOSEN, MEMORY, CALIBRATED, SCORED]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
