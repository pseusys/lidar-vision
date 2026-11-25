#!/usr/bin/env python3
"""The pre-phase-3 queue's follow-ups (owner's 2026-11-19 mandate), one seed each, after `queue_pre_phase3.py`.

- **JRDB's in-fold memory with features, held to 45 epochs.** The adopted in-fold stage 3 stopped on its epoch-1
  weights (a pass-through), so whether JRDB needs out-of-fold candidates at all was never measured; this is the
  control against the out-of-fold featureless memory's 77.57%.
- **The whole detector on the stage-2 changes that topped their spread**: beam roll on DROW (+3.13 pp) and FROG (past
  its three seeds), and DROW's background transplant (+3.43 pp), each under its dataset's frozen stage 3 recipe, in
  fold as the references were (`drow_softmax_k5_enclose_stage3_s0` 65.76%, `a71_freeze_s0` 86.11%).

    python queue_followups.py --list
    python queue_followups.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""

from queue_freeze import ADOPTED, AVERAGED
from queue_out_of_fold import FULL, jrdb_stage3
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import CHECKPOINTS, GATE, LONG, SEED, drow_stage3
from run_queue import Job, OLD_STAGE3_DEFAULTS, main

JRDB_LONG = [jrdb_stage3(f"jrdb_field_k5_enclose_long_stage3_s{SEED}", FULL, *LONG)]

DROW_RUNS = ("drow_softmax_k5_enclose_roll30", "drow_softmax_k5_transplant")
DROW_AVERAGES = [val_chosen(CHECKPOINTS / f"{run}_s{SEED}", "--dataset", "drow") for run in DROW_RUNS]

FROG_ROLL = CHECKPOINTS / f"frog_soft_label_roll30_s{SEED}"
FROG_STAGE3 = CHECKPOINTS / f"frog_soft_label_roll30_stage3_s{SEED}"
FROG_AVERAGE = Job(name=f"{FROG_ROLL.name}_avg", outputs=(FROG_ROLL / AVERAGED,), cli=("average_checkpoints.py", str(FROG_ROLL)))

DROW_STAGE3 = [drow_stage3(f"{run}_stage3_s{SEED}", CHECKPOINTS / f"{run}_s{SEED}" / VAL_CHOSEN, needs=(f"{run}_s{SEED}_val_chosen",))
               for run in DROW_RUNS]
FROG_JOB = Job(name=FROG_STAGE3.name, outputs=(FROG_STAGE3 / "step3a_results.json",), needs=(FROG_AVERAGE.name,),
               cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, "--stage2", str(FROG_ROLL / AVERAGED), *ADOPTED, "--seed", str(SEED),
                    "--out-dir", str(FROG_STAGE3), "--resume"))

JOBS = [*JRDB_LONG, *DROW_AVERAGES, FROG_AVERAGE, *DROW_STAGE3, FROG_JOB]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
