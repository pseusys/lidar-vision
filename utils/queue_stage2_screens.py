#!/usr/bin/env python3
"""Stage-2 plug-ins screened before phase 4 (owner, 2026-11-26), one seed each, at stage 2 alone.

- **batch-wise attention** (`--batch-attention`), BatchFormer's training-only stream, on DROW's and JRDB's adopted
  stage 2, against 60.64% and 71.11%;
- **circular padding** (`--circular`) on JRDB's, against 71.11%: JRDB's is the one full-circle scan;
- **Li2Former's adaptive focusing** (`--afm`), the paper's adaptive version (owner's choice), on DROW's and JRDB's.

Each arm is its dataset's adopted stage-2 command with one flag added, so the difference it measures is that flag's.
An arm that clears its dataset's stage-2 spread (DROW 2.2-3.5 pp, JRDB 3.0 pp) goes end to end before phase 4.

    python queue_stage2_screens.py --list
    python queue_stage2_screens.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_combined_drow import LEVERS, NAME as DROW_NAME
from queue_out_of_fold import jrdb_stage2
from queue_phase2 import ENCLOSED
from queue_pre_phase3 import GATE, drow_stage2
from run_queue import Job, main

JRDB_NAME = "jrdb_field_k5_enclose"

#: The whole suite, less the one ROCm test that segfaults at random (`memory/gotchas.md`): the gate has one attempt
#: and blocks every job behind it, so an environment fault must not stop the chain. That test is run on its own.
FLAKY_GPU_TEST = ("tests/test_jrdb_cutout_training.py::TestTheRecipeTrains::"
                  "test_two_epochs_of_dr_spaams_jrdb_recipe_run_and_keep_the_last_weights")
SCREENS_GATE = Job(name=GATE.name, cli=(*GATE.cli, "--deselect", FLAKY_GPU_TEST), cwd=GATE.cwd)

JOBS = [drow_stage2(f"{DROW_NAME}_batch_attention", *LEVERS, "--batch-attention"),
        jrdb_stage2(f"{JRDB_NAME}_batch_attention", *ENCLOSED, "--batch-attention"),
        jrdb_stage2(f"{JRDB_NAME}_circular", *ENCLOSED, "--circular"),
        drow_stage2(f"{DROW_NAME}_afm", *LEVERS, "--afm"),
        jrdb_stage2(f"{JRDB_NAME}_afm", *ENCLOSED, "--afm")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
