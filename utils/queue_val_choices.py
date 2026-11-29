#!/usr/bin/env python3
"""Two choices read on val, no training (owner, 2026-11-29: "go ahead and run them").

1. **Stage 2's decoder, `nms-mean` against DROW's vote grid, on every dataset's val** (`stage2_probe.py --split val`): on
   Sixth-Sense's full circle the vote grid read 66.82% at stage 2 against 60.91% on test, and `nms-mean` was chosen on
   FROG's alone. All four datasets are read, FROG included, so that the choice can be made by a circumstance the four
   points reveal -- beam spacing, returns per person -- rather than per dataset (the owner's rule: "in these
   circumstances use that").
2. **Sixth-Sense's one-sided scan on its val** (the camera's crop): its adopted detector on the crop's own scan and
   through the one-sided rule, stage 2 alone and whole.

`queue_val_choices_e2e.py` reads these at launch and runs the end-to-end half where val moved.

    python queue_val_choices.py --list
    python queue_val_choices.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_combined_drow import COMBINED
from queue_jrdb import BEST
from queue_out_of_fold import FULL as JRDB_FULL
from queue_phase4 import AVERAGED, FROG_STAGE2_DIRS, RESULTS, memory_of, sixth_sense_stage3_name
from queue_position_norm_k5 import VAL_CHOSEN
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

SIXTH_FULL = CHECKPOINTS / "sixth_sense_field_k5_enclose_s0"
STAGE2 = {"frog": (CHECKPOINTS / FROG_STAGE2_DIRS[0] / AVERAGED, ("--dataset", "frog"), "25"),
          "drow": (COMBINED / VAL_CHOSEN, ("--dataset", "drow", "--frog-mode", "official"), "1"),
          "jrdb": (JRDB_FULL, ("--dataset", "jrdb"), "1"),
          "sixth_sense": (SIXTH_FULL / BEST, ("--dataset", "sixth-sense"), "1")}


def probe(name: str) -> Job:
    stage2, flags, stride = STAGE2[name]
    out = RESULTS / f"decoder_val_{name}.json"
    return Job(name=f"decoder_val_{name}", outputs=(out,),
               cli=("stage2_probe.py", "--stage2", str(stage2), *flags, "--split", "val", "--stride", stride,
                    "--decoders", "vote-grid", "nms-mean", "--out", str(out)))


def sixth_sense_val(side: str, memory: bool) -> Job:
    name = f"sixth_sense_val_{side}_{'whole' if memory else 'stage2'}"
    out = RESULTS / f"{name}.json"
    dataset = "sixth-sense" if side == "raw" else "sixth-sense-one-sided"
    return Job(name=name, outputs=(out,),
               cli=("train_takheliped.py", "score", "--dataset", dataset, "--split", "val", "--stage2", str(SIXTH_FULL / BEST),
                    *(("--memory", str(memory_of(sixth_sense_stage3_name(0)))) if memory else ()), "--test-strides", "1", "--out", str(out)))


JOBS = [*(probe(name) for name in STAGE2), *(sixth_sense_val(side, memory) for side in ("raw", "one_sided") for memory in (False, True))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
