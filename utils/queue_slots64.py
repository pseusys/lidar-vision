#!/usr/bin/env python3
"""FROG's and JRDB's best memories at 64 slots (the slot-capacity reading's follow-up), one seed each.

DROW's memory loses no accuracy at K = 64 and its memory phase runs 29% cheaper on the CPU (4.23 against 5.94 ms);
FROG frames hold about 3 people and JRDB's about 7.5 against DROW's 0.8, so these two decide whether 64 slots can
be the default. Each job is the dataset's best run -- the featureless out-of-fold memory -- with `--slots 64` added.

    python queue_slots64.py --list
    python queue_slots64.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""

from queue_pre_phase3 import CHECKPOINTS, FROG_OOF, GATE, JRDB_OOF
from run_queue import Job, main

SLOTS = ("--slots", "64")


def at_64_slots(job: Job, name: str) -> Job:
    """`job`'s command with `--slots 64` appended and its output moved to `name`'s own directory."""
    out = CHECKPOINTS / name
    cli = list(job.cli)
    cli[cli.index("--out-dir") + 1] = str(out)
    return Job(name=name, outputs=(out / "step3a_results.json",), cli=(*cli, *SLOTS))


JRDB = at_64_slots(JRDB_OOF[0], "jrdb_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0")
FROG = at_64_slots(FROG_OOF[0], "frog_freeze_rec_oof_nofeat_slots64_stage3_s0")
JOBS = [JRDB, FROG]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
