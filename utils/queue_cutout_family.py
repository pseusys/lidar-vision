#!/usr/bin/env python3
"""Why the cutout family leads on JRDB, read two ways (decided 2026-12-23).

DROW3's JRDB retrain reads 83.29% on JRDB test by its authors' decoder, TAKHeLiPeD 76.03 +- 1.01%. Two readings could
say why, and this queue takes both off the same passes.

**How each family generalises.** Stage 2 read 95.60% on JRDB train against 71.11% on test: the whole scan can learn the
training rooms themselves. The cutout sees about 1.66 m of one scan at a fixed metric width, so it has less of a room to
learn; if its own gap is much smaller, that is why it holds up on test. Each family is read on train and on test through
the decoder its cell is read with: the cutout by its authors' suppression (`cutout_range_split.py --decoder authors`),
TAKHeLiPeD's final seed 0 by `train_takheliped.py score`, stage 2 alone on both splits and the whole detector on test.

**Where on the range each one wins.** The JRDB bands of 2026-11-27 set TAKHeLiPeD against the cutout read through the
old vote grid, which could not see 13.0% of the test's people, so the bands beyond 1.5 m were withdrawn. Every reading
here is also cut by range at the same edges, the cutout by `range_bands` over its authors' detections and TAKHeLiPeD by
`--eval-range-edges`, both at stride 1.

    python queue_cutout_family.py --list
    python queue_cutout_family.py

About two hours after the suite: the cutout runs on the CPU, about 35 minutes on test and 70 on train, and the three
TAKHeLiPeD readings on the GPU in minutes each. No time cap: only the memory and disk guard can stop a job. A relaunch
skips every job whose file exists. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from queue_jrdb_cutout import RESULTS, WEIGHTS
from queue_phase4 import GATE, READ, jrdb_stage3_name, memory_of
from run_queue import Guard, Job, main

GUARD = Guard()
#: The edges `cutout_range_split.py` cuts at by default, which hold every band the 2026-11-27 split quoted.
EDGES = ("1", "1.5", "3", "5", "10")
NAME, STAGE2, FLAGS = next(entry for entry in READ if entry[0] == jrdb_stage3_name(0))


def cutout(split: str) -> Job:
    out = RESULTS / f"families_jrdb_cutout_{split}.json"
    return Job(name=f"cutout_{split}", outputs=(out,),
               cli=("cutout_range_split.py", "--cutout", str(WEIGHTS), "--dataset", "jrdb", "--split", split,
                    "--decoder", "authors", "--edges", *EDGES, "--out", str(out)))


def takheliped(split: str, whole: bool) -> Job:
    what = "whole" if whole else "stage2"
    out = RESULTS / f"families_jrdb_{what}_{split}.json"
    memory = ("--memory", str(memory_of(NAME))) if whole else ()
    return Job(name=f"{what}_{split}", outputs=(out,),
               cli=("train_takheliped.py", "score", *FLAGS, "--stage2", str(STAGE2), *memory, "--split", split,
                    "--test-strides", "1", "--eval-range-edges", *EDGES, "--out", str(out)))


#: The GPU's three first, minutes each, then the cutout's test pass, which checks the 83.29% reproduces, then its train.
JOBS = [takheliped("test", whole=True), takheliped("test", whole=False), takheliped("train", whole=False),
        cutout("test"), cutout("train")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
