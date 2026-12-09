#!/usr/bin/env python3
"""The range paste, screened at one seed on DROW's stage 2 (owner, 2026-12-09).

DROW's walker past 2 m is fit in training and lost held out, and every class's train-to-test gap widens with range,
the walker's earliest: it has 7-9 times fewer training labels there than the other classes (`CHANGELOG.md`,
2026-12-07). `step2 --paste` lends a training scan objects from within 2 m, pushed out to 2-7 m and resampled onto the
beam grid there. Here phase 4's seed-0 stage 2 on `official` and on `balanced` is trained again with `--paste 0.5` and
nothing else changed, val chooses its checkpoint, and `class_confusion.py --train` reads it exactly as it read the
seed-0 stage 2 it is compared with (`queue_drow_walkers.py`): the walker's recall at 2-4 m on test against 36% / 17%,
and person AP against 60.64 / 60.27%.

    python queue_drow_paste.py --list
    python queue_drow_paste.py

About an hour a stage 2, minutes a reading. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace

from queue_combined_drow import DENSIFIED, LEVERS as OFFICIAL_LEVERS, NAME
from queue_drow_balanced import BAL, LEVERS as BALANCED_LEVERS
from queue_drow_walkers import reading
from queue_phase4 import CHECKPOINTS, GATE, drow_stage2, val_chosen
from run_queue import main

PASTE = ("--paste", "0.5")
#: Each partition's stage-2 name, its levers and the partition flag val chooses on, as phase 4 trained it.
PARTITIONS = {"official": (NAME, OFFICIAL_LEVERS, DENSIFIED), "balanced": (f"{NAME}_bal", BALANCED_LEVERS, BAL)}


def screened(partition: str) -> list:
    """One partition's stage 2 with the paste, val's checkpoint choice, and its reading."""
    name, levers, flags = PARTITIONS[partition]
    train = drow_stage2(f"{name}_paste", *levers, *PASTE, seed=0)
    run = CHECKPOINTS / f"{name}_paste_s0"
    chosen = val_chosen(run, "--dataset", "drow", *flags, needs=(train.name,))
    return [train, chosen, replace(reading(run.name, partition), needs=(chosen.name,))]


JOBS = [job for partition in PARTITIONS for job in screened(partition)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
