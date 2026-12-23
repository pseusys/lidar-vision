#!/usr/bin/env python3
"""DROW's walker per range band, on every stage 2 phase 4 trained (decided 2026-12-07).

Stage 2 finds DROW's walkers within 2 m on every split and loses them past it, so a split's walker AP measures how near
its walkers are. Here every DROW stage 2 of phase 4 -- the five `official` seeds and the two repartitions' seed 0 -- is
read by `class_confusion.py` on its own annotated partition, with the per-class AP's decode (0.5 / 1.0 / 1.2 m) and its
AP within 2, 4 and 7 m, and its **training** split read too: where training walkers go by range, how many beams each
class's label radius takes in, and what the softmax puts on them. A walker fit in training past 2 m and lost on test
is a class that does not carry; one missed in training too, or short of beams, is one stage 2 cannot read there.

    python queue_drow_walkers.py --list
    python queue_drow_walkers.py

Minutes a job, no training. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from queue_phase4 import CHECKPOINTS, GATE, RESULTS
from run_queue import Job, main

NAME = "drow_softmax_k5_transplant_roll30_densified"
#: Each stage 2 and the annotated partition it is read on -- never the densified one it trained on.
RUNS = (*((f"{NAME}_s{k}", "official") for k in range(5)), (f"{NAME}_bal_s0", "balanced"), (f"{NAME}_gb_s0", "geometry-balanced"))


def reading(run: str, partition: str) -> Job:
    out = RESULTS / f"walker_range_{run}.json"
    return Job(name=out.stem, outputs=(out,),
               cli=("class_confusion.py", "--stage2", str(CHECKPOINTS / run / "step2_calibration.val_chosen.pth"), "--dataset", "drow",
                    "--frog-mode", partition, "--decode", "0.5", "1.0", "1.2", "--within-m", "2", "4", "7", "--train", "--out", str(out)))


JOBS = [reading(run, partition) for run, partition in RUNS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
