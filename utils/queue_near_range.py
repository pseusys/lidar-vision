#!/usr/bin/env python3
"""The near range, diagnosed on every dataset and then given its first fixes, one seed (owner, 2026-11-27).

On JRDB TAKHeLiPeD trails the cutout by 4.8 pp under 1.5 m and leads by 6.3 pp beyond. Two of stage 2's ten input channels
are sized in degrees, and the range-minus-median one reads about 0 on a near person's own beams; DROW holds half its
people under 2 m. In two steps:

1. **Diagnosis**, the checkpoints on file, no training: every dataset's adopted detector scored band by band of range
   (`score --eval-range-edges`), stage 2 alone where an arm below is compared with it, the stored metric-field stage 2s
   beside their controls, and DROW3's cutout retrained on DROW and on JRDB (`cutout_range_split.py`).
2. **Arms**, stage 2 alone, each its control's exact command plus one change: wider median windows (`--extra-median-deg`),
   33 deg as the 2026-10-05 arm had it and a ladder of 33, 66 and 132 deg (owner's choice over a window in metres), on
   DROW and JRDB; near-range oversampling, the data-starvation control, on JRDB, where 2.1% of the training labels are
   under 1.5 m (DROW's are 24%).

    python queue_near_range.py --list
    python queue_near_range.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path
from typing import List

from queue_combined_drow import DENSIFIED, LEVERS, NAME as DROW_NAME
from queue_jrdb import BEST, JRDB
from queue_phase4 import AVERAGED, FROG_STAGE2_DIRS, RESULTS, SIXTH_SENSE_CIRCLE, WRAPPED, frog_stage3_name, jrdb as jrdb_jobs, memory_of
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import drow_stage2
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, REPO, Job, main

EDGES = ("--eval-range-edges", "1", "1.5", "3", "5", "10")
DROW = ("--dataset", "drow", *DENSIFIED)
WIDE = {"median33": ("--extra-median-deg", "33"), "median33_66_132": ("--extra-median-deg", "33", "66", "132")}
NEAR = ("--near-oversample", "4", "--near-m", "1.5")


def score(name: str, flags: tuple, stage2: Path, memory: Path = None, stride: int = 1, needs: tuple = ()) -> Job:
    """`name`'s detector scored band by band on every `stride`-th annotated test frame."""
    out = RESULTS / f"near_range_{name}.json"
    return Job(name=f"near_range_{name}", outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), *(("--memory", str(memory)) if memory else ()),
                    "--test-strides", str(stride), *EDGES, "--out", str(out)))


def cutout(dataset: str, weights: Path, *flags: str) -> Job:
    out = RESULTS / f"near_range_cutout_{dataset}.json"
    return Job(name=f"near_range_cutout_{dataset}", outputs=(out,),
               cli=("cutout_range_split.py", "--cutout", str(weights), "--dataset", dataset, *flags, "--edges", *EDGES[1:],
                    "--out", str(out)))


# ---- 1. diagnosis
DROW_FULL = CHECKPOINTS / f"{DROW_NAME}_s0"
JRDB_CONTROL = jrdb_jobs(0)[0][0]               # the circular stage 2, phase 4's JRDB seed 0
DIAGNOSIS = [
    score("frog_whole", (), CHECKPOINTS / FROG_STAGE2_DIRS[0] / AVERAGED, memory_of(frog_stage3_name(0)), stride=5),
    score("drow_whole", DROW, DROW_FULL / VAL_CHOSEN, memory_of("drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_stage3_s0")),
    score("jrdb_whole", JRDB, CHECKPOINTS / "jrdb_field_k5_enclose_s0" / BEST, memory_of("jrdb_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0")),
    score("sixth_sense_whole", SIXTH_SENSE_CIRCLE, CHECKPOINTS / "sixth_sense_field_k5_enclose_s0" / WRAPPED,
          memory_of("sixth_sense_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0")),
    score("drow_stage2", DROW, DROW_FULL / VAL_CHOSEN),
    score("jrdb_circular_stage2", JRDB, CHECKPOINTS / JRDB_CONTROL.name / BEST),
    score("drow_metric_1m_stage2", DROW, CHECKPOINTS / "drow_softmax_k5_enclose_metric_1m_s0" / BEST),
    score("drow_enclose_stage2", DROW, CHECKPOINTS / "drow_softmax_k5_enclose_s0" / BEST),
    score("jrdb_metric_1m_stage2", JRDB, CHECKPOINTS / "jrdb_field_k5_enclose_metric_1m_s0" / BEST),
    score("jrdb_enclose_stage2", JRDB, CHECKPOINTS / "jrdb_field_k5_enclose_s0" / BEST),
    cutout("drow", REPO / "checkpoints_drow" / "drow_t1_drspaam_recipe.pth"),
    cutout("jrdb", REPO / "checkpoints_jrdb" / "drow_t1_drspaam_jrdb.pth"),
]


# ---- 2. arms: each its control's command with one change, then read by band
def jrdb_arm(arm: str, flags: tuple) -> Job:
    out = CHECKPOINTS / f"{JRDB_CONTROL.name[:-len('_s0')]}_{arm}_s0"
    cli = list(JRDB_CONTROL.cli)
    cli[cli.index("--out-dir") + 1] = str(out)
    return Job(name=out.name, outputs=(out / "step2_results.json",), cli=(*cli, *flags))


def arms() -> List[Job]:
    jobs: List[Job] = []
    for arm, flags in WIDE.items():
        run = drow_stage2(f"{DROW_NAME}_{arm}", *LEVERS, *flags)
        chosen = val_chosen(CHECKPOINTS / run.name, *DROW, needs=(run.name,))
        jobs += [run, chosen, score(f"drow_{arm}_stage2", DROW, CHECKPOINTS / run.name / VAL_CHOSEN, needs=(chosen.name,))]
    for arm, flags in (*WIDE.items(), ("near4", NEAR)):
        run = jrdb_arm(arm, flags)
        jobs += [run, score(f"jrdb_{arm}_stage2", JRDB, CHECKPOINTS / run.name / BEST, needs=(run.name,))]
    return jobs


ARMS = arms()
JOBS = [*DIAGNOSIS, *ARMS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
