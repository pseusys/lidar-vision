#!/usr/bin/env python3
"""DROW's whole detector with the range paste over seeds 1-4 (decided 2026-12-10): the DROW drop-in's seed spread.

The paste is a DROW drop-in: it gains where a class has few training labels at 2-7 m, and DROW's are 1.3-12.7k. Five
seeds of stage 2 found it (`queue_drow_paste.py`). Seed 0's whole detector kept about half of that gain, 77.25%
against 75.48%, inside the +-2.61 seed spread (`queue_paste_drow_jrdb.py`). Here each of phase 4's DROW seeds 1-4
(`queue_phase4.drow`) is trained again with `--paste 0.5` on its three stage 2s and nothing else changed. The pasted
full stage 2 and val's choice of its weights are the screen's own jobs, already on file, and are skipped as done. Each
seed trains its two day folds with the paste, since the memory learns from their candidates, then the featureless
out-of-fold memory. It is calibrated and scored as phase 4 read that seed, so the five pasted seeds sit beside phase
4's five.

    python queue_drow_paste_whole.py --list
    python queue_drow_paste_whole.py

About 7.5 hours a seed: an hour for the day folds, six for the memory, half an hour for its readings. About 30 hours in
all, and about 16 GB of caches. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from queue_combined_drow import DENSIFIED, LEVERS, NAME
from queue_drow_paste import PASTE, SEEDS, screened
from queue_phase4 import CHECKPOINTS, DROW_FROZEN, GATE, RESULTS, memory_of, stage3
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from queue_pre_phase3 import drow_stage2
from run_queue import Job, main


def seed_jobs(seed: int) -> list:
    """One seed's pasted day folds, val's choices, memory, calibration and score; the full stage 2 is the screen's."""
    full, folds = CHECKPOINTS / f"{NAME}_paste_s{seed}", [CHECKPOINTS / f"{NAME}_paste_day{k}_s{seed}" for k in range(2)]
    jobs = [*screened("official", seed)[:2],
            *(drow_stage2(f"{NAME}_paste_day{k}", *LEVERS, *PASTE, "--fold", str(k), "--folds", "2", "--fold-by", "day", seed=seed)
              for k in range(2)),
            *(val_chosen(run, "--dataset", "drow", *DENSIFIED, needs=(run.name,)) for run in folds)]
    memory = stage3(f"{NAME}_paste_day_oof_nofeat_slots64_stage3_s{seed}", full / VAL_CHOSEN, [run / VAL_CHOSEN for run in folds],
                    "--dataset", "drow", *DROW_FROZEN, *DENSIFIED, seed=seed,
                    needs=tuple(f"{run.name}_val_chosen" for run in (full, *folds)))
    calibration, score = RESULTS / f"paste_calibration_{memory.name}.json", RESULTS / f"paste_score_{memory.name}.json"
    calibrated = Job(name=f"{memory.name}_calibrated", outputs=(calibration,), needs=(memory.name,),
                     cli=("calibrate_rescore.py", "--memory", str(memory_of(memory.name)), "--stage2", str(full / VAL_CHOSEN),
                          "--out", str(calibration), "--write"))
    scored = Job(name=f"{memory.name}_scored", outputs=(score,), needs=(calibrated.name,),
                 cli=("train_takheliped.py", "score", "--dataset", "drow", *DENSIFIED, "--stage2", str(full / VAL_CHOSEN),
                      "--memory", str(memory_of(memory.name)), "--test-strides", "1", "5", "--out", str(score)))
    return [*jobs, memory, calibrated, scored]


JOBS = [job for seed in SEEDS for job in seed_jobs(seed)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
