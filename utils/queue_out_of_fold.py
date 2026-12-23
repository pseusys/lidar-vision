#!/usr/bin/env python3
"""Out-of-fold candidates for stage 3: the follow-ups approved on 2026-11-18, one seed each.

On JRDB, stage 3 trained on each training recording's candidates from a stage 2 that never saw it gains +7.95 / +7.75
pp over its candidates, where trained in-fold it lost 0.35 (`CHANGELOG.md`). Its fold networks see half the
recordings, though, and the memory reads their decoder features, so it is tested on them (62-65% at stage 2) rather
than on the full stage 2 (71.11%). In the agreed order:

- **without the features** (`--no-candidate-features`): the out-of-fold memory reading each candidate's score and
  place alone, tested on the full stage 2 -- and the same featureless memory on in-fold candidates as its control;
- **four folds, each held out** (`--hold-out`): every stage 2 on three quarters of the recordings, so the candidates
  are nearly full quality and still out-of-fold; tested on fold 0's network and again on the other three;
- **DROW**, folds **by day**: 2015-11-25 against 11-24 and 11-26 together, whole days balanced by annotated
  frames (8,962 against 8,703; in date order the short staged day would have been a fold of 11% of the people), on
  the per-beam softmax half-enclosed stage 2 (`drow_softmax_k5_enclose_s0`, 65.76% end to end), averaged by val's choice;
- **FROG**, folds **by physical recording**: its two training recordings, on the frozen recipe (`a71_freeze_s0`,
  86.11% end to end), the recipe average, and the adopted stage 3;
- **the hold-out stage 3 again, held to 45 epochs** (decided 2026-11-19): the first stopped at its first epoch on JRDB's
  three-recording val and passed its candidates through, so it measured the stopping rule, not the folds.

    python queue_out_of_fold.py --list
    python queue_out_of_fold.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from queue_freeze import ADOPTED, STAGE2_DIRS
from queue_jrdb import BEST, FROZEN, JRDB, LIMIT, RECIPE
from queue_phase1 import ARMS, STAGE2
from queue_phase2 import ENCLOSED, FOLD_RUNS
from queue_position_norm_k5 import FROZEN as DROW_FROZEN
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from run_queue import CHECKPOINTS, Job, REPO, OLD_STAGE3_DEFAULTS, main

SEED = 0
RESULTS = REPO / "results"
AVERAGED = "step2_calibration.averaged.pth"
FULL = CHECKPOINTS / f"jrdb_field_k5_enclose_s{SEED}" / BEST
NO_FEATURES = ("--no-candidate-features",)

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def jrdb_stage3(name: str, stage2, *flags: str, needs: tuple = ()) -> Job:
    """Stage 3 at JRDB's baseline recipe, as `jrdb_stage3_s0` was."""
    out = CHECKPOINTS / name
    return Job(name=name, outputs=(out / "step3a_results.json",), needs=needs,
               cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, *JRDB, "--stage2", str(stage2), *flags, *FROZEN,
                    "--chunk-s", "10", "--seed", str(SEED), "--out-dir", str(out), "--resume"))


def score(name: str, stage2, memory_run: str, *flags: str, strides=("1",)) -> Job:
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,), needs=(memory_run,),
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), "--memory",
                    str(CHECKPOINTS / memory_run / "step3a_object_memory.best.pth"), "--test-strides", *strides, "--out", str(out)))


def jrdb_stage2(name: str, *flags: str) -> Job:
    out = CHECKPOINTS / f"{name}_s{SEED}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *JRDB, *LIMIT, *RECIPE, *flags, "--seed", str(SEED), "--out-dir", str(out), "--resume"))


# ---- without the features: the full stage 2 at test
FEATURELESS = [
    jrdb_stage3(f"jrdb_field_k5_enclose_oof_nofeat_stage3_s{SEED}", FULL, "--fold-stage2", *(str(run / BEST) for run in FOLD_RUNS),
                *NO_FEATURES),
    jrdb_stage3(f"jrdb_field_k5_enclose_nofeat_stage3_s{SEED}", FULL, *NO_FEATURES),
]

# ---- four folds, each held out
HOLD_OUT = [CHECKPOINTS / f"jrdb_field_k5_enclose_holdout{k}of4_s{SEED}" for k in range(4)]
HOLD_OUT_STAGE3 = f"jrdb_field_k5_enclose_holdout_stage3_s{SEED}"
HOLD_OUT_JOBS = [
    *(jrdb_stage2(run.name[:-len(f"_s{SEED}")], *ENCLOSED, "--fold", str(k), "--folds", "4", "--hold-out") for k, run in enumerate(HOLD_OUT)),
    jrdb_stage3(HOLD_OUT_STAGE3, HOLD_OUT[0] / BEST, "--fold-stage2", *(str(run / BEST) for run in HOLD_OUT),
                needs=tuple(run.name for run in HOLD_OUT)),
    *(score(f"oof_jrdb_holdout{k}_test_s{SEED}", HOLD_OUT[k] / BEST, HOLD_OUT_STAGE3, *JRDB) for k in range(1, 4)),
]

# ---- DROW, folds by day
DROW_FOLDS = [CHECKPOINTS / f"drow_softmax_k5_enclose_day{k}_s{SEED}" for k in range(2)]
DROW_STAGE3 = f"drow_softmax_k5_enclose_day_oof_stage3_s{SEED}"
DROW_JOBS = [
    *(Job(name=run.name, outputs=(run / "step2_results.json",),
          cli=("train_takheliped.py", "step2", *STAGE2, *ARMS["drow_softmax_k5_enclose"], "--fold", str(k), "--folds", "2",
               "--fold-by", "day", "--seed", str(SEED), "--out-dir", str(run), "--resume")) for k, run in enumerate(DROW_FOLDS)),
    *(val_chosen(run, "--dataset", "drow", needs=(run.name,)) for run in DROW_FOLDS),
    Job(name=DROW_STAGE3, outputs=(CHECKPOINTS / DROW_STAGE3 / "step3a_results.json",),
        needs=tuple(f"{run.name}_val_chosen" for run in DROW_FOLDS),
        cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, "--dataset", "drow", "--stage2", str(DROW_FOLDS[0] / VAL_CHOSEN),
             "--fold-stage2", *(str(run / VAL_CHOSEN) for run in DROW_FOLDS), *DROW_FROZEN, "--seed", str(SEED),
             "--out-dir", str(CHECKPOINTS / DROW_STAGE3), "--resume")),
    score(f"oof_drow_day1_test_s{SEED}", DROW_FOLDS[1] / VAL_CHOSEN, DROW_STAGE3, "--dataset", "drow"),
]

# ---- FROG, folds by physical recording
FROG_FOLDS = [CHECKPOINTS / f"frog_freeze_rec{k}_s{SEED}" for k in range(2)]
FROG_STAGE3 = f"frog_freeze_rec_oof_stage3_s{SEED}"
FROG_JOBS = [
    *(Job(name=run.name, outputs=(run / "step2_results.json",),
          cli=("train_takheliped.py", "step2", "--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3",
               "--fold", str(k), "--folds", "2", "--fold-by", "recording", "--seed", str(SEED), "--out-dir", str(run), "--resume"))
      for k, run in enumerate(FROG_FOLDS)),
    *(Job(name=f"{run.name}_avg", outputs=(run / AVERAGED,), needs=(run.name,), cli=("average_checkpoints.py", str(run)))
      for run in FROG_FOLDS),
    Job(name=FROG_STAGE3, outputs=(CHECKPOINTS / FROG_STAGE3 / "step3a_results.json",), needs=tuple(f"{run.name}_avg" for run in FROG_FOLDS),
        cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, "--stage2", str(FROG_FOLDS[0] / AVERAGED), "--fold-stage2",
             *(str(run / AVERAGED) for run in FROG_FOLDS), *ADOPTED, "--seed", str(SEED), "--out-dir", str(CHECKPOINTS / FROG_STAGE3), "--resume")),
    score(f"oof_frog_rec1_test_s{SEED}", FROG_FOLDS[1] / AVERAGED, FROG_STAGE3, strides=("1", "5")),
]

#: The references each reading is set against: the in-fold runs these copy, flag for flag.
REFERENCES = {"jrdb": CHECKPOINTS / f"jrdb_field_k5_enclose_stage3_s{SEED}", "drow": CHECKPOINTS / f"drow_softmax_k5_enclose_stage3_s{SEED}",
              "frog": CHECKPOINTS / f"a71_freeze_s{SEED}", "frog_stage2": CHECKPOINTS / STAGE2_DIRS[SEED]}

# ---- the hold-out stage 3 again, held to 45 epochs (decided 2026-11-19): the first stopped at its first epoch on JRDB's
# three-recording val, which the featureless memory's run showed pointing the wrong way, and so measured the stopping rule, not the folds
HOLD_OUT_LONG_STAGE3 = f"jrdb_field_k5_enclose_holdout_long_stage3_s{SEED}"
HOLD_OUT_RERUN = [
    jrdb_stage3(HOLD_OUT_LONG_STAGE3, HOLD_OUT[0] / BEST, "--fold-stage2", *(str(run / BEST) for run in HOLD_OUT), "--min-epochs", "45",
                needs=tuple(run.name for run in HOLD_OUT)),
    *(score(f"oof_jrdb_holdout_long{k}_test_s{SEED}", HOLD_OUT[k] / BEST, HOLD_OUT_LONG_STAGE3, *JRDB) for k in range(1, 4)),
]

JOBS = [*FEATURELESS, *HOLD_OUT_JOBS, *DROW_JOBS, *FROG_JOBS, *HOLD_OUT_RERUN]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
