#!/usr/bin/env python3
"""Everything before phase 3 that needs no new code (owner, 2026-11-19), one seed each.

Each job is a reference run's command plus one change, so its reading is the change's alone:

- **145, DROW's screened stage-2 levers combined**, against `drow_softmax_k5_enclose_s0` (51.95%): the corridor draw
  instead of the room, the metric field at 1 m, and both;
- **148, the metric field and the corridor on JRDB**, against `jrdb_field_k5_enclose_s0` (71.11%);
- **147, the out-of-fold recipe on JRDB, finished**: the featureless two-fold memory held to 45 epochs, and four
  hold-out folds with the featureless memory -- both tested on the full stage 2;
- **146, the out-of-fold recipe on DROW**: the featureless memory on the two day folds tested on the full stage 2, and
  three hold-out folds by day with the features kept;
- **149, the featureless out-of-fold memory on FROG**, tested on the full frozen stage 2;
- **133, JRDB's frozen baseline at seeds 1 and 2**, the spread phase 3 reads JRDB's differences against;
- **77 and 76, DROW's memory capacity and chunk length**, on the adopted DROW stage 2 against its 65.76%;
- **78, beam-roll augmentation** (`--roll-deg 30`) on each dataset's adopted stage 2;
- **124, DROW's bursts densified** (`--frog-mode official-densified`): the leave-one-out validation and the matcher's
  accuracy on JRDB first (`densify_bursts.py`), then the densified stage 2 and its end-to-end run;
- **122 (b) and (c), DROW's remaining levers on JRDB**: val's averaging choice on JRDB's adopted stage 2, scored alone,
  and DR-SPAAM's JRDB targets (`--ignore-unseen-m 0.8`) on it;
- **113's background transplant** (`--transplant 0.5`) in place of the room on DROW's and JRDB's adopted stage 2s.

    python queue_pre_phase3.py --list
    python queue_pre_phase3.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from queue_freeze import ADOPTED
from queue_jrdb import BEST, FROZEN, JRDB, LIMIT, RECIPE
from queue_out_of_fold import AVERAGED, DROW_FOLDS, FROG_FOLDS, FULL, HOLD_OUT, NO_FEATURES, jrdb_stage2, jrdb_stage3, score
from queue_phase1 import ARMS, STAGE2
from queue_phase2 import ENCLOSED, FOLD_RUNS, PER_BEAM_K5
from queue_position_norm_k5 import FROZEN as DROW_FROZEN
from queue_position_norm_k5 import VAL_CHOSEN, val_chosen
from run_queue import CHECKPOINTS, Job, REPO, main

SEED = 0
DROW_REFERENCE = CHECKPOINTS / f"drow_softmax_k5_enclose_s{SEED}"
FROG_REFERENCE = CHECKPOINTS / f"a71_soft_label_s{SEED}"
CORRIDOR = ("--enclose-shape", "corridor")
FIELD = ("--field-m", "1.0")
LONG = ("--min-epochs", "45")

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def drow_stage2(name: str, *flags: str, seed: int = SEED) -> Job:
    """`drow_softmax_k5_enclose_s0`'s command -- `queue_phase1.py`'s stage 2 -- plus `flags`."""
    out = CHECKPOINTS / f"{name}_s{seed}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *STAGE2, *ARMS["drow_softmax_k5_enclose"], *flags, "--seed", str(seed),
                    "--out-dir", str(out), "--resume"))


def drow_stage3(name: str, stage2, *flags: str, needs: tuple = ()) -> Job:
    """`drow_softmax_k5_enclose_stage3_s0`'s command -- the frozen DROW recipe on a val-chosen stage 2 -- plus `flags`,
    placed after the recipe: `--chunk-s` takes a list and the last one given wins, and the recipe gives 10."""
    out = CHECKPOINTS / name
    return Job(name=name, outputs=(out / "step3a_results.json",), needs=needs,
               cli=("train_takheliped.py", "step3a", "--dataset", "drow", "--stage2", str(stage2), *DROW_FROZEN, *flags,
                    "--seed", str(SEED), "--out-dir", str(out), "--resume"))


# ---- 145: DROW's levers combined
COMBINED = [drow_stage2("drow_softmax_k5_corridor", *CORRIDOR), drow_stage2("drow_softmax_k5_enclose_metric_1m", *FIELD),
            drow_stage2("drow_softmax_k5_corridor_metric_1m", *CORRIDOR, *FIELD)]

# ---- 148: phase 1's changes on JRDB
JRDB_LEVERS = [jrdb_stage2("jrdb_field_k5_enclose_metric_1m", *ENCLOSED, *FIELD),
               jrdb_stage2("jrdb_field_k5_corridor", *PER_BEAM_K5, "--enclose", "0.5", *CORRIDOR)]

# ---- 147: the out-of-fold recipe on JRDB, finished
JRDB_OOF = [
    jrdb_stage3(f"jrdb_field_k5_enclose_oof_nofeat_long_stage3_s{SEED}", FULL, "--fold-stage2", *(str(run / BEST) for run in FOLD_RUNS),
                *NO_FEATURES, *LONG),
    jrdb_stage3(f"jrdb_field_k5_enclose_holdout_nofeat_stage3_s{SEED}", FULL, "--fold-stage2", *(str(run / BEST) for run in HOLD_OUT),
                *NO_FEATURES, *LONG),
]

# ---- 146: the out-of-fold recipe on DROW
DROW_HOLD_OUT = [CHECKPOINTS / f"drow_softmax_k5_enclose_hold{k}of3day_s{SEED}" for k in range(3)]
DROW_HOLD_OUT_STAGE3 = f"drow_softmax_k5_enclose_holdout_day_stage3_s{SEED}"
DROW_OOF = [
    drow_stage3(f"drow_softmax_k5_enclose_day_oof_nofeat_stage3_s{SEED}", DROW_REFERENCE / VAL_CHOSEN,
                "--fold-stage2", *(str(run / VAL_CHOSEN) for run in DROW_FOLDS), *NO_FEATURES),
    *(drow_stage2(run.name[:-len(f"_s{SEED}")], "--fold", str(k), "--folds", "3", "--fold-by", "day", "--hold-out")
      for k, run in enumerate(DROW_HOLD_OUT)),
    *(val_chosen(run, "--dataset", "drow", needs=(run.name,)) for run in DROW_HOLD_OUT),
    drow_stage3(DROW_HOLD_OUT_STAGE3, DROW_HOLD_OUT[0] / VAL_CHOSEN, "--fold-stage2", *(str(run / VAL_CHOSEN) for run in DROW_HOLD_OUT),
                needs=tuple(f"{run.name}_val_chosen" for run in DROW_HOLD_OUT)),
    *(score(f"oof_drow_holdout_day{k}_test_s{SEED}", DROW_HOLD_OUT[k] / VAL_CHOSEN, DROW_HOLD_OUT_STAGE3, "--dataset", "drow")
      for k in range(1, 3)),
]

# ---- 149: the featureless out-of-fold memory on FROG
FROG_OOF = [Job(name=f"frog_freeze_rec_oof_nofeat_stage3_s{SEED}",
                outputs=(CHECKPOINTS / f"frog_freeze_rec_oof_nofeat_stage3_s{SEED}" / "step3a_results.json",),
                cli=("train_takheliped.py", "step3a", "--stage2", str(FROG_REFERENCE / AVERAGED), "--fold-stage2",
                     *(str(run / AVERAGED) for run in FROG_FOLDS), *NO_FEATURES, *ADOPTED, "--seed", str(SEED),
                     "--out-dir", str(CHECKPOINTS / f"frog_freeze_rec_oof_nofeat_stage3_s{SEED}"), "--resume"))]


# ---- 133: JRDB's frozen baseline at seeds 1 and 2, `queue_jrdb.py`'s two jobs at another seed
def jrdb_baseline(seed: int) -> list:
    stage2, stage3 = CHECKPOINTS / f"jrdb_stage2_s{seed}", CHECKPOINTS / f"jrdb_stage3_s{seed}"
    return [Job(name=stage2.name, outputs=(stage2 / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *JRDB, *LIMIT, *RECIPE, "--seed", str(seed), "--out-dir", str(stage2), "--resume")),
            Job(name=stage3.name, outputs=(stage3 / "step3a_results.json",), needs=(stage2.name,),
                cli=("train_takheliped.py", "step3a", *JRDB, "--stage2", str(stage2 / BEST), *FROZEN,
                     "--chunk-s", "10", "--seed", str(seed), "--out-dir", str(stage3), "--resume"))]


JRDB_SEEDS = [*jrdb_baseline(1), *jrdb_baseline(2)]

# ---- 77, 76: DROW's memory capacity and chunk length, on the adopted DROW stage 2
DROW_MEMORY = [drow_stage3(f"drow_softmax_k5_enclose_slots{k}_stage3_s{SEED}", DROW_REFERENCE / VAL_CHOSEN, "--slots", str(k)) for k in (64, 128)]
DROW_MEMORY.append(drow_stage3(f"drow_softmax_k5_enclose_chunk35_stage3_s{SEED}", DROW_REFERENCE / VAL_CHOSEN, "--chunk-s", "35"))

# ---- 78: beam-roll augmentation, each dataset's adopted stage 2 plus `--roll-deg 30`
ROLL = ("--roll-deg", "30")
FROG_ROLL = CHECKPOINTS / f"frog_soft_label_roll30_s{SEED}"
BEAM_ROLL = [drow_stage2("drow_softmax_k5_enclose_roll30", *ROLL), jrdb_stage2("jrdb_field_k5_enclose_roll30", *ENCLOSED, *ROLL),
             Job(name=FROG_ROLL.name, outputs=(FROG_ROLL / "step2_results.json",),
                 cli=("train_takheliped.py", "step2", "--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3", *ROLL,
                      "--seed", str(SEED), "--out-dir", str(FROG_ROLL), "--resume"))]

# ---- 124: DROW's bursts densified -- validated first, then trained, then end to end
DENSIFY_CHECK = Job(name="densify_bursts_check", outputs=(REPO / "results" / "densify_bursts.json",), cli=("densify_bursts.py",))
DENSIFIED = CHECKPOINTS / f"drow_softmax_k5_enclose_densified_s{SEED}"
DENSIFY = [DENSIFY_CHECK,
           Job(name=DENSIFIED.name, outputs=(DENSIFIED / "step2_results.json",), needs=(DENSIFY_CHECK.name,),
               cli=drow_stage2("drow_softmax_k5_enclose_densified", "--frog-mode", "official-densified").cli),
           val_chosen(DENSIFIED, "--dataset", "drow", needs=(DENSIFIED.name,)),
           drow_stage3(f"drow_softmax_k5_enclose_densified_stage3_s{SEED}", DENSIFIED / VAL_CHOSEN, "--frog-mode", "official-densified",
                       needs=(f"{DENSIFIED.name}_val_chosen",))]

# ---- 122 (b), (c): val's averaging choice on JRDB, and DR-SPAAM's JRDB targets
JRDB_ADOPTED = CHECKPOINTS / f"jrdb_field_k5_enclose_s{SEED}"
JRDB_AVERAGED_SCORE = REPO / "results" / f"jrdb_field_k5_enclose_val_chosen_s{SEED}.json"
JRDB_MORE = [val_chosen(JRDB_ADOPTED, "--dataset", "jrdb"),
             Job(name=f"jrdb_field_k5_enclose_val_chosen_score_s{SEED}", outputs=(JRDB_AVERAGED_SCORE,), needs=(f"{JRDB_ADOPTED.name}_val_chosen",),
                 cli=("train_takheliped.py", "score", *JRDB, "--stage2", str(JRDB_ADOPTED / VAL_CHOSEN), "--test-strides", "1",
                      "--out", str(JRDB_AVERAGED_SCORE))),
             jrdb_stage2("jrdb_field_k5_enclose_unseen08", *ENCLOSED, "--ignore-unseen-m", "0.8")]

# ---- 113: the background transplant in place of the room
TRANSPLANT = ("--enclose", "0", "--transplant", "0.5")
TRANSPLANTS = [drow_stage2("drow_softmax_k5_transplant", *TRANSPLANT), jrdb_stage2("jrdb_field_k5_transplant", *ENCLOSED, *TRANSPLANT)]

JOBS = [*COMBINED, *JRDB_LEVERS, *JRDB_OOF, *DROW_OOF, *FROG_OOF, *JRDB_SEEDS, *DROW_MEMORY, *BEAM_ROLL, *DENSIFY, *JRDB_MORE,
        *TRANSPLANTS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
