#!/usr/bin/env python3
"""Phase 2's JRDB screens, one seed each (decided 2026-11-17: no pass bars, decisions in phase 3).

Each arm is `queue_jrdb.py`'s baseline -- the frozen architecture with JRDB's own values, `jrdb_stage2_s0` and
`jrdb_stage3_s0` -- plus one change:

- `jrdb_field_k5_s0`: the per-beam norm at kernel 5 (the question of whether JRDB is DROW-like or FROG-like), and its
  stage 3 at the baseline's recipe on its val-best checkpoint, as the baseline's was;
- `jrdb_field_k5_enclose_s0`: the same with half the training scans enclosed (`--enclose 0.5`), the change that
  lifted DROW's stage 2 by 7.8 pp;
- out-of-fold candidates for stage 3 (decided 2026-11-18): the augmented stage 2 trained on alternate halves of the
  training recordings, `jrdb_field_k5_enclose_fold{0,1}_s0`; stage 3 on each recording's candidates from the fold
  that never saw it, `jrdb_field_k5_enclose_oof_stage3_s0`, tested on fold 0's candidates and again on fold 1's. Its
  reading is the memory's lift over the same network's candidates, -0.35 pp in `jrdb_field_k5_enclose_stage3_s0`.

    python queue_phase2.py --list
    python queue_phase2.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from queue_jrdb import BEST, FROZEN, JRDB, LIMIT, RECIPE
from run_queue import CHECKPOINTS, Job, REPO, OLD_STAGE3_DEFAULTS, main

PER_BEAM_K5 = ("--norm", "position", "--kernel-size", "5")
SEED = 0

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def stage2(name: str, *flags: str) -> Job:
    out = CHECKPOINTS / f"{name}_s{SEED}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *JRDB, *LIMIT, *RECIPE, *flags, "--seed", str(SEED), "--out-dir", str(out), "--resume"))


def stage3(name: str) -> Job:
    """Stage 3 at the baseline's recipe on a stage 2's val-best checkpoint, as `jrdb_stage3_s0` was."""
    source, out = CHECKPOINTS / f"{name}_s{SEED}", CHECKPOINTS / f"{name}_stage3_s{SEED}"
    return Job(name=out.name, outputs=(out / "step3a_results.json",), needs=(source.name,),
               cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, *JRDB, "--stage2", str(source / BEST), *FROZEN,
                    "--chunk-s", "10", "--seed", str(SEED), "--out-dir", str(out), "--resume"))


FOLDS = 2
ENCLOSED = (*PER_BEAM_K5, "--enclose", "0.5")
FOLD_RUNS = [CHECKPOINTS / f"jrdb_field_k5_enclose_fold{k}_s{SEED}" for k in range(FOLDS)]
OUT_OF_FOLD = CHECKPOINTS / f"jrdb_field_k5_enclose_oof_stage3_s{SEED}"


def out_of_fold_stage3() -> Job:
    """Stage 3 at the baseline's recipe on out-of-fold candidates: each training recording's from the fold network that
    never saw it, val and test from fold 0's -- the memory reads the network's decoder features, so it is tested on one
    it trained on."""
    folds = [run / BEST for run in FOLD_RUNS]
    return Job(name=OUT_OF_FOLD.name, outputs=(OUT_OF_FOLD / "step3a_results.json",), needs=tuple(run.name for run in FOLD_RUNS),
               cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, *JRDB, "--stage2", str(folds[0]), "--fold-stage2", *map(str, folds), *FROZEN,
                    "--chunk-s", "10", "--seed", str(SEED), "--out-dir", str(OUT_OF_FOLD), "--resume"))


def score_on_fold(k: int) -> Job:
    """The out-of-fold memory's test read on fold `k`'s candidates, beside fold 0's in its own `step3a_results.json`."""
    out = REPO / "results" / f"oof_jrdb_fold{k}_test_s{SEED}.json"
    return Job(name=f"oof_score_fold{k}", outputs=(out,), needs=(OUT_OF_FOLD.name,),
               cli=("train_takheliped.py", "score", *JRDB, "--stage2", str(FOLD_RUNS[k] / BEST),
                    "--memory", str(OUT_OF_FOLD / "step3a_object_memory.best.pth"), "--test-strides", "1", "--out", str(out)))


JOBS = [stage2("jrdb_field_k5", *PER_BEAM_K5), stage3("jrdb_field_k5"),
        stage2("jrdb_field_k5_enclose", *PER_BEAM_K5, "--enclose", "0.5"), stage3("jrdb_field_k5_enclose"),
        *(stage2(f"jrdb_field_k5_enclose_fold{k}", *ENCLOSED, "--fold", str(k), "--folds", str(FOLDS)) for k in range(FOLDS)),
        out_of_fold_stage3(), score_on_fold(1)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
