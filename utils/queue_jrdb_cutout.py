#!/usr/bin/env python3
"""DROW3 at `T=1` on JRDB, on DR-SPAAM's own JRDB recipe: the in-house cutout reference for TAKHeLiPeD's JRDB numbers.

On DROW the comparison that counted was a cutout retrained here on the same frames and scored by the same code
(`CHANGELOG.md`, 2026-11-08), not a published figure; this is that comparison on JRDB. The recipe is DR-SPAAM's
`cfgs/base_drow_jrdb_cfg.yaml`, which is their DROW recipe (`queue_drow_validation.py`'s `DRSPAAM_RECIPE`) with the
learning rate held to epoch 10 and JRDB's 0.4 m person radius; their JRDB targets -- the 0.4-0.8 m ring and the labels
the laser does not see ignored -- come with the dataset (`train.py`'s `jrdb_targets`). It trains on the same 14
recordings as TAKHeLiPeD's JRDB run, not DR-SPAAM's 17, so the two read the same frames; last weights, as DR-SPAAM keeps.

Then test and train are scored by `evaluate.py`, and test again by `jrdb_visibility.py`, which sorts its false positives.

    python queue_jrdb_cutout.py --list
    python queue_jrdb_cutout.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows; about 13 hours.
"""

from run_queue import REPO, Job, main

JRDB_RECIPE = ("--detector", "drow", "--dataset", "jrdb", "--time-frame", "1", "--drow-cutout", "drspaam",
               "--person-only", "--vote-radius", "0.4", "--no-class-balance", "--vote-loss", "euclidean",
               "--vote-weight", "1", "--amsgrad", "--weight-decay", "0", "--lr", "1e-3", "--lr-schedule",
               "exponential", "--lr-decay-from-epoch", "10", "--min-lr", "1e-6", "--epochs", "40", "--batch-size", "8",
               "--dropout", "0.5", "--patience", "0")

WEIGHTS = REPO / "checkpoints_jrdb" / "drow_t1_drspaam_jrdb.pth"
RESULTS = REPO / "results"

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def score(split: str) -> Job:
    out = RESULTS / f"drow_t1_drspaam_jrdb_{split}.json"
    return Job(name=f"cutout_jrdb_{split}", outputs=(out,), needs=("cutout_jrdb",),
               cli=("evaluate.py", "--dataset", "jrdb", "--split", split, "--drow", str(WEIGHTS), "--no-bench",
                    "--out", str(out)))


#: Not the recipe but the host. Cached, JRDB's train cutouts hold 4.3 GB (17,557 frames x 1,091 beams x 56 points), and
#: rebuilding one frame takes 1.1 ms, about 20 s an epoch; nothing is augmented, so the inputs are the same either way.
#: An epoch takes 34-42 minutes, so the run saves its whole state after each one: stopped (the processes killed) and
#: relaunched (`schtasks /run`), it loses only the epoch in progress, and the runner's retry continues the same way.
HOST = ("--no-frame-cache", "--resumable")

JOBS = [Job(name="cutout_jrdb", outputs=(WEIGHTS,), cli=("train.py", *JRDB_RECIPE, *HOST, "--out", str(WEIGHTS))),
        score("test"),
        Job(name="cutout_jrdb_visibility", needs=("cutout_jrdb",), cwd=REPO,
            cli=("utils/jrdb_visibility.py", "--cutout", str(WEIGHTS), "--out", str(RESULTS / "jrdb_visibility.json"))),
        score("train")]


if __name__ == "__main__":
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)       # `train.py` saves into an existing directory only
    raise SystemExit(main(JOBS, gate=GATE))
