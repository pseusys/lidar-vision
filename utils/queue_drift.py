#!/usr/bin/env python3
"""Jittered-odometry training, screened on the adopted memory before phase 4 (owner, 2026-11-27), one seed.

On the superseded architecture, training stage 3 on odometry that drifts -- a rate drawn per stream and redrawn each
chunk, up to 0.05 m/s and 2 deg/s -- bought +4.34 pp at 0.1 m/s of test drift for -0.38 pp on clean odometry
(`CHANGELOG.md`, 2026-10-02). It was never retried on the featureless out-of-fold memory. This retrains DROW's and
JRDB's adopted seed-0 memories that way, each one its control's exact command with the two drift flags added, on the
same stage 2s and candidate caches; then scores both memories of each dataset at 0, 0.005, 0.02, 0.05 and 0.1 m/s of
test drift with 0.5 deg/s of heading, `slot_experiments.py odometry`'s sweep, through `train_takheliped.py score`.

DROW then JRDB, by the owner's screening pipeline. The reading is made together, not by a bar: a clean-odometry
loss inside the seed spread beside a clear gain under drift argues for a default in every phase-4 run.

    python queue_drift.py --list
    python queue_drift.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path
from typing import List

from queue_combined_drow import DENSIFIED
from queue_drow_full_recipe import JOBS as DROW_CONTROL
from queue_jrdb import JRDB as JRDB_FLAGS
from queue_phase4 import RESULTS
from queue_slots64 import JRDB as JRDB_CONTROL
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

TRAIN_DRIFT = ("--train-drift-m-per-s", "0.05", "--train-heading-deg-per-s", "2")
DRIFTS_M_PER_S = (0.0, 0.005, 0.02, 0.05, 0.1)
HEADING_DEG_PER_S = 0.5
MEMORY = "step3a_object_memory.best.pth"


def drift_trained(control: Job, name: str) -> Job:
    """`control`'s command with the drift flags added and its output moved to `name`'s own directory."""
    out = CHECKPOINTS / name
    cli = list(control.cli)
    cli[cli.index("--out-dir") + 1] = str(out)
    return Job(name=name, outputs=(out / "step3a_results.json",), cli=(*cli, *TRAIN_DRIFT))


def _arg(job: Job, flag: str) -> str:
    return job.cli[job.cli.index(flag) + 1]


def sweep(dataset: str, flags: tuple, control: Job, trained: Job, tag: str = "drift_score") -> List[Job]:
    """Both memories scored on every annotated test frame at each test drift, each result named by `tag`."""
    stage2 = _arg(control, "--stage2")
    jobs = []
    for arm, run, needs in (("control", control, ()), ("trained", trained, (trained.name,))):
        memory = Path(_arg(run, "--out-dir")) / MEMORY
        for drift in DRIFTS_M_PER_S:
            name = f"{dataset}_{arm}_{tag}_{drift:g}"
            out = RESULTS / f"{name}.json"
            heading = HEADING_DEG_PER_S if drift else 0.0
            jobs.append(Job(name=name, outputs=(out,), needs=needs,
                            cli=("train_takheliped.py", "score", *flags, "--stage2", stage2, "--memory", str(memory),
                                 "--test-strides", "1", "--eval-drift-m-per-s", f"{drift:g}",
                                 "--eval-heading-deg-per-s", f"{heading:g}", "--out", str(out))))
    return jobs


DROW = drift_trained(DROW_CONTROL[0], "drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_drift_stage3_s0")
JRDB = drift_trained(JRDB_CONTROL, "jrdb_field_k5_enclose_oof_nofeat_long_slots64_drift_stage3_s0")
SCORES = [*sweep("drow", ("--dataset", "drow", *DENSIFIED), DROW_CONTROL[0], DROW),
          *sweep("jrdb", JRDB_FLAGS, JRDB_CONTROL, JRDB)]
JOBS = [DROW, JRDB, *SCORES]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
