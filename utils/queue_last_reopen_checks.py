#!/usr/bin/env python3
"""The last three reopen checks, no training (owner, 2026-11-29: "172-174 only").

1. **Both candidate decoders on Sixth-Sense** (`stage2_probe.py --dataset sixth-sense-circle`): its floor coverage is
   95.95%, the first dataset below 98%; does DROW's vote grid reach the people `nms-mean` misses, and their union?
2. **Sixth-Sense's flicker** (`sixth-sense-circle-one-sided`): the adopted detector on its own scan and on the
   one-sided scan -- each reading the median of its newest three where farther than it -- stage 2 alone and whole, band
   by band at 1, 3 and 10 m.
3. **World-location persistence on JRDB** (`persistence_jrdb.py`): both location-keyed filters on the adopted memory's
   output, stationary and moving frames apart.

    python queue_last_reopen_checks.py --list
    python queue_last_reopen_checks.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_near_range import DIAGNOSIS
from queue_phase4 import RESULTS
from queue_stage2_screens import SCREENS_GATE
from run_queue import Job, main

EDGES = ("--eval-range-edges", "1", "3", "10")


def _arg(job: Job, flag: str) -> str:
    return job.cli[job.cli.index(flag) + 1]


SIXTH = next(j for j in DIAGNOSIS if j.name == "near_range_sixth_sense_whole")
JRDB = next(j for j in DIAGNOSIS if j.name == "near_range_jrdb_whole")


def score(name: str, dataset: str, memory: bool) -> Job:
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,),
               cli=("train_takheliped.py", "score", "--dataset", dataset, "--stage2", _arg(SIXTH, "--stage2"),
                    *(("--memory", _arg(SIXTH, "--memory")) if memory else ()), "--test-strides", "1", *EDGES, "--out", str(out)))


PROBE = RESULTS / "stage2_probe_sixth_sense.json"
PERSISTENCE = RESULTS / "persistence_jrdb.json"
JOBS = [
    Job(name="stage2_probe_sixth_sense", outputs=(PROBE,),
        cli=("stage2_probe.py", "--stage2", _arg(SIXTH, "--stage2"), "--dataset", "sixth-sense-circle", "--split", "test",
             "--stride", "1", "--decoders", "vote-grid", "nms-mean", "union", "--out", str(PROBE))),
    score("raw_sixth_sense_stage2", "sixth-sense-circle", memory=False),
    score("one_sided_sixth_sense_stage2", "sixth-sense-circle-one-sided", memory=False),
    score("raw_sixth_sense_whole", "sixth-sense-circle", memory=True),
    score("one_sided_sixth_sense_whole", "sixth-sense-circle-one-sided", memory=True),
    Job(name="persistence_jrdb", outputs=(PERSISTENCE,),
        cli=("persistence_jrdb.py", "--dataset", "jrdb", "--stage2", _arg(JRDB, "--stage2"), "--memory", _arg(JRDB, "--memory"),
             "--out", str(PERSISTENCE))),
]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
