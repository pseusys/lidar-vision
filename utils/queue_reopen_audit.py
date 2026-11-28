#!/usr/bin/env python3
"""The rejected ideas' reopen conditions measured, and the error sources by range, no training (owner, 2026-11-28).

The owner's two calls: measure the conditions `memory/rejected-ideas.md` found met on paper and never measured; and,
with no range-specific detector to be built, find what the leading error is under 1 m and beyond 3 m. Each dataset is
read through the stage 2 (and memory) its whole-detector band reading used (`queue_near_range.py`), so the candidates
are those numbers' own and the caches are reused:

1. `reopen_audit.py` on FROG, DROW, JRDB and Sixth-Sense -- floor coverage, displaced people, close pairs, stationary time;
2. `memory_diagnosis.py --slot-rules` on FROG, DROW and JRDB at the adopted 64 slots -- a live slot within 0.5 m at three
   gates, the association entries' reading -- and `--recovery` with each adopted memory, the "more candidates" one;
3. each whole detector and the two cutouts band by band at 1, 3 and 10 m, every miss and false positive given its cause.

    python queue_reopen_audit.py --list
    python queue_reopen_audit.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from typing import Dict, List

from queue_near_range import DIAGNOSIS
from queue_phase4 import RESULTS
from queue_stage2_screens import SCREENS_GATE
from run_queue import REPO, Job, main

EDGES = ("1", "3", "10")
CUTOUTS = {"drow": REPO / "checkpoints_drow" / "drow_t1_drspaam_recipe.pth", "jrdb": REPO / "checkpoints_jrdb" / "drow_t1_drspaam_jrdb.pth"}


def _arg(job: Job, flag: str, default: str = None) -> str:
    return job.cli[job.cli.index(flag) + 1] if flag in job.cli else default


def readings() -> Dict[str, Dict[str, str]]:
    """Per dataset, the dataset, partition, stage 2, memory and stride its whole-detector band reading used."""
    out = {}
    for job in DIAGNOSIS:
        if job.name.startswith("near_range_") and job.name.endswith("_whole"):
            name = job.name.removeprefix("near_range_").removesuffix("_whole")
            out[name] = dict(dataset=_arg(job, "--dataset", "frog"), mode=_arg(job, "--frog-mode"), stage2=_arg(job, "--stage2"),
                             memory=_arg(job, "--memory"), stride=_arg(job, "--test-strides"))
    return out


def _data_flags(r: Dict[str, str]) -> tuple:
    return ("--dataset", r["dataset"], *(("--frog-mode", r["mode"]) if r["mode"] else ()))


def jobs() -> List[Job]:
    out = []
    for name, r in readings().items():
        result = RESULTS / f"reopen_audit_{name}.json"
        out.append(Job(name=f"reopen_audit_{name}", outputs=(result,),
                       cli=("reopen_audit.py", *_data_flags(r), "--stage2", r["stage2"], "--out", str(result))))
    for name, r in readings().items():
        if name == "sixth_sense":
            continue
        for mode, extra in (("slot_rules", ("--slot-rules", "--slots", "64")), ("recovery", ("--recovery", "--memory", r["memory"]))):
            result = RESULTS / f"{mode}_{name}.json"
            out.append(Job(name=f"{mode}_{name}", outputs=(result,),
                           cli=("memory_diagnosis.py", *extra, *_data_flags(r), "--stage2", r["stage2"], "--out", str(result))))
    for name, r in readings().items():
        result = RESULTS / f"error_sources_{name}.json"
        out.append(Job(name=f"error_sources_{name}", outputs=(result,),
                       cli=("train_takheliped.py", "score", *_data_flags(r), "--stage2", r["stage2"], "--memory", r["memory"],
                            "--test-strides", r["stride"], "--eval-range-edges", *EDGES, "--out", str(result))))
    for dataset, weights in CUTOUTS.items():
        result = RESULTS / f"error_sources_cutout_{dataset}.json"
        out.append(Job(name=f"error_sources_cutout_{dataset}", outputs=(result,),
                       cli=("cutout_range_split.py", "--cutout", str(weights), "--dataset", dataset, "--edges", *EDGES, "--out", str(result))))
    return out


JOBS = jobs()


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
