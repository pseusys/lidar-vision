#!/usr/bin/env python3
"""The memory's ranking read on DROW, FROG and JRDB, no training (decided 2026-12-04; scheduled first 2026-12-06).

On Sixth-Sense's crop the memory read an old slot as a person, and there old slots are not people. Whether the other
datasets' memories lean on old slots the same way -- and how much of their gain (+15.5 / +4.8 / +4.8 pp on DROW, FROG
and JRDB at phase 4) rests on them -- is read by `memory_ranking.py` on each one's phase-4 seed 0: exactly what phase 4
scored, stage 2, memory and partition, on the test split, so each replay's AP checks against phase 4's `score` first.

    python queue_memory_ranking.py --list
    python queue_memory_ranking.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from typing import Tuple

from queue_phase4 import GATE, JOBS as PHASE4, RESULTS
from run_queue import Job, main

#: Phase 4's seed-0 score of each dataset on its released partition, smallest test first.
SCORED = {"drow": "drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_stage3_s0_scored",
          "jrdb": "jrdb_field_k5_enclose_circular_oof_nofeat_long_slots64_stage3_s0_scored",
          "frog": "frog_freeze_rec_oof_nofeat_slots64_stage3_s0_scored"}


def _value(cli: Tuple[str, ...], name: str, default: str = "") -> str:
    return cli[cli.index(name) + 1] if name in cli else default


def ranking(dataset: str, scored: Job) -> Job:
    """The ranking replay of what `scored` scored, on the test split."""
    out = RESULTS / f"memory_ranking_{dataset}_test_s0.json"
    return Job(name=out.stem, outputs=(out,),
               cli=("memory_ranking.py", "--stage2", _value(scored.cli, "--stage2"), "--memory", _value(scored.cli, "--memory"),
                    "--dataset", _value(scored.cli, "--dataset", "frog"), "--frog-mode", _value(scored.cli, "--frog-mode", "official"),
                    "--split", "test", "--out", str(out)))


_BY_NAME = {job.name: job for job in PHASE4}
JOBS = [ranking(dataset, _BY_NAME[name]) for dataset, name in SCORED.items()]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
