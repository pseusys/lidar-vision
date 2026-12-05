#!/usr/bin/env python3
"""Every Sixth-Sense test figure re-scored without the test recording's stalled front laser, no training (owner,
2026-12-05).

The test recording's front laser repeats one scan for its first 140 s while the robot drives (`STALL_S` in
`sixth_sense_dataset.py`). Each released figure -- every `score` job of the queues that wrote one -- is read again on
its own partition's two stall variants: `-sanitized`, the stalled rows dropped from the data (the owner's), and
`-stall-unscored`, the stalled rows read and left unscored, so a memory still carries what it saw there into the live
rows. A re-score is the released job in everything but `--frog-mode` and `--out`, so each reading differs from the
released one in the stalled rows alone; a figure two queues wrote is read once, under the first one's name. The
authors' model is read this project's way on the sanitized test, where `-stall-unscored` scores the same rows: it reads
each row alone.

No training and no calibration: no training or val row stalls, so every checkpoint stands. Each file goes to
`results/sixth_sense_stall/`, named after the figure it re-reads with its variant appended.

    python queue_sixth_sense_stall.py --list
    python queue_sixth_sense_stall.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from typing import Dict, Tuple

import queue_phase4
import queue_sixth_sense_balanced
import queue_sixth_sense_features
import queue_sixth_sense_geometry
import queue_sixth_sense_tracker
import queue_sixth_sense_window_memory
from queue_phase4 import GATE, RESULTS
from run_queue import Job, main
from takheliped.datasets.sixth_sense_dataset import STALL_VARIANTS

OUT = RESULTS / "sixth_sense_stall"
#: The queues that wrote a released Sixth-Sense figure, in the order they ran.
SOURCES = (queue_phase4, queue_sixth_sense_tracker, queue_sixth_sense_balanced, queue_sixth_sense_geometry,
           queue_sixth_sense_window_memory, queue_sixth_sense_features)


def _value(cli: Tuple[str, ...], name: str, default: str) -> str:
    return cli[cli.index(name) + 1] if name in cli else default


def _without(cli: Tuple[str, ...], *names: str) -> Tuple[str, ...]:
    """`cli` without each one-valued flag in `names` and its value."""
    return tuple(arg for k, arg in enumerate(cli) if arg not in names and (k == 0 or cli[k - 1] not in names))


def released() -> Dict[Tuple[str, ...], Job]:
    """Every released Sixth-Sense score job by its command without `--out`: the first queue's, where two wrote one."""
    jobs: Dict[Tuple[str, ...], Job] = {}
    for queue in SOURCES:
        for job in queue.JOBS:
            if job.cli[:2] == ("train_takheliped.py", "score") and _value(job.cli, "--dataset", "").startswith("sixth-sense"):
                jobs.setdefault(_without(job.cli, "--out"), job)
    return jobs


def re_read(job: Job, variant: str) -> Job:
    """`job` on `variant` of its own partition, filed under its figure's name."""
    out = OUT / f"{job.outputs[0].stem}_{variant.replace('-', '_')}.json"
    partition = f"{_value(job.cli, '--frog-mode', 'official')}-{variant}"
    return Job(name=out.stem, outputs=(out,),
               cli=(*_without(job.cli, "--out", "--frog-mode"), "--frog-mode", partition, "--out", str(out)))


AUTHORS_OUT = OUT / "sixth_sense_baseline_sanitized.json"
AUTHORS = Job(name=AUTHORS_OUT.stem, outputs=(AUTHORS_OUT,),
              cli=("sixth_sense_baseline.py", "--partition", "official-sanitized", "--out", str(AUTHORS_OUT)))
JOBS = [AUTHORS, *(re_read(job, variant) for job in released().values() for variant in STALL_VARIANTS)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
