"""Sixth-Sense's network on FROG, DROW and JRDB's queue: per dataset, its splits written in their layout, their `train.py`
on them, and the finished run scored on the dataset's test split -- every job under the resource guard."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_sixth_sense_model as q  # noqa: E402
import sixth_sense_retrain as ss  # noqa: E402
from run_queue import ordered, validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def test_the_queue_runs():
    validate(q.JOBS)


def test_each_dataset_is_written_trained_and_scored_in_that_order():
    for dataset in ("drow", "jrdb", "frog"):
        export, trained, scored = (JOBS[f"sixth_sense_model_{dataset}{part}"] for part in ("_export", "", "_test"))
        assert export.cli == ("sixth_sense_retrain.py", "export", "--dataset", dataset)
        assert set(export.outputs) == set(ss.files(dataset).values())
        assert trained.cli[:4] == ("sixth_sense_retrain.py", "train", "--dataset", dataset) and trained.needs == (export.name,)
        assert trained.outputs == (ss.RUNS / f"sixth_sense_model_{dataset}" / ss.DONE,)
        assert scored.cli[:4] == ("sixth_sense_retrain.py", "score", "--dataset", dataset) and scored.needs == (trained.name,)
        assert str(scored.outputs[0]) == scored.cli[scored.cli.index("--out") + 1]


def test_each_step_runs_for_every_dataset_before_the_next_frog_last():
    names = [job.name for job in ordered(q.JOBS)]
    steps = [[f"sixth_sense_model_{d}{part}" for d in ("drow", "jrdb", "frog")] for part in ("_export", "", "_test")]
    assert names == [name for step in steps for name in step]


def test_every_job_has_an_estimate_and_nothing_runs_past_the_hard_stop():
    assert all(job.estimate_h is not None for job in q.JOBS)
    assert q.GUARD.hard_stop == datetime(2026, 12, 22, 20, 0)


def test_every_command_gets_through_its_own_parser():
    utils = Path(__file__).parent.parent / "utils"
    for job in q.JOBS:
        run = subprocess.run([sys.executable, *job.cli, "--help"], cwd=utils, capture_output=True, text=True)
        assert run.returncode == 0, (job.name, run.stderr[-2000:])
