"""Sixth-Sense's cells in one queue (decided 2026-12-18): its authors' network on DROW, JRDB and FROG, and DROW3, DR-SPAAM
and LFE on Sixth-Sense -- both queues' jobs as each declares them, under one resource guard and its hard stop."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_sixth_sense_cells as q  # noqa: E402
import queue_sixth_sense_model  # noqa: E402
import queue_sixth_sense_third_party  # noqa: E402
from run_queue import validate  # noqa: E402


def test_the_queue_runs():
    validate(q.JOBS)


def test_it_holds_both_queues_jobs_as_they_declare_them_and_nothing_else():
    parts = [*queue_sixth_sense_model.JOBS, *queue_sixth_sense_third_party.JOBS]
    assert len(q.JOBS) == len(parts) == len({job.name for job in q.JOBS})
    assert {job.name: job for job in q.JOBS} == {job.name: job for job in parts}


def test_every_job_has_an_estimate_and_nothing_runs_past_the_hard_stop():
    assert all(job.estimate_h is not None for job in q.JOBS)
    assert q.GUARD.hard_stop == datetime(2026, 12, 22, 20, 0)
    assert q.GUARD == queue_sixth_sense_model.GUARD == queue_sixth_sense_third_party.GUARD
