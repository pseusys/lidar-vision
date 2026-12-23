"""Why the cutout family leads on JRDB, read two ways: each family's train-against-test gap, and both band by band of
range through the decoder each is read with.

What must hold: the cutout is DROW3's JRDB retrain, the weights its JRDB cell is read from, decoded by its authors'
suppression on train and on test; TAKHeLiPeD is phase 4's JRDB seed 0, stage 2 alone on train and on test and the
whole detector on test, by the scoring command phase 4 read it with; every reading is at stride 1 and cut at the same
edges; each job writes a file of its own; the queue runs behind the full suite and the memory guard, no time cap.
"""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_cutout_family as q  # noqa: E402
from queue_jrdb_cutout import WEIGHTS  # noqa: E402
from queue_phase4 import GATE, READ, jrdb_stage3_name, memory_of  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}
NAME, STAGE2, FLAGS = next(entry for entry in READ if entry[0] == jrdb_stage3_name(0))


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def _values(cli, flag):
    """Every value after `flag` up to the next flag."""
    start = cli.index(flag) + 1
    end = next((i for i in range(start, len(cli)) if cli[i].startswith("--")), len(cli))
    return tuple(cli[start:end])


def test_the_queue_runs_behind_the_full_suite_and_a_memory_guard_with_no_time_cap():
    validate(q.JOBS)
    assert q.GATE == GATE
    assert q.GUARD.hard_stop is None
    assert all(job.estimate_h is None for job in q.JOBS)


def test_the_cutout_is_the_jrdb_retrain_decoded_by_its_authors_on_train_and_test():
    cutouts = [job for job in q.JOBS if job.cli[0] == "cutout_range_split.py"]
    assert sorted(_value(job.cli, "--split") for job in cutouts) == ["test", "train"]
    for job in cutouts:
        assert Path(_value(job.cli, "--cutout")) == WEIGHTS, job.name
        assert _value(job.cli, "--dataset") == "jrdb" and _value(job.cli, "--decoder") == "authors", job.name


def test_takheliped_is_phase_fours_jrdb_seed_0_stage_2_on_both_splits_and_the_whole_detector_on_test():
    scored = [job for job in q.JOBS if job.cli[:2] == ("train_takheliped.py", "score")]
    readings = sorted((_value(job.cli, "--split"), "--memory" in job.cli) for job in scored)
    assert readings == [("test", False), ("test", True), ("train", False)]
    for job in scored:
        assert job.cli[2:2 + len(FLAGS)] == FLAGS, job.name
        assert Path(_value(job.cli, "--stage2")) == STAGE2, job.name
        if "--memory" in job.cli:
            assert Path(_value(job.cli, "--memory")) == memory_of(NAME)


def test_every_reading_is_at_stride_1_cut_at_the_same_edges():
    for job in q.JOBS:
        edges = _values(job.cli, "--edges" if "--edges" in job.cli else "--eval-range-edges")
        assert edges == q.EDGES, job.name
        if "--test-strides" in job.cli:
            assert _values(job.cli, "--test-strides") == ("1",), job.name


def test_each_job_writes_a_file_of_its_own():
    outs = [Path(_value(job.cli, "--out")) for job in q.JOBS]
    assert [job.outputs for job in q.JOBS] == [(out,) for out in outs]
    assert len(set(outs)) == len(outs)
    assert all(out.name.startswith("families_jrdb_") for out in outs)


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    """`--help` last: argparse checks every option before it, so an unknown flag fails here, not in the queue."""
    job = JOBS[name]
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
