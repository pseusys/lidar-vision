"""DR-SPAAM on DROW's queue: the training job is DROW3's validated run of DR-SPAAM's DROW recipe with only what their
DR-SPAAM config changes -- the network and ten scans -- under a 30-hour budget, and the last weights are scored on test
both windowed and streaming."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_drspaam_drow as q  # noqa: E402
from queue_drow_validation import DRSPAAM_RECIPE  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _flag(cli, name):
    return cli[cli.index(name) + 1]


def test_the_queue_runs():
    validate(q.JOBS)


def test_the_training_job_is_drow3s_recipe_with_dr_spaams_network_and_window():
    cli = JOBS["drspaam_drow_recipe"].cli
    assert cli[0] == "train.py"
    assert (_flag(cli, "--detector"), _flag(cli, "--time-frame")) == ("drspaam", "10")
    assert "--drow-cutout" not in cli
    shared = [f for f in DRSPAAM_RECIPE if f not in ("--detector", "drow", "--time-frame", "1", "--drow-cutout", "drspaam")]
    assert all(f in cli for f in shared) and "--person-only" in cli and _flag(cli, "--patience") == "0"
    assert "--resumable" in cli and _flag(cli, "--time-budget-h") == "30"
    # Ten scans make a cutout frame ~1 MB (450 x 10 x 56 float32): DROW train's 17,665 cached would be ~17 GB, and the
    # first launch ran out of memory half way through epoch 1 (2026-12-11).
    assert "--no-frame-cache" in cli
    assert Path(_flag(cli, "--out")) == q.WEIGHTS == JOBS["drspaam_drow_recipe"].outputs[0]


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    """`--help` goes last: argparse checks every option before it, so an unknown flag or choice fails here and not
    three attempts into the queue (the training job's `--detector drspaam` did, 2026-12-11)."""
    job = JOBS[name]
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_last_weights_are_scored_on_test_windowed_and_streaming():
    windowed, streaming = JOBS["drspaam_drow_recipe_windowed"], JOBS["drspaam_drow_recipe_streaming"]
    for job in (windowed, streaming):
        assert job.needs == ("drspaam_drow_recipe",)
        assert Path(_flag(job.cli, "--drspaam")) == q.WEIGHTS
        assert (_flag(job.cli, "--dataset"), _flag(job.cli, "--split"), _flag(job.cli, "--eval-time-frame")) == ("drow", "test", "10")
        assert Path(_flag(job.cli, "--out")) == job.outputs[0]
    assert "--stream" in streaming.cli and "--stream" not in windowed.cli
