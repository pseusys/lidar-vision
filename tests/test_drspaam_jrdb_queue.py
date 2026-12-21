"""DR-SPAAM retrained on JRDB's two 2D lasers on its own JRDB configuration (`base_dr_spaam_jrdb_cfg.yaml` in DR-SPAAM's
repository, read 2026-12-21): DROW3's JRDB recipe as validated here (`queue_jrdb_cutout.JRDB_RECIPE`) with what their
DR-SPAAM file changes -- the network, ten scans, a 17-beam attention window wrapped round the circle, batch 4 for 20
epochs, the rate held to epoch 5 -- on the same 14 training recordings as TAKHeLiPeD's JRDB row; the last weights scored
on test streaming, the published algorithm, every job under the memory guard and no time cap."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_drspaam_jrdb as q  # noqa: E402
from queue_jrdb_cutout import JRDB_RECIPE  # noqa: E402
from queue_phase4 import GATE  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}
#: What their DR-SPAAM JRDB file sets where their DROW3 JRDB file differs.
THEIRS = {"--detector": "drspaam", "--time-frame": "10", "--drspaam-window": "17", "--batch-size": "4", "--epochs": "20",
          "--lr-decay-from-epoch": "5"}


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def test_the_queue_runs_behind_the_full_suite_and_a_memory_guard_with_no_time_cap():
    """No hard stop and no time limit (owner, 2026-12-21: "Please don't put up any automatic stop caps"); the guard only
    stops a job that would run the host out of memory or disk."""
    validate(q.JOBS)
    assert q.GATE == GATE
    assert q.GUARD.hard_stop is None
    assert all(job.estimate_h is None for job in q.JOBS)


def test_the_training_is_drow3s_jrdb_recipe_with_what_dr_spaams_jrdb_file_changes():
    cli = JOBS[q.TRAINED].cli
    assert cli[0] == "train.py"
    for flag, value in THEIRS.items():
        assert _value(cli, flag) == value, flag
    assert "--panoramic" in cli
    # The cutout is the network's own, so DROW3's `--drow-cutout` goes; every other flag is the recipe as published.
    assert "--drow-cutout" not in cli
    for flag in ("--dataset", "--vote-radius", "--lr", "--min-lr", "--lr-schedule", "--dropout", "--patience",
                 "--weight-decay", "--vote-loss", "--vote-weight"):
        assert _value(cli, flag) == _value(JRDB_RECIPE, flag), flag
    assert {"--person-only", "--amsgrad", "--no-class-balance"} <= set(cli)


def test_the_training_streams_its_cutouts_and_survives_a_restart():
    """Ten scans make a JRDB cutout frame ~2.4 MB (1,091 x 10 x 56 float32): cached, train's frames would be ~43 GB."""
    job = JOBS[q.TRAINED]
    assert "--no-frame-cache" in job.cli and "--resumable" in job.cli
    assert "--time-budget-h" not in job.cli
    assert Path(_value(job.cli, "--out")) == q.WEIGHTS == job.outputs[0]


def test_the_last_weights_are_scored_on_test_streaming():
    job = JOBS[q.SCORED]
    assert job.needs == (q.TRAINED,)
    assert job.cli[0] == "evaluate.py"
    assert (_value(job.cli, "--dataset"), _value(job.cli, "--split"), _value(job.cli, "--eval-time-frame")) == ("jrdb", "test", "10")
    assert Path(_value(job.cli, "--drspaam")) == q.WEIGHTS and "--stream" in job.cli
    assert Path(_value(job.cli, "--out")) == job.outputs[0]


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    """`--help` last: argparse checks every option before it, so an unknown flag fails here, not in the queue."""
    job = JOBS[name]
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
