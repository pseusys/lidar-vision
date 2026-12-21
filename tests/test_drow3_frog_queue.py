"""DROW3 retrained on FROG the way the FROG authors trained it (owner, 2026-12-16: "Ideally, we should replicate the FROG
authors experiment"): DR-SPAAM's DROW recipe, which DROW3 at `T=1` was validated on here, with FROG for its data and
the FROG paper's 5 epochs at batch 8 (section 5.2.3), the learning rate decaying from 1e-3 to 1e-6 over them; the last
weights scored on FROG's test, every job under the memory guard and no time cap."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_drow3_frog as q  # noqa: E402
from queue_drow_validation import DRSPAAM_RECIPE  # noqa: E402
from queue_phase4 import GATE  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def test_the_queue_runs_behind_the_full_suite_and_a_memory_guard_with_no_time_cap():
    """No hard stop and no time limit (owner, 2026-12-21: "Please don't put up any automatic stop caps"); the guard only
    stops a job that would run the host out of memory or disk."""
    validate(q.JOBS)
    assert q.GATE == GATE
    assert q.GUARD.hard_stop is None
    assert all(job.estimate_h is None for job in q.JOBS)


def test_the_training_is_dr_spaams_drow3_recipe_on_frog_for_the_frog_papers_five_epochs():
    cli = JOBS[q.TRAINED].cli
    assert cli[0] == "train.py"
    assert _value(cli, "--dataset") == "frog" and _value(cli, "--epochs") == "5"
    # Everything else is the recipe as published: T=1, DR-SPAAM's 56-point cutout, batch 8, 1e-3 decayed to 1e-6 from
    # the first epoch, the last weights (no early stopping).
    for flag in ("--detector", "--time-frame", "--drow-cutout", "--vote-radius", "--batch-size", "--lr", "--min-lr",
                 "--lr-schedule", "--dropout", "--patience", "--weight-decay", "--vote-loss"):
        assert _value(cli, flag) == _value(DRSPAAM_RECIPE, flag), flag
    assert {"--person-only", "--amsgrad", "--no-class-balance"} <= set(cli)
    assert "--lr-decay-from-epoch" not in cli
    # FROG's official partition, every one of its 108,356 training frames: no stride, no subsample.
    assert "--frog-mode" not in cli or _value(cli, "--frog-mode") == "official"
    assert not {"--frame-stride", "--subsample"} & set(cli)


def test_the_training_streams_its_cutouts_and_survives_a_restart():
    """Cached, FROG's training cutouts would be ~17.5 GB on a host with 16; a stopped run resumes from its last epoch."""
    cli = JOBS[q.TRAINED].cli
    assert "--no-frame-cache" in cli and "--resumable" in cli
    job = JOBS[q.TRAINED]
    assert "--time-budget-h" not in cli
    assert Path(_value(cli, "--out")) == q.WEIGHTS == job.outputs[0]


def test_the_last_weights_are_scored_on_frogs_test():
    job = JOBS[q.SCORED]
    assert job.needs == (q.TRAINED,)
    assert job.cli[0] == "evaluate.py"
    assert (_value(job.cli, "--dataset"), _value(job.cli, "--split")) == ("frog", "test")
    assert Path(_value(job.cli, "--drow")) == q.WEIGHTS
    assert Path(_value(job.cli, "--out")) == job.outputs[0]


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    """`--help` last: argparse checks every option before it, so an unknown flag fails here, not in the queue."""
    job = JOBS[name]
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
