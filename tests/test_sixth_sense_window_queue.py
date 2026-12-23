"""The third parties retrained on Sixth-Sense the way TAKHeLiPeD's memory is trained (decided 2026-12-19): DROW3 and
DR-SPAAM on `train.py --dataset sixth-sense-window`, LFE on the circle with its loss in the window, each read on the test
recording's full circle exactly as the crop-trained ones were, and every job under the resource guard."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_upstream  # noqa: E402
import queue_drow_validation  # noqa: E402
import queue_drspaam_drow  # noqa: E402
import queue_sixth_sense_third_party as crop  # noqa: E402
import queue_sixth_sense_window as q  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}
TRAINED = {"drow3_sixth_sense_window": queue_drow_validation.DRSPAAM_RECIPE,
           "drspaam_sixth_sense_window": queue_drspaam_drow.RECIPE}
LFE = "lfe_sixth-sense-window"


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def test_the_queue_runs():
    validate(q.JOBS)


def test_each_network_trains_on_its_own_drow_recipe_on_the_window():
    for name, recipe in TRAINED.items():
        cli = JOBS[name].cli
        assert cli[0] == "train.py"
        assert _value(cli, "--dataset") == "sixth-sense-window" and _value(cli, "--frog-mode") == "official"
        theirs = list(cli[1:1 + len(recipe)])
        theirs[theirs.index("--dataset") + 1] = "drow"
        assert tuple(theirs) == recipe
        assert "--resumable" in cli and float(_value(cli, "--time-budget-h")) == q.GUARD.time_factor * JOBS[name].estimate_h


def test_dr_spaam_reads_ten_scans_uncached():
    cli = JOBS["drspaam_sixth_sense_window"].cli
    assert _value(cli, "--time-frame") == "10" and "--no-frame-cache" in cli


def test_every_reading_is_the_crop_trained_ones_on_the_new_weights():
    readings = {job.name: job for job in q.JOBS if job.cli[0] == "evaluate.py"}
    theirs = {job.name: job for job in crop.JOBS if job.cli[0] == "evaluate.py"}
    assert len(readings) == len(theirs) == 3
    for name, job in readings.items():
        (trained,) = job.needs
        twin = theirs[name.replace("_sixth_sense_window", "_sixth_sense")]
        swap = {str(crop.RUNS / f"{twin.needs[0]}.pth"): str(JOBS[trained].outputs[0]), str(twin.outputs[0]): str(job.outputs[0])}
        assert tuple(swap.get(v, v) for v in twin.cli) == job.cli


def test_its_files_are_not_the_crop_trained_ones():
    ours = {p for job in q.JOBS for p in job.outputs}
    assert ours.isdisjoint({p for job in crop.JOBS for p in job.outputs})


def test_lfe_trains_on_the_circle_with_its_window_and_is_tested_as_before():
    assert {name for name in JOBS if name.startswith("lfe_")} == {
        f"{LFE}_export", f"{LFE}_seg", f"{LFE}_ppn", *(f"{LFE}_{head}_{step}" for head in ("seg", "ppn")
                                                       for step in ("on_test", "test_scored"))}
    for head in ("seg", "ppn"):
        cli = JOBS[f"{LFE}_{head}"].cli
        at = cli.index("--scan")
        assert tuple(float(v) for v in cli[at + 1:at + 6]) == tuple(float(v) for v in lfe_upstream.SIXTH_SENSE_CIRCLE_SCAN)
        assert cli[cli.index("--window") + 1:cli.index("--window") + 3] == ("144", "66")
        assert "--window" not in JOBS[f"{LFE}_{head}_on_test"].cli


def test_every_job_has_an_estimate_and_nothing_runs_past_the_hard_stop():
    assert all(job.estimate_h is not None for job in q.JOBS)
    assert q.GUARD.hard_stop == datetime(2026, 12, 22, 20, 0)
