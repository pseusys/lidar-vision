"""DROW3, DR-SPAAM and LFE on Sixth-Sense's queue: each network on the recipe its repository gives it for DROW, trained
on the official partition's camera crop -- LFE's widened to 66 rays -- its weights read on the test recording's full
circle with the stalled laser's rows unscored -- the way TAKHeLiPeD's Sixth-Sense row is read -- and every job under the
resource guard."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_upstream  # noqa: E402
import queue_drow_validation  # noqa: E402
import queue_drspaam_drow  # noqa: E402
import queue_sixth_sense_third_party as q  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}
TRAINED = {"drow3_sixth_sense": queue_drow_validation.DRSPAAM_RECIPE, "drspaam_sixth_sense": queue_drspaam_drow.RECIPE}


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def test_the_queue_runs():
    validate(q.JOBS)


def test_each_network_trains_on_its_own_drow_recipe_with_only_the_data_changed():
    for name, recipe in TRAINED.items():
        cli = JOBS[name].cli
        assert cli[0] == "train.py"
        assert _value(cli, "--dataset") == "sixth-sense" and _value(cli, "--frog-mode") == "official"
        theirs = list(cli[1:1 + len(recipe)])
        theirs[theirs.index("--dataset") + 1] = "drow"
        assert tuple(theirs) == recipe
        assert _value(cli, "--out") == str(JOBS[name].outputs[0])


def test_dr_spaam_reads_ten_scans_uncached():
    cli = JOBS["drspaam_sixth_sense"].cli
    assert _value(cli, "--detector") == "drspaam" and _value(cli, "--time-frame") == "10"
    assert "--no-frame-cache" in cli


def test_a_run_stops_itself_after_its_first_epoch_before_the_guard_would_stop_it():
    """train.py's budget, read after the first epoch with the run's state kept, is the guard's own limit for the job."""
    for name in TRAINED:
        job = JOBS[name]
        assert "--resumable" in job.cli
        assert float(_value(job.cli, "--time-budget-h")) == q.GUARD.time_factor * job.estimate_h


def test_every_reading_is_the_full_circle_with_the_stalled_rows_unscored():
    readings = [job for job in q.JOBS if job.cli[0] == "evaluate.py"]
    assert len(readings) == 3
    for job in readings:
        (trained,) = job.needs
        cli = job.cli
        assert _value(cli, "--dataset") == "sixth-sense-circle" and _value(cli, "--split") == "test"
        assert _value(cli, "--frog-mode") == "official-stall-unscored"
        assert str(JOBS[trained].outputs[0]) in cli
        assert _value(cli, "--out") == str(job.outputs[0]) and "--no-bench" in cli


def test_dr_spaam_is_read_windowed_and_streaming_at_its_ten_scans():
    forms = {name: job for name, job in JOBS.items() if job.needs == ("drspaam_sixth_sense",)}
    assert len(forms) == 2
    assert all(_value(job.cli, "--eval-time-frame") == "10" for job in forms.values())
    assert sorted("--stream" in job.cli for job in forms.values()) == [False, True]


LFE = "lfe_sixth-sense"


def _settings(job):
    cli = job.cli
    return dict(item.split("=", 1) for item in cli[cli.index("--set") + 1:cli.index("--collect")])


def _scan(job):
    at = job.cli.index("--scan")
    return tuple(float(v) for v in job.cli[at + 1:at + 6])


def test_lfe_is_written_trained_on_the_crop_and_read_on_test_alone():
    assert {name for name in JOBS if name.startswith("lfe_")} == {
        f"{LFE}_export", f"{LFE}_seg", f"{LFE}_ppn", *(f"{LFE}_{head}_{step}" for head in ("seg", "ppn")
                                                       for step in ("on_test", "test_scored"))}
    export = JOBS[f"{LFE}_export"]
    assert _value(export.cli, "--dataset") == "sixth-sense"
    assert {p.name for p in export.outputs} == {"sixth-sense_train_val.h5", "sixth-sense_train.h5", "sixth-sense_test.h5"}


def test_lfe_trains_on_the_66_ray_crop_and_its_test_scripts_read_the_circle():
    """Their loader is given the crop's 66 rays for training and the circle's 360 for testing; the network reads either."""
    for head in ("seg", "ppn"):
        trained, tested = JOBS[f"{LFE}_{head}"], JOBS[f"{LFE}_{head}_on_test"]
        assert _scan(trained) == tuple(float(v) for v in lfe_upstream.SIXTH_SENSE_CROP_SCAN)
        assert _settings(trained)["DATASET_FILE"] == str(lfe_upstream.SIXTH_SENSE_DATA / "sixth-sense_train_val.h5")
        assert _scan(tested) == tuple(float(v) for v in lfe_upstream.SIXTH_SENSE_CIRCLE_SCAN)
        assert _settings(tested)["DATASET_FILE"] == str(lfe_upstream.SIXTH_SENSE_DATA / "sixth-sense_test.h5")


def test_lfe_ppn_learns_on_the_segmentation_heads_backbone():
    seg, ppn = JOBS[f"{LFE}_seg"], JOBS[f"{LFE}_ppn"]
    assert lfe_upstream.UPSTREAM / _settings(ppn)["BACKBONE_MODEL"] == seg.outputs[0] and ppn.needs == (seg.name,)


def test_each_lfe_head_is_scored_on_sixth_senses_test():
    for head in ("seg", "ppn"):
        tested, scored = JOBS[f"{LFE}_{head}_on_test"], JOBS[f"{LFE}_{head}_test_scored"]
        assert _value(scored.cli, "--dataset") == "sixth-sense" and _value(scored.cli, "--split") == "test"
        assert str(tested.outputs[0]) in scored.cli and scored.needs == (tested.name,)


def test_every_job_has_an_estimate_and_nothing_runs_past_the_hard_stop():
    assert all(job.estimate_h is not None for job in q.JOBS)
    assert q.GUARD.hard_stop == datetime(2026, 12, 22, 20, 0)


def test_every_command_gets_through_its_own_parser():
    """Each job's command with `--help` appended, so the script's own parser checks every flag's value before it."""
    utils = Path(__file__).parent.parent / "utils"
    for job in q.JOBS:
        run = subprocess.run([sys.executable, *job.cli, "--help"], cwd=utils, capture_output=True, text=True)
        assert run.returncode == 0, (job.name, run.stderr[-2000:])
