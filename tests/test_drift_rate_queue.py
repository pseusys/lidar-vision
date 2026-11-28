"""`utils/queue_drift_rate.py`: every drift reading made again under the rate-true perturbation.

What it must keep: new result names, so the old perturbation's files stay as the record of its defect and nothing
skips because an old file exists; the same memories, flags and drifts as the screen it re-reads; FROG every fifth
annotated frame, as FROG is scored; and heading drift only beside a translation drift, as every sweep here pairs them.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drift  # noqa: E402
import queue_drift_rate as q  # noqa: E402


def _flag(job, flag):
    return job.cli[job.cli.index(flag) + 1]


def test_no_result_reuses_an_old_name():
    old = {str(o) for j in queue_drift.JOBS for o in j.outputs}
    new = [str(o) for j in q.JOBS[2:] for o in j.outputs]
    assert len(new) == len(set(new)) == 27 and not old & set(new)


def test_the_screens_memories_are_re_read_at_the_same_drifts():
    for dataset in ("drow", "jrdb"):
        for arm in ("control", "trained"):
            jobs = [j for j in q.JOBS if j.name.startswith(f"{dataset}_{arm}_drift_rate_")]
            old = [j for j in queue_drift.JOBS if j.name.startswith(f"{dataset}_{arm}_drift_score_")]
            assert [_flag(j, "--eval-drift-m-per-s") for j in jobs] == [_flag(j, "--eval-drift-m-per-s") for j in old]
            assert [_flag(j, "--memory") for j in jobs] == [_flag(j, "--memory") for j in old]


def test_frog_is_read_every_fifth_frame_and_heading_only_beside_a_drift():
    frog = [j for j in q.JOBS if j.name.startswith("frog_control_drift_rate_")]
    assert len(frog) == 5 and all(_flag(j, "--test-strides") == "5" for j in frog)
    for job in frog:
        assert (_flag(job, "--eval-heading-deg-per-s") == "0") == (_flag(job, "--eval-drift-m-per-s") == "0")


def test_octobers_room_frame_memories_on_their_own_sweep():
    october = [j for j in q.JOBS if j.cli[0] == "slot_experiments.py"]
    assert [j.name for j in october] == ["a51_b0_short_s2_odometry_rate", "a51_s3_drift_s0_odometry_rate"]
    assert all(j.cli[1] == "odometry" and _flag(j, "--out").endswith("_odometry_rate.json") for j in october)


def test_a_trained_twin_waits_for_its_training_which_is_already_on_disk():
    trained = [j for j in q.JOBS if "_trained_drift_rate_" in j.name]
    assert trained and all(j.needs in ((q.DROW.name,), (q.JRDB.name,)) for j in trained)
