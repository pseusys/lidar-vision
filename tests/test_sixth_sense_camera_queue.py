"""`utils/queue_sixth_sense_camera.py`: the head camera's labels read, then adapted on; and the scan checker on Sixth-Sense.

What it must keep: the agreement and the scan check first, since they need no model; every adaptation arm on the
adopted Sixth-Sense memory, through the circle-wrapped stage 2 and on the full circle, so its frozen arm is the 67.94%;
the two configurations the JRDB check found to work on correct labels, each on the camera's labels and on the
window-cut annotation, their bound, beside the frozen detector and the full-circle annotation.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_sixth_sense_camera as q  # noqa: E402


def _flag(job, flag, default=None):
    return job.cli[job.cli.index(flag) + 1] if flag in job.cli else default


def test_the_readings_that_need_no_model_come_first():
    assert [j.cli[0] for j in q.JOBS[:2]] == ["sixth_sense_camera.py", "scan_anomalies.py"]
    assert _flag(q.JOBS[1], "--dataset") == "sixth-sense"


def test_every_arm_reads_the_full_circle_through_the_wrapped_stage_2():
    arms = [j for j in q.JOBS if j.cli[0] == "place_adaptation.py"]
    assert arms and all(_flag(j, "--dataset") == "sixth-sense-circle" for j in arms)
    assert all(_flag(j, "--stage2").endswith(".circular.pth") for j in arms)
    assert len({_flag(j, "--memory") for j in arms}) == 1


def test_the_arms():
    arms = {(_flag(j, "--adapt"), _flag(j, "--labels", "static"), _flag(j, "--optimizer", "adam"), _flag(j, "--lr", "0.0001"))
            for j in q.JOBS if j.cli[0] == "place_adaptation.py"}
    assert arms == {("none", "static", "adam", "0.0001"),
                    ("memory", "camera", "adam", "0.0001"), ("memory", "oracle-window", "adam", "0.0001"), ("memory", "oracle", "adam", "0.0001"),
                    ("stage2", "camera", "sgd", "0.01"), ("stage2", "oracle-window", "sgd", "0.01")}


def test_distinct_results_and_nothing_waits():
    outputs = [str(o) for j in q.JOBS for o in j.outputs]
    assert len(outputs) == len(set(outputs)) == len(q.JOBS) and all(not j.needs for j in q.JOBS)
