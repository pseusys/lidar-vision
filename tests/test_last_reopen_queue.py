"""`utils/queue_last_reopen_checks.py`: the last three reopen checks, no training.

What it must keep: Sixth-Sense read through its adopted circle-wrapped stage 2 and memory, so the numbers sit beside the
67.94% headline; the one-sided scan and the raw one read the same way, stage 2 alone and whole, at the same bands; the
probe on the two decoders and their union alone; and JRDB's persistence filters on the adopted 77.32% memory.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_last_reopen_checks as q  # noqa: E402
import queue_near_range  # noqa: E402


def _flag(job, flag):
    return job.cli[job.cli.index(flag) + 1] if flag in job.cli else None


def _values(job, flag):
    i = job.cli.index(flag) + 1
    out = []
    while i < len(job.cli) and not str(job.cli[i]).startswith("--"):
        out.append(str(job.cli[i]))
        i += 1
    return out


def _whole(name):
    return next(j for j in queue_near_range.DIAGNOSIS if j.name == f"near_range_{name}_whole")


def test_sixth_sense_is_read_through_its_adopted_detector():
    adopted = _whole("sixth_sense")
    for job in q.JOBS:
        if "sixth" in job.name:
            assert _flag(job, "--stage2") == _flag(adopted, "--stage2")
            if "--memory" in job.cli:
                assert _flag(job, "--memory") == _flag(adopted, "--memory")


def test_the_one_sided_scan_and_the_raw_one_are_read_alike():
    one = {j.name.removeprefix("one_sided_"): j for j in q.JOBS if j.name.startswith("one_sided_")}
    raw = {j.name.removeprefix("raw_"): j for j in q.JOBS if j.name.startswith("raw_")}
    assert set(one) == set(raw) == {"sixth_sense_stage2", "sixth_sense_whole"}
    for name in one:
        assert _flag(one[name], "--dataset") == "sixth-sense-circle-one-sided" and _flag(raw[name], "--dataset") == "sixth-sense-circle"
        assert _values(one[name], "--eval-range-edges") == _values(raw[name], "--eval-range-edges") == ["1", "3", "10"]
        assert ("--memory" in one[name].cli) == ("--memory" in raw[name].cli) == name.endswith("whole")


def test_the_probe_decodes_the_two_decoders_and_their_union():
    probe = next(j for j in q.JOBS if j.cli[0] == "stage2_probe.py")
    assert _flag(probe, "--dataset") == "sixth-sense-circle" and _values(probe, "--decoders") == ["vote-grid", "nms-mean", "union"]


def test_jrdbs_filters_read_the_adopted_memory():
    adopted, job = _whole("jrdb"), next(j for j in q.JOBS if j.cli[0] == "persistence_jrdb.py")
    assert _flag(job, "--stage2") == _flag(adopted, "--stage2") and _flag(job, "--memory") == _flag(adopted, "--memory")


def test_distinct_results_and_nothing_waits():
    outputs = [str(o) for j in q.JOBS for o in j.outputs]
    assert len(outputs) == len(set(outputs)) == len(q.JOBS) == 6 and all(not j.needs for j in q.JOBS)
