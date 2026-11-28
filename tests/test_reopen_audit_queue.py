"""`utils/queue_reopen_audit.py`: the reopen-condition readings and the error sources by range, no training.

What it must keep: every dataset read through the stage 2 its whole-detector band reading used, so the candidates are
those numbers' own (and their caches are reused); the memory's coverage at the adopted 64 slots; the error sources at
the owner's bands -- under 1 m, 1-3 m, beyond 3 m, with 10 m split off; and distinct results, none of them an old one.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_near_range  # noqa: E402
import queue_reopen_audit as q  # noqa: E402


def _flag(job, flag):
    return job.cli[job.cli.index(flag) + 1]


def _values(job, flag):
    i = job.cli.index(flag) + 1
    out = []
    while i < len(job.cli) and not str(job.cli[i]).startswith("--"):
        out.append(str(job.cli[i]))
        i += 1
    return out


def test_every_dataset_is_audited_through_its_band_reading_s_stage_2():
    whole = {j.name.removeprefix("near_range_").removesuffix("_whole"): j for j in queue_near_range.DIAGNOSIS if j.name.endswith("_whole")}
    audits = {j.name.removeprefix("reopen_audit_"): j for j in q.JOBS if j.name.startswith("reopen_audit_")}
    assert set(audits) == set(whole) == {"frog", "drow", "jrdb", "sixth_sense"}
    for name, job in audits.items():
        assert _flag(job, "--stage2") == _flag(whole[name], "--stage2")


def test_the_memory_s_coverage_at_the_adopted_slots_on_the_crowded_and_the_slow_datasets():
    rules = [j for j in q.JOBS if "--slot-rules" in j.cli]
    recovery = [j for j in q.JOBS if "--recovery" in j.cli]
    assert sorted(_flag(j, "--dataset") for j in rules) == ["drow", "frog", "jrdb"]
    assert all(_flag(j, "--slots") == "64" for j in rules)
    assert sorted(_flag(j, "--dataset") for j in recovery) == ["drow", "frog", "jrdb"]


def test_the_error_sources_at_the_owner_s_bands():
    sources = [j for j in q.JOBS if j.name.startswith("error_sources_")]
    assert len(sources) == 6
    for job in sources:
        flag = "--eval-range-edges" if job.cli[0] == "train_takheliped.py" else "--edges"
        assert _values(job, flag) == ["1", "3", "10"]


def test_distinct_results_and_nothing_waits():
    outputs = [str(o) for j in q.JOBS for o in j.outputs]
    assert len(outputs) == len(set(outputs)) == len(q.JOBS)
    assert all(not j.needs for j in q.JOBS)
