"""JRDB's knee-slice seed: every job is phase 4's JRDB seed 0 in everything but the partition and its own names, and its
memory is calibrated and scored as phase 4 reads JRDB's."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_jrdb_knee as q  # noqa: E402
import queue_phase4 as phase4  # noqa: E402
from run_queue import validate  # noqa: E402

PARTITION = ("--frog-mode", "knee-slice")


def _official(cli):
    """`cli` back on the official partition under phase 4's names."""
    i = cli.index("--frog-mode")
    assert cli[i:i + 2] == PARTITION
    return tuple(s.replace(q.NAME, phase4.JRDB_NAME) for s in cli[:i] + cli[i + 2:])


def test_the_queue_runs():
    validate(q.JOBS)


def test_each_training_job_is_phase_4s_seed_0_on_the_slice():
    jobs, memory = phase4.jrdb(0)
    reference = {job.name: job for job in (*jobs, memory)}
    trained = [job for job in q.JOBS if job.cli[1] in ("step2", "step3a")]
    assert len(trained) == len(reference) == 4
    for job in trained:
        twin = reference[job.name.replace(q.NAME, phase4.JRDB_NAME)]
        assert _official(job.cli) == twin.cli
        assert tuple(n.replace(q.NAME, phase4.JRDB_NAME) for n in job.needs) == twin.needs


def test_its_memory_is_calibrated_then_scored_as_phase_4_reads_jrdb():
    calibrated, scored = q.JOBS[-2:]
    memory = q.JOBS[-3]
    assert calibrated.needs == (memory.name,) and scored.needs == (calibrated.name,)
    assert calibrated.cli[0] == "calibrate_rescore.py" and "--write" in calibrated.cli
    assert scored.cli[:2] == ("train_takheliped.py", "score") and scored.cli[2:6] == ("--dataset", "jrdb", *PARTITION)
    assert scored.cli[scored.cli.index("--test-strides") + 1:][:2] == ("1", "5")
    for job in (calibrated, scored):
        assert job.cli[job.cli.index("--memory") + 1] == str(phase4.memory_of(memory.name))
