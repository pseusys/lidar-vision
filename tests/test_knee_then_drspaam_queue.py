"""The knee slice's queue and then DR-SPAAM's, in one detached chain: each queue its own run, in turn, the second whatever
the first returned."""
import sys
from pathlib import Path

UTILS = Path(__file__).parent.parent / "utils"
sys.path.insert(0, str(UTILS))

import queue_knee_then_drspaam as q  # noqa: E402


def _calls(codes):
    calls = []

    def call(cmd, cwd):
        calls.append((cmd, Path(cwd)))
        return codes[len(calls) - 1]

    return calls, call


def test_the_knee_slice_runs_first_and_both_queues_exist():
    assert q.QUEUES == ("queue_jrdb_knee.py", "queue_drspaam_drow.py")
    assert all((UTILS / queue).exists() for queue in q.QUEUES)


def test_dr_spaam_runs_even_when_the_knee_slice_failed():
    calls, call = _calls([1, 0])
    assert q.main(call=call) == 1
    assert [cmd[-1] for cmd, _ in calls] == list(q.QUEUES)
    assert all(cwd.resolve() == UTILS.resolve() and cmd[0] == sys.executable for cmd, cwd in calls)


def test_the_chain_succeeds_when_both_queues_do():
    _, call = _calls([0, 0])
    assert q.main(call=call) == 0
