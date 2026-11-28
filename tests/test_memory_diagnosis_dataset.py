"""`utils/memory_diagnosis.py --dataset`: the memory's coverage readings on any dataset, not FROG alone.

The association entries of `memory/rejected-ideas.md` reopen on a dataset where a live slot stops reaching people --
JRDB's 7.53 people a frame, DROW's 12.7 Hz -- and the readings that would show it ran on FROG only: the test split was
loaded as FROG's and the memory stepped over FROG's beam grid. Wiring tests, since a wrong grid still runs.
"""
import ast
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import memory_diagnosis  # noqa: E402


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name]


def test_every_memory_step_reads_the_dataset_s_beam_grid():
    tree = ast.parse(inspect.getsource(memory_diagnosis))
    calls = _calls(tree, "laser_angles")
    assert calls and all(len(c.args) == 2 for c in calls)


def test_both_readings_that_step_the_memory_take_the_dataset():
    for function in (memory_diagnosis.diagnose, memory_diagnosis.recovery):
        assert "spec" in inspect.signature(function).parameters


def test_the_test_split_is_loaded_as_the_dataset_s():
    tree = ast.parse(inspect.getsource(memory_diagnosis.main))
    loads = _calls(tree, "load_split")
    assert loads and all(len(c.args) == 6 for c in loads)
    packs = _calls(tree, "pack")
    assert packs and all(len(c.args) == 2 for c in packs)


def test_the_dataset_is_a_flag():
    assert '"--dataset"' in inspect.getsource(memory_diagnosis.main)
