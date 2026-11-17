"""A queue launcher holds its imports for the whole chain, so it must not import torch.

The launcher only needs run names and paths; importing them through a reading script pulled torch in and held about
3.2 GB of commit for days beside the training runs (`memory/gotchas.md`). Each queue is imported in a fresh interpreter,
because `sys.modules` in this one already holds torch from the other tests.
"""

import subprocess
import sys
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
QUEUES = sorted(p.stem for p in UTILS.glob("queue_*.py"))


@pytest.mark.parametrize("queue", QUEUES)
def test_a_queue_launcher_does_not_import_torch(queue):
    probe = f"import sys; sys.path.insert(0, {str(UTILS)!r}); import {queue}; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=UTILS, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False", f"{queue} imports torch"


def test_the_run_tables_have_one_home():
    """The readings read the same tables the queues train, not copies of them."""
    sys.path.insert(0, str(UTILS))
    import drow_locality_property
    import run_tables
    for name in ("FREEZE_RUNS", "DROW_STAGE3_RUNS", "HEAD_RUNS", "FIELD_RUNS", "AVERAGING_RUNS", "OURS"):
        assert getattr(drow_locality_property, name) is getattr(run_tables, name)
