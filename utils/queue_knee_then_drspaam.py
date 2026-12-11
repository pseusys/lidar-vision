"""JRDB's knee slice, then DR-SPAAM retrained on DROW: two queues run one after the other in one detached chain.

Joining their jobs into one list would not order them: the runner takes every job whose dependencies are met, in
declaration order, so DR-SPAAM's training, which needs nothing, would run straight after the knee slice's first job.
Here each queue is its own run, gate included, and the second starts when the first ends, whatever its outcome: the
knee slice is dropped rather than forced if it goes wrong, and DR-SPAAM's retrain does not depend on it.

Run from utils/, detached as memory/long-running-tasks.md says:

    .venv/Scripts/python.exe queue_knee_then_drspaam.py
"""

import subprocess
import sys
from pathlib import Path
from typing import Callable, Sequence

QUEUES = ("queue_jrdb_knee.py", "queue_drspaam_drow.py")
UTILS = Path(__file__).resolve().parent


def main(queues: Sequence[str] = QUEUES, call: Callable[..., int] = subprocess.call) -> int:
    """Run each queue in turn in its own interpreter; nonzero if any of them did not finish."""
    codes = [call([sys.executable, "-u", queue], cwd=str(UTILS)) for queue in queues]
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
