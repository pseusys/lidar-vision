"""`utils/queue_flicker.py`: the flicker-against-gain check on Sixth-Sense's adopted detector, its headline read."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_flicker as q  # noqa: E402
import queue_near_range  # noqa: E402


def test_it_reads_the_adopted_detector_on_its_wrapped_circle():
    adopted = next(j for j in queue_near_range.DIAGNOSIS if j.name == "near_range_sixth_sense_whole")
    (job,) = q.JOBS
    flag = lambda j, f: j.cli[j.cli.index(f) + 1]  # noqa: E731
    assert job.cli[0] == "sixth_sense_flicker.py"
    assert flag(job, "--stage2") == flag(adopted, "--stage2") and flag(job, "--memory") == flag(adopted, "--memory")
