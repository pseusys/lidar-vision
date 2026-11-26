"""What `utils/queue_adaptation.py` runs: seven arms on each of four datasets' frozen seed-0 detectors -- the frozen one
through the same live path, and three adapting parts on two label arms -- with the place-unseen datasets first and
Sixth-Sense, whose detector trains the same night, last."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_adaptation as q  # noqa: E402


def _flag(job, name):
    return job.cli[job.cli.index(name) + 1]


class TestTheArms:
    def test_seven_arms_on_each_of_four_datasets(self):
        assert len(q.JOBS) == 28 and len({j.name for j in q.JOBS}) == 28
        for dataset in ("jrdb", "drow", "frog", "sixth-sense"):
            arms = {(_flag(j, "--adapt"), _flag(j, "--labels")) for j in q.JOBS if j.name.startswith(f"adapt_{dataset}_")}
            assert arms == {("none", "static")} | {(a, l) for a in ("stage2", "memory", "both") for l in ("static", "static+tracks")}

    def test_every_arm_of_a_dataset_reads_the_same_frozen_detector(self):
        for dataset, memory in q.DETECTORS.items():
            assert {_flag(j, "--memory") for j in q.JOBS if j.name.startswith(f"adapt_{dataset}_")} == {str(memory)}

    def test_sixth_sense_comes_last(self):
        assert all(j.name.startswith("adapt_sixth-sense_") for j in q.JOBS[-7:])
