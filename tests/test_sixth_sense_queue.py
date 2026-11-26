"""What `utils/queue_sixth_sense.py` runs: JRDB's frozen recipe on Sixth-Sense's camera crop, flag for flag, then the
readings on the crop and on the full circle.

The comparison the recipe rests on is JRDB's: a stage 2 or a memory that differed from JRDB's in anything but the
dataset, its range and the paths would put a second change inside the reading.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as phase4  # noqa: E402
import queue_sixth_sense as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

PATHS = {"out_dir", "stage2", "fold_stage2"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in PATHS and a[k] != b.get(k)}


JRDB_JOBS, JRDB_MEMORY = phase4.jrdb(0)


class TestTheRecipeIsJrdbs:
    def test_each_stage_2_differs_from_jrdb_s_in_the_dataset_and_the_range_alone(self):
        for mine, theirs in zip(q.STAGE2, JRDB_JOBS):
            assert differences(mine, theirs) == {"dataset": "sixth-sense", "max_range_m": 10.0}

    def test_the_folds_are_by_index_as_jrdb_s(self):
        assert [parsed(j.cli)["fold"] for j in q.STAGE2] == [0, 0, 1]
        assert [parsed(j.cli)["folds"] for j in q.STAGE2] == [0, 2, 2]

    def test_the_memory_differs_from_jrdb_s_in_the_dataset_alone(self):
        assert differences(q.MEMORY, JRDB_MEMORY) == {"dataset": "sixth-sense"}
        assert parsed(q.MEMORY.cli)["min_epochs"] == 45.0 and parsed(q.MEMORY.cli)["slots"] == 64


class TestTheReadings:
    def test_the_test_is_scored_on_the_crop_and_the_circle_whole_and_by_stage_2_alone(self):
        seen = {(parsed(j.cli)["dataset"], "--memory" in j.cli) for j in q.SCORES}
        assert seen == {("sixth-sense", True), ("sixth-sense", False), ("sixth-sense-circle", True), ("sixth-sense-circle", False)}
        assert all(j.needs == (q.CALIBRATION.name,) for j in q.SCORES)

    def test_latency_runs_last_on_the_cpu_for_each_view(self):
        assert q.JOBS[-len(q.LATENCY):] == q.LATENCY
        assert all("--device" in j.cli and j.cli[j.cli.index("--device") + 1] == "cpu" for j in q.LATENCY)
        assert {j.cli[j.cli.index("--dataset") + 1] for j in q.LATENCY} == {"sixth-sense", "sixth-sense-circle"}
