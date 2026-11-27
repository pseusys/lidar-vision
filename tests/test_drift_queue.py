"""What `utils/queue_drift.py` runs: DROW's and JRDB's adopted memories retrained on drifting odometry, and both memories
of each dataset scored across a sweep of test drift.

The screen compares one change: a drift-trained memory whose command differed from its control in anything but the two
drift flags and its own directory would put a second change inside the reading. The sweep is
`slot_experiments.py odometry`'s, read through `train_takheliped.py score` so it reaches any dataset.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drift as q  # noqa: E402
from queue_drow_full_recipe import JOBS as DROW_CONTROL  # noqa: E402
from queue_slots64 import JRDB as JRDB_CONTROL  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

PATHS = {"out_dir", "stage2", "fold_stage2"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in PATHS and a[k] != b.get(k)}


class TestTheDriftTrainedMemories:
    def test_each_differs_from_its_control_in_the_drift_alone(self):
        for arm, control in ((q.DROW, DROW_CONTROL[0]), (q.JRDB, JRDB_CONTROL)):
            assert differences(arm, control) == {"train_drift_m_per_s": 0.05, "train_heading_deg_per_s": 2.0}

    def test_each_reads_its_control_s_stage_2s(self):
        for arm, control in ((q.DROW, DROW_CONTROL[0]), (q.JRDB, JRDB_CONTROL)):
            a, b = parsed(arm.cli), parsed(control.cli)
            assert a["stage2"] == b["stage2"] and a["fold_stage2"] == b["fold_stage2"]

    def test_each_writes_its_own_directory(self):
        for arm, control in ((q.DROW, DROW_CONTROL[0]), (q.JRDB, JRDB_CONTROL)):
            assert parsed(arm.cli)["out_dir"] != parsed(control.cli)["out_dir"]
            assert arm.outputs == (parsed(arm.cli)["out_dir"] / "step3a_results.json",)
            assert arm.name.endswith("_drift_stage3_s0")


class TestTheSweep:
    def test_both_memories_of_each_dataset_at_every_drift(self):
        cells = {(job.name.split("_drift_score_")[0], job.cli[job.cli.index("--eval-drift-m-per-s") + 1]) for job in q.SCORES}
        assert len(cells) == len(q.SCORES) == 2 * 2 * len(q.DRIFTS_M_PER_S)
        assert {d for _, d in cells} == {f"{d:g}" for d in q.DRIFTS_M_PER_S} and 0.0 in q.DRIFTS_M_PER_S

    def test_heading_drifts_only_beside_a_drift(self):
        for job in q.SCORES:
            args = parsed(job.cli)
            assert args["eval_heading_deg_per_s"] == (q.HEADING_DEG_PER_S if args["eval_drift_m_per_s"] else 0.0)

    def test_every_annotated_frame_on_the_dataset_the_memory_trained_on(self):
        for job in q.SCORES:
            args = parsed(job.cli)
            assert args["test_strides"] == [1]
            assert args["dataset"] == ("drow" if job.name.startswith("drow") else "jrdb")
            if args["dataset"] == "drow":
                assert args["frog_mode"] == "official-densified"

    def test_a_drift_trained_memory_waits_for_its_training_and_a_control_for_nothing(self):
        for job in q.SCORES:
            trained = "_drift_stage3_s0" in str(parsed(job.cli)["memory"])
            assert job.needs == ((q.DROW.name,) if job.name.startswith("drow") else (q.JRDB.name,)) if trained else job.needs == ()

    def test_every_score_writes_its_own_file(self):
        outs = [job.outputs[0] for job in q.SCORES]
        assert len(set(outs)) == len(outs)
        assert all(parsed(job.cli)["out"] == job.outputs[0] for job in q.SCORES)


def test_the_queue_is_the_two_memories_then_the_sweep():
    assert q.JOBS == [q.DROW, q.JRDB, *q.SCORES]
    assert len({job.name for job in q.JOBS}) == len(q.JOBS)
