"""What `utils/queue_sixth_sense.py` runs: JRDB's frozen recipe on Sixth-Sense's camera crop, flag for flag, then the
readings on the crop and on the full circle.

The comparison the recipe rests on is JRDB's: a stage 2 or a memory that differed from JRDB's in anything but the
dataset, its range and the paths would put a second change inside the reading. The one other difference is circular
padding, which JRDB's full circle takes (owner, 2026-11-26) and the camera's 64-degree crop, an open arc, cannot.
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
    def test_each_stage_2_differs_from_jrdb_s_in_the_dataset_the_range_and_the_wrap_alone(self):
        for mine, theirs in zip(q.STAGE2, JRDB_JOBS):
            assert differences(mine, theirs) == {"dataset": "sixth-sense", "max_range_m": 10.0, "circular": False}

    def test_the_folds_are_by_index_as_jrdb_s(self):
        assert [parsed(j.cli)["fold"] for j in q.STAGE2] == [0, 0, 1]
        assert [parsed(j.cli)["folds"] for j in q.STAGE2] == [0, 2, 2]

    def test_the_memory_differs_from_jrdb_s_in_the_dataset_alone(self):
        assert differences(q.MEMORY, JRDB_MEMORY) == {"dataset": "sixth-sense"}
        assert parsed(q.MEMORY.cli)["min_epochs"] == 45.0 and parsed(q.MEMORY.cli)["slots"] == 64


class TestTheReadings:
    def test_the_test_is_scored_on_the_crop_and_the_circle_whole_and_by_stage_2_alone(self):
        seen = {(parsed(j.cli)["dataset"], "--memory" in j.cli, parsed(j.cli)["stage2"].name) for j in q.SCORES}
        best, wrapped = "step2_calibration.best.pth", "step2_calibration.best.circular.pth"
        assert seen == {("sixth-sense", True, best), ("sixth-sense", False, best), ("sixth-sense-circle", True, best),
                        ("sixth-sense-circle", False, best), ("sixth-sense-circle", True, wrapped), ("sixth-sense-circle", False, wrapped)}
        assert all(q.CALIBRATION.name in j.needs for j in q.SCORES)

    def test_the_circle_is_also_read_with_the_wrap_on_from_a_stamped_copy(self):
        assert q.STAMP.cli == ("stamp_circular.py", str(q.FULL / "step2_calibration.best.pth")) and q.STAMP.outputs == (q.WRAPPED,)
        wrapped = [j for j in q.SCORES if str(q.WRAPPED) in j.cli]
        assert len(wrapped) == 2 and all(q.STAMP.name in j.needs and "sixth-sense-circle" in j.cli for j in wrapped)

    def test_latency_runs_last_on_the_cpu_for_each_view(self):
        assert q.JOBS[-len(q.LATENCY):] == q.LATENCY
        assert all("--device" in j.cli and j.cli[j.cli.index("--device") + 1] == "cpu" for j in q.LATENCY)
        assert {j.cli[j.cli.index("--dataset") + 1] for j in q.LATENCY} == {"sixth-sense", "sixth-sense-circle"}


class TestTheConditionArm:
    """Sixth-Sense's test room is in its training set (`lab`, the day before), so by the plug-ins' condition -- test
    places unseen in training -- its stage 2 should not need the per-beam norm or the synthetic room. One seed of the
    frozen FROG stage 2 tests that, read by stage 2 alone on the crop and round the circle, plain and wrapped."""

    def test_the_arm_is_seed_0_s_stage_2_without_the_per_beam_norm_its_kernel_and_the_room(self):
        # The kernel's default is `None`, which builds the frozen network's 7.
        assert differences(q.CONDITION, q.STAGE2[0]) == {"norm": "scan", "kernel_size": None, "enclose": 0.0}

    def test_it_is_scored_by_stage_2_alone_on_the_crop_and_the_circle_plain_and_wrapped(self):
        alone = [j for j in q.CONDITION_SCORES if "--memory" not in j.cli]
        seen = {(parsed(j.cli)["dataset"], parsed(j.cli)["stage2"].name) for j in alone}
        assert seen == {("sixth-sense", "step2_calibration.best.pth"), ("sixth-sense-circle", "step2_calibration.best.pth"),
                        ("sixth-sense-circle", "step2_calibration.best.circular.pth")}
        assert q.CONDITION_STAMP.cli == ("stamp_circular.py", str(q.CONDITION.outputs[0].parent / "step2_calibration.best.pth"))

    def test_its_stage_2_readings_keep_the_files_already_written(self):
        assert q.CONDITION.outputs == (q.CHECKPOINTS / "sixth_sense_frozen_stage2_s0" / "step2_results.json",)
        names = {j.outputs[0].name for j in q.CONDITION_SCORES if "--memory" not in j.cli}
        assert names == {f"sixth_sense_condition_score_{v}_stage2.json" for v in ("crop", "circle", "circle_wrapped")}


class TestTheConditionArmEndToEnd:
    """The owner's call (2026-11-27): the frozen FROG stage 2 read as a whole detector before choosing Sixth-Sense's
    phase-4 recipe. Its fold networks and memory are seed 0's but for the three plug-ins."""

    def test_its_fold_networks_are_seed_0_s_without_the_plug_ins(self):
        assert len(q.CONDITION_STAGE2) == 3 and q.CONDITION_STAGE2[0] == q.CONDITION
        for mine, theirs in zip(q.CONDITION_STAGE2[1:], q.STAGE2[1:]):
            assert differences(mine, theirs) == {"norm": "scan", "kernel_size": None, "enclose": 0.0}

    def test_its_memory_is_seed_0_s_on_its_own_stage_2(self):
        assert differences(q.CONDITION_MEMORY, q.MEMORY) == {}
        assert parsed(q.CONDITION_MEMORY.cli)["stage2"].parent.name == "sixth_sense_frozen_stage2_s0"
        assert {f.parent.name for f in parsed(q.CONDITION_MEMORY.cli)["fold_stage2"]} ==             {"sixth_sense_frozen_stage2_fold0_s0", "sixth_sense_frozen_stage2_fold1_s0"}

    def test_it_is_calibrated_and_read_whole_on_the_crop_the_wrapped_circle_and_the_window(self):
        memory = str(q.memory_of(q.CONDITION_MEMORY.name))
        assert q.CONDITION_CALIBRATION.cli[q.CONDITION_CALIBRATION.cli.index("--memory") + 1] == memory
        whole = [j for j in q.CONDITION_SCORES if "--memory" in j.cli]
        assert {(parsed(j.cli)["dataset"], parsed(j.cli)["stage2"].name) for j in whole} ==             {("sixth-sense", "step2_calibration.best.pth"), ("sixth-sense-circle", "step2_calibration.best.circular.pth")}
        assert all(j.cli[j.cli.index("--memory") + 1] == memory and q.CONDITION_CALIBRATION.name in j.needs for j in whole)
        assert q.CONDITION_WINDOW.cli[q.CONDITION_WINDOW.cli.index("--memory") + 1] == memory
        assert q.CONDITION_WINDOW.outputs[0].name == "sixth_sense_condition_window_s0.json"

    def test_nothing_of_the_arm_shares_a_name_or_an_output_with_seed_0(self):
        arm = [*q.CONDITION_STAGE2, q.CONDITION_MEMORY, q.CONDITION_CALIBRATION, q.CONDITION_STAMP, *q.CONDITION_SCORES, q.CONDITION_WINDOW]
        mine = [*q.STAGE2, q.MEMORY, q.CALIBRATION, q.STAMP, *q.SCORES, q.WINDOW]
        assert not {j.name for j in arm} & {j.name for j in mine}
        assert not {o for j in arm for o in j.outputs} & {o for j in mine for o in j.outputs}
        assert all(j in q.JOBS for j in arm)

    def test_it_runs_before_the_latency_sweep(self):
        assert q.JOBS[-len(q.LATENCY):] == q.LATENCY and q.CONDITION in q.JOBS
