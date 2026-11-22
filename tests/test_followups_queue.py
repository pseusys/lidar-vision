"""What `utils/queue_followups.py` runs: the whole detector on the stage-2 changes that topped their spread, and JRDB's
in-fold memory held to 45 epochs.

Each job is a run already on disk with one change, so these tests pin that its parsed command differs from that
reference in exactly the stage 2 it is trained on, or the one flag it names.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_followups as q  # noqa: E402
import queue_freeze as freeze  # noqa: E402
import queue_phase1 as phase1  # noqa: E402
import queue_phase2 as phase2  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
import queue_pre_phase3 as pre  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir", "stage2")


def job(name, jobs=None):
    return next(j for j in (q.JOBS if jobs is None else jobs) if j.name == name)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)}


def stage2_of(arm):
    p = parsed(arm.cli)["stage2"]
    return (p.parent.name, p.name)


class TestJrdbInFoldHeldLong:
    def test_the_adopted_in_fold_stage_3_with_only_the_minimum_epochs_added(self):
        arm, reference = job("jrdb_field_k5_enclose_long_stage3_s0"), job("jrdb_field_k5_enclose_stage3_s0", phase2.JOBS)
        assert differences(arm, reference) == {"min_epochs": 45.0}
        assert stage2_of(arm) == stage2_of(reference)

    def test_it_keeps_the_candidate_features(self):
        assert not parsed(job("jrdb_field_k5_enclose_long_stage3_s0").cli)["no_candidate_features"]


class TestDrowWholeDetector:
    REFERENCE = staticmethod(lambda: job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS))

    def test_each_stage_2_is_averaged_by_val_s_choice_on_drow(self):
        for run in ("drow_softmax_k5_enclose_roll30_s0", "drow_softmax_k5_transplant_s0"):
            assert job(f"{run}_val_chosen").cli == ("average_checkpoints.py", str(pre.CHECKPOINTS / run), "--dataset", "drow",
                                                    "--val-chosen")

    def test_each_stage_3_is_the_reference_on_its_own_val_chosen_stage_2(self):
        for run in ("drow_softmax_k5_enclose_roll30", "drow_softmax_k5_transplant"):
            arm = job(f"{run}_stage3_s0")
            assert differences(arm, self.REFERENCE()) == {}
            assert stage2_of(arm) == (f"{run}_s0", k5.VAL_CHOSEN)
            assert arm.needs == (f"{run}_s0_val_chosen",)


class TestFrogWholeDetector:
    def test_the_rolled_stage_2_gets_the_recipe_average(self):
        average = job("frog_soft_label_roll30_s0_avg")
        assert average.cli == ("average_checkpoints.py", str(pre.CHECKPOINTS / "frog_soft_label_roll30_s0"))
        assert average.outputs == (pre.CHECKPOINTS / "frog_soft_label_roll30_s0" / freeze.AVERAGED,)

    def test_its_stage_3_is_the_frozen_detector_s_on_the_rolled_average(self):
        arm = job("frog_soft_label_roll30_stage3_s0")
        assert differences(arm, freeze.stage3(0)) == {}
        assert stage2_of(arm) == ("frog_soft_label_roll30_s0", freeze.AVERAGED)
        assert arm.needs == ("frog_soft_label_roll30_s0_avg",)


def test_the_jrdb_control_runs_first_and_frog_s_long_job_last():
    names = [j.name for j in q.JOBS]
    assert names[0] == "jrdb_field_k5_enclose_long_stage3_s0" and names[-1] == "frog_soft_label_roll30_stage3_s0"


def test_every_job_declares_its_outputs_and_names_are_new():
    names = [j.name for j in q.JOBS]
    existing = {j.name for queue in (phase1, phase2, pre) for j in queue.JOBS}
    assert all(j.outputs for j in q.JOBS)
    assert len(names) == len(set(names)) and not set(names) & existing
