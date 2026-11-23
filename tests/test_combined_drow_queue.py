"""What `utils/queue_combined_drow.py` runs: DROW's three stage-2 levers in one stage 2, end to end.

The transplant, beam roll and the densified bursts each topped DROW's stage-2 spread alone; this queue puts all three
in one stage 2 and reads it under the featureless out-of-fold memory (the owner's choice, 2026-11-23) and under the
in-fold memory the single-lever runs were read with. These tests pin that each command differs from the adopted DROW
run's in exactly those levers, plus the fold or memory flags each job names.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as q  # noqa: E402
import queue_followups as followups  # noqa: E402
import queue_phase1 as phase1  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
import queue_pre_phase3 as pre  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir", "stage2", "fold_stage2")
LEVERS = {"enclose": 0.0, "transplant": 0.5, "roll_deg": 30.0, "frog_mode": "official-densified"}


def job(name, jobs=None):
    return next(j for j in (q.JOBS if jobs is None else jobs) if j.name == name)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)}


class TestTheCombinedStage2:
    def test_the_adopted_stage_2_with_all_three_levers(self):
        assert differences(job(q.COMBINED.name), job("drow_softmax_k5_enclose_s0", phase1.JOBS)) == LEVERS

    def test_the_two_day_folds_are_the_combined_command_split_by_day(self):
        for k, run in enumerate(q.FOLDS):
            arm = job(run.name)
            assert differences(arm, job(q.COMBINED.name)).keys() <= {"fold", "folds", "fold_by"}
            assert (parsed(arm.cli)["fold"], parsed(arm.cli)["folds"], parsed(arm.cli)["fold_by"]) == (k, 2, "day")

    def test_each_is_averaged_by_val_s_choice_on_the_densified_partition(self):
        for run in (q.COMBINED, *q.FOLDS):
            assert job(f"{run.name}_val_chosen").cli == ("average_checkpoints.py", str(run), "--dataset", "drow",
                                                         "--frog-mode", "official-densified", "--val-chosen")


class TestTheWholeDetector:
    REFERENCE = staticmethod(lambda: job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS))

    def test_the_featureless_out_of_fold_memory_on_the_full_combined_stage_2(self):
        arm = job(q.OUT_OF_FOLD)
        assert differences(arm, self.REFERENCE()) == {"no_candidate_features": True, "frog_mode": "official-densified"}
        p = parsed(arm.cli)
        assert (p["stage2"].parent.name, p["stage2"].name) == (q.COMBINED.name, k5.VAL_CHOSEN)
        assert [f.parent.name for f in p["fold_stage2"]] == [run.name for run in q.FOLDS]
        assert set(arm.needs) == {f"{run.name}_val_chosen" for run in (q.COMBINED, *q.FOLDS)}

    def test_the_in_fold_memory_as_the_single_lever_runs_were_read(self):
        arm = job(q.IN_FOLD)
        assert differences(arm, self.REFERENCE()) == {"frog_mode": "official-densified"}
        assert arm.needs == (f"{q.COMBINED.name}_val_chosen",)


def test_the_owner_s_arm_runs_before_the_in_fold_one():
    names = [j.name for j in q.JOBS]
    assert names.index(q.OUT_OF_FOLD) < names.index(q.IN_FOLD) == len(names) - 1


def test_every_job_declares_its_outputs_and_names_are_new():
    names = [j.name for j in q.JOBS]
    existing = {j.name for queue in (phase1, pre, followups) for j in queue.JOBS}
    assert all(j.outputs for j in q.JOBS)
    assert len(names) == len(set(names)) and not set(names) & existing
