"""What `utils/queue_out_of_fold.py` runs: each job its in-fold reference's command plus the fold flags alone.

The readings are lifts over a reference -- JRDB's `jrdb_field_k5_enclose_stage3_s0`, DROW's
`drow_softmax_k5_enclose_stage3_s0`, FROG's `a71_freeze_s0` -- so each fold job must be that run's recipe flag for flag.
"""
import subprocess
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_freeze as freeze  # noqa: E402
import queue_jrdb as jrdb  # noqa: E402
import queue_out_of_fold as q  # noqa: E402
import queue_phase1 as phase1  # noqa: E402
import queue_phase2 as phase2  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir", "stage2", "fold_stage2", "out", "memory")


def job(name, jobs=None):
    return next(j for j in (q.JOBS if jobs is None else jobs) if j.name == name)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)}


def fold_stage2(arm):
    return [(p.parent.name, p.name) for p in parsed(arm.cli)["fold_stage2"]]


class TestFeatureless:
    def test_the_out_of_fold_memory_is_jrdb_s_baseline_stage_3_without_features_on_both_folds(self):
        arm = job("jrdb_field_k5_enclose_oof_nofeat_stage3_s0")
        assert differences(arm, job("jrdb_field_k5_enclose_stage3_s0", phase2.JOBS)) == {"no_candidate_features": True}
        assert fold_stage2(arm) == [(run.name, jrdb.BEST) for run in phase2.FOLD_RUNS]

    def test_it_is_tested_on_the_full_stage_2(self):
        arm = parsed(job("jrdb_field_k5_enclose_oof_nofeat_stage3_s0").cli)
        assert (arm["stage2"].parent.name, arm["stage2"].name) == ("jrdb_field_k5_enclose_s0", jrdb.BEST)

    def test_its_control_is_the_same_memory_on_in_fold_candidates(self):
        control = job("jrdb_field_k5_enclose_nofeat_stage3_s0")
        assert differences(control, job("jrdb_field_k5_enclose_stage3_s0", phase2.JOBS)) == {"no_candidate_features": True}
        assert parsed(control.cli)["fold_stage2"] is None


class TestHoldOut:
    def test_the_four_stage_2s_are_the_augmented_arm_each_holding_one_fold_out(self):
        for k, run in enumerate(q.HOLD_OUT):
            arm = parsed(job(run.name).cli)
            assert differences(job(run.name), job("jrdb_field_k5_enclose_s0", phase2.JOBS)).keys() <= {"fold", "folds", "hold_out"}
            assert (arm["fold"], arm["folds"], arm["hold_out"], arm["fold_by"]) == (k, 4, True, "index")

    def test_stage_3_takes_all_four_in_fold_order_and_is_tested_on_fold_0(self):
        stage3 = job(q.HOLD_OUT_STAGE3)
        assert fold_stage2(stage3) == [(run.name, jrdb.BEST) for run in q.HOLD_OUT]
        assert parsed(stage3.cli)["stage2"].parent.name == q.HOLD_OUT[0].name
        assert stage3.needs == tuple(run.name for run in q.HOLD_OUT)

    def test_its_test_is_read_again_on_the_other_three(self):
        for k in range(1, 4):
            score = job(f"oof_jrdb_holdout{k}_test_s0")
            args = parsed(score.cli)
            assert args.get("dataset") == "jrdb" and args["stage2"].parent.name == q.HOLD_OUT[k].name and score.needs == (q.HOLD_OUT_STAGE3,)


class TestDrow:
    def test_the_fold_stage_2s_are_the_softmax_half_enclosed_run_folded_by_day(self):
        for k, run in enumerate(q.DROW_FOLDS):
            arm = parsed(job(run.name).cli)
            assert differences(job(run.name), job("drow_softmax_k5_enclose_s0", phase1.JOBS)).keys() <= {"fold", "folds", "fold_by"}
            assert (arm["fold"], arm["folds"], arm["fold_by"], arm["hold_out"]) == (k, 2, "day", False)

    def test_each_is_averaged_by_val_s_choice_as_the_reference_was(self):
        for run in q.DROW_FOLDS:
            average = job(f"{run.name}_val_chosen")
            assert average.cli == ("average_checkpoints.py", str(run), "--dataset", "drow", "--val-chosen") and average.needs == (run.name,)

    def test_stage_3_is_the_reference_s_on_both_val_chosen_folds(self):
        stage3 = job(q.DROW_STAGE3)
        assert differences(stage3, job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS)) == {}
        assert fold_stage2(stage3) == [(run.name, k5.VAL_CHOSEN) for run in q.DROW_FOLDS]
        assert parsed(stage3.cli)["stage2"].parent.name == q.DROW_FOLDS[0].name


class TestFrog:
    def test_the_fold_stage_2s_are_the_frozen_recipe_folded_by_recording(self):
        reference = freeze.stage2(0)[0]
        for k, run in enumerate(q.FROG_FOLDS):
            arm = parsed(job(run.name).cli)
            assert differences(job(run.name), reference).keys() <= {"fold", "folds", "fold_by"}
            assert (arm["fold"], arm["folds"], arm["fold_by"]) == (k, 2, "recording")

    def test_each_takes_the_recipe_average_as_the_reference_did(self):
        for run in q.FROG_FOLDS:
            assert job(f"{run.name}_avg").cli == ("average_checkpoints.py", str(run))

    def test_stage_3_is_the_frozen_one_on_both_averaged_folds(self):
        stage3 = job(q.FROG_STAGE3)
        assert differences(stage3, freeze.stage3(0)) == {}
        assert fold_stage2(stage3) == [(run.name, q.AVERAGED) for run in q.FROG_FOLDS]

    def test_its_second_reading_is_at_the_headline_stride_too(self):
        assert parsed(job("oof_frog_rec1_test_s0").cli)["test_strides"] == [1, 5]


def test_every_job_declares_the_file_it_writes_last():
    for j in q.JOBS:
        assert j.outputs, j.name


def test_the_launcher_imports_no_torch():
    probe = f"import sys; sys.path.insert(0, {str(UTILS)!r}); import queue_out_of_fold; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=UTILS, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr


class TestHoldOutRerun:
    """Item 141's stage 3 stopped at its first epoch on JRDB's weak val (2026-11-19); the rerun trains past it."""

    def test_it_is_the_hold_out_stage_3_held_to_45_epochs(self):
        rerun = job(q.HOLD_OUT_LONG_STAGE3)
        assert differences(rerun, job(q.HOLD_OUT_STAGE3)) == {"min_epochs": 45.0}
        assert fold_stage2(rerun) == fold_stage2(job(q.HOLD_OUT_STAGE3))
        assert rerun.needs == job(q.HOLD_OUT_STAGE3).needs

    def test_it_writes_its_own_run_so_the_first_is_kept(self):
        assert parsed(job(q.HOLD_OUT_LONG_STAGE3).cli)["out_dir"].name == q.HOLD_OUT_LONG_STAGE3 != q.HOLD_OUT_STAGE3

    def test_its_test_is_read_again_on_the_other_three_folds(self):
        for k in range(1, 4):
            score = job(f"oof_jrdb_holdout_long{k}_test_s0")
            assert parsed(score.cli)["stage2"].parent.name == q.HOLD_OUT[k].name and score.needs == (q.HOLD_OUT_LONG_STAGE3,)
            assert parsed(score.cli)["memory"].parent.name == q.HOLD_OUT_LONG_STAGE3
