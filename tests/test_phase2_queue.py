"""What phase 2's JRDB queue runs: each arm the JRDB baseline's command plus one change, at seed 0.

The baseline is `queue_jrdb.py`'s frozen architecture with JRDB's own values; the arms are the per-beam norm at kernel
5 (row 118), its stage 3 read the baseline's way (on stage 2's val-best checkpoint), and the geometry augmentation.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_jrdb as baseline  # noqa: E402
import queue_phase2 as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402


def job(name, jobs):
    return next(j for j in jobs if j.name == name)


def parsed(cli):
    args = vars(build_parser().parse_args(list(cli[1:])))
    return {k: v for k, v in args.items() if k not in ("out_dir", "stage2")}


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if a[k] != b.get(k)}


def test_the_per_beam_arm_is_the_baseline_plus_the_per_beam_norm_at_kernel_5():
    assert differences(job("jrdb_field_k5_s0", q.JOBS), job("stage2", baseline.JOBS)) == {"norm": "position", "kernel_size": 5}


def test_its_stage_3_is_the_baseline_s_on_its_own_stage_2():
    stage3 = job("jrdb_field_k5_stage3_s0", q.JOBS)
    assert differences(stage3, job("stage3", baseline.JOBS)) == {}
    assert "jrdb_field_k5_s0" in stage3.cli[stage3.cli.index("--stage2") + 1]
    assert stage3.needs == ("jrdb_field_k5_s0",)


def test_the_augmented_arm_adds_enclose_alone():
    assert differences(job("jrdb_field_k5_enclose_s0", q.JOBS), job("jrdb_field_k5_s0", q.JOBS)) == {"enclose": 0.5}


def test_every_job_declares_the_file_its_stage_writes_last():
    for j in q.JOBS:
        if j.cli[1] == "score":
            assert [p for p in j.outputs] == [Path(j.cli[j.cli.index("--out") + 1])]
        else:
            assert [p.name for p in j.outputs] in (["step2_results.json"], ["step3a_results.json"])


def test_the_augmented_arm_goes_end_to_end_the_baseline_s_way():
    stage3 = job("jrdb_field_k5_enclose_stage3_s0", q.JOBS)
    assert differences(stage3, job("stage3", baseline.JOBS)) == {}
    assert "jrdb_field_k5_enclose_s0" in stage3.cli[stage3.cli.index("--stage2") + 1]
    assert stage3.needs == ("jrdb_field_k5_enclose_s0",)


FOLDS = ("jrdb_field_k5_enclose_fold0_s0", "jrdb_field_k5_enclose_fold1_s0")


def test_the_fold_stage_2s_are_the_augmented_arm_on_alternate_halves_of_the_recordings():
    for k, name in enumerate(FOLDS):
        arm = job(name, q.JOBS)
        assert set(differences(arm, job("jrdb_field_k5_enclose_s0", q.JOBS))) <= {"fold", "folds"}   # fold 0 is the default
        assert (parsed(arm.cli)["fold"], parsed(arm.cli)["folds"]) == (k, 2)


def test_the_out_of_fold_stage_3_is_the_baseline_s_on_both_folds_tested_on_fold_0():
    stage3 = job("jrdb_field_k5_enclose_oof_stage3_s0", q.JOBS)
    diff = differences(stage3, job("stage3", baseline.JOBS))
    assert set(diff) == {"fold_stage2"}
    assert [(p.parent.name, p.name) for p in diff["fold_stage2"]] == [(name, baseline.BEST) for name in FOLDS]
    assert Path(stage3.cli[stage3.cli.index("--stage2") + 1]) == diff["fold_stage2"][0]
    assert stage3.needs == FOLDS


def test_its_test_is_read_again_on_fold_1_s_candidates():
    score = job("oof_score_fold1", q.JOBS)
    args = build_parser().parse_args(list(score.cli[1:]))
    assert args.dataset == "jrdb" and args.stage2.parent.name == FOLDS[1] and args.test_strides == [1]
    assert (args.memory.parent.name, args.memory.name) == ("jrdb_field_k5_enclose_oof_stage3_s0", "step3a_object_memory.best.pth")
    assert score.needs == ("jrdb_field_k5_enclose_oof_stage3_s0",)
