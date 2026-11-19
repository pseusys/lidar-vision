"""What `utils/queue_pre_phase3.py` runs: every job its reference run's command plus the one change it measures.

Each reading is a difference against a run already on disk -- DROW's `drow_softmax_k5_enclose_s0` and its stage 3,
JRDB's `jrdb_field_k5_enclose_s0` and its stage 3, FROG's `a71_freeze_s0`, JRDB's `queue_jrdb.py` baseline -- so these
tests pin that the parsed command differs from the reference's in exactly the flags the change names.
"""
import subprocess
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_freeze as freeze  # noqa: E402
import queue_jrdb as jrdb  # noqa: E402
import queue_out_of_fold as oof  # noqa: E402
import queue_phase1 as phase1  # noqa: E402
import queue_phase2 as phase2  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
import queue_pre_phase3 as q  # noqa: E402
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


def path(arm, key):
    p = parsed(arm.cli)[key]
    return (p.parent.name, p.name)


class TestDrowLeversCombined:
    REFERENCE = staticmethod(lambda: job("drow_softmax_k5_enclose_s0", phase1.JOBS))

    def test_the_corridor_replaces_the_room(self):
        assert differences(job("drow_softmax_k5_corridor_s0"), self.REFERENCE()) == {"enclose_shape": "corridor"}

    def test_the_metric_field_is_added_alone(self):
        assert differences(job("drow_softmax_k5_enclose_metric_1m_s0"), self.REFERENCE()) == {"field_m": 1.0}

    def test_both_together(self):
        assert differences(job("drow_softmax_k5_corridor_metric_1m_s0"), self.REFERENCE()) == {"enclose_shape": "corridor", "field_m": 1.0}


class TestJrdbLevers:
    def test_the_metric_field_on_jrdb_s_augmented_per_beam_run(self):
        assert differences(job("jrdb_field_k5_enclose_metric_1m_s0"), job("jrdb_field_k5_enclose_s0", phase2.JOBS)) == {"field_m": 1.0}

    def test_the_corridor_on_jrdb(self):
        assert differences(job("jrdb_field_k5_corridor_s0"), job("jrdb_field_k5_enclose_s0", phase2.JOBS)) == {"enclose_shape": "corridor"}


class TestJrdbOutOfFoldFinished:
    REFERENCE = staticmethod(lambda: job("jrdb_field_k5_enclose_stage3_s0", phase2.JOBS))

    def test_the_featureless_two_fold_memory_held_to_45_epochs(self):
        arm = job("jrdb_field_k5_enclose_oof_nofeat_long_stage3_s0")
        assert differences(arm, self.REFERENCE()) == {"no_candidate_features": True, "min_epochs": 45.0}
        assert [p.parent.name for p in parsed(arm.cli)["fold_stage2"]] == [run.name for run in phase2.FOLD_RUNS]
        assert path(arm, "stage2") == ("jrdb_field_k5_enclose_s0", jrdb.BEST)

    def test_four_hold_out_folds_with_the_featureless_memory_on_the_full_stage_2(self):
        arm = job("jrdb_field_k5_enclose_holdout_nofeat_stage3_s0")
        assert differences(arm, self.REFERENCE()) == {"no_candidate_features": True, "min_epochs": 45.0}
        assert [p.parent.name for p in parsed(arm.cli)["fold_stage2"]] == [run.name for run in oof.HOLD_OUT]
        assert path(arm, "stage2") == ("jrdb_field_k5_enclose_s0", jrdb.BEST)


class TestDrowOutOfFold:
    REFERENCE = staticmethod(lambda: job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS))

    def test_the_featureless_memory_on_the_day_folds_tested_on_the_full_stage_2(self):
        arm = job("drow_softmax_k5_enclose_day_oof_nofeat_stage3_s0")
        assert differences(arm, self.REFERENCE()) == {"no_candidate_features": True}
        assert [p.parent.name for p in parsed(arm.cli)["fold_stage2"]] == [run.name for run in oof.DROW_FOLDS]
        assert path(arm, "stage2") == ("drow_softmax_k5_enclose_s0", k5.VAL_CHOSEN)

    def test_three_hold_out_folds_by_day_each_holding_one_day_out(self):
        for k, run in enumerate(q.DROW_HOLD_OUT):
            arm = parsed(job(run.name).cli)
            assert differences(job(run.name), job("drow_softmax_k5_enclose_s0", phase1.JOBS)).keys() <= {"fold", "folds", "fold_by", "hold_out"}
            assert (arm["fold"], arm["folds"], arm["fold_by"], arm["hold_out"]) == (k, 3, "day", True)

    def test_their_stage_3_is_the_reference_on_all_three_val_chosen_folds(self):
        stage3 = job(q.DROW_HOLD_OUT_STAGE3)
        assert differences(stage3, self.REFERENCE()) == {}
        assert [(p.parent.name, p.name) for p in parsed(stage3.cli)["fold_stage2"]] == [(run.name, k5.VAL_CHOSEN) for run in q.DROW_HOLD_OUT]
        assert stage3.needs == tuple(f"{run.name}_val_chosen" for run in q.DROW_HOLD_OUT)


class TestFrogOutOfFold:
    def test_the_featureless_memory_on_the_recording_folds_tested_on_the_full_frozen_stage_2(self):
        arm = job("frog_freeze_rec_oof_nofeat_stage3_s0")
        assert differences(arm, freeze.stage3(0)) == {"no_candidate_features": True}
        assert [p.parent.name for p in parsed(arm.cli)["fold_stage2"]] == [run.name for run in oof.FROG_FOLDS]
        assert path(arm, "stage2") == ("a71_soft_label_s0", oof.AVERAGED)


class TestJrdbSeeds:
    def test_the_baseline_at_seeds_1_and_2_is_queue_jrdb_s_commands_at_another_seed(self):
        for seed in (1, 2):
            assert differences(job(f"jrdb_stage2_s{seed}"), job("stage2", jrdb.JOBS)) == {"seed": seed}
            assert differences(job(f"jrdb_stage3_s{seed}"), job("stage3", jrdb.JOBS)) == {"seed": seed}
            assert path(job(f"jrdb_stage3_s{seed}"), "stage2") == (f"jrdb_stage2_s{seed}", jrdb.BEST)


class TestDrowMemory:
    REFERENCE = staticmethod(lambda: job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS))

    def test_the_slot_counts(self):
        for k in (64, 128):
            assert differences(job(f"drow_softmax_k5_enclose_slots{k}_stage3_s0"), self.REFERENCE()) == {"slots": k}

    def test_the_35_second_chunk_survives_the_recipe_s_own_10(self):
        """`--chunk-s` takes a list and the last one given wins: placed before the recipe's, 35 would be read as 10."""
        assert differences(job("drow_softmax_k5_enclose_chunk35_stage3_s0"), self.REFERENCE()) == {"chunk_s": [35.0]}


def test_every_job_declares_the_file_it_writes_last():
    for j in q.JOBS:
        assert j.outputs, j.name


def test_job_names_are_unique_and_new():
    names = [j.name for j in q.JOBS]
    existing = {j.name for queue in (phase1, phase2, oof) for j in queue.JOBS}
    assert len(names) == len(set(names)) and not set(names) & existing


def test_the_launcher_imports_no_torch():
    probe = f"import sys; sys.path.insert(0, {str(UTILS)!r}); import queue_pre_phase3; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=UTILS, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr


class TestBeamRoll:
    def test_each_dataset_s_adopted_stage_2_plus_the_roll_alone(self):
        assert differences(job("drow_softmax_k5_enclose_roll30_s0"), job("drow_softmax_k5_enclose_s0", phase1.JOBS)) == {"roll_deg": 30.0}
        assert differences(job("jrdb_field_k5_enclose_roll30_s0"), job("jrdb_field_k5_enclose_s0", phase2.JOBS)) == {"roll_deg": 30.0}
        assert differences(job("frog_soft_label_roll30_s0"), freeze.stage2(0)[0]) == {"roll_deg": 30.0}


class TestDensify:
    def test_the_validation_runs_before_the_training_it_informs(self):
        check = job("densify_bursts_check")
        assert check.cli == ("densify_bursts.py",) and check.outputs[0].name == "densify_bursts.json"
        assert job("drow_softmax_k5_enclose_densified_s0").needs == ("densify_bursts_check",)

    def test_the_densified_stage_2_is_the_adopted_one_on_the_densified_partition(self):
        assert differences(job("drow_softmax_k5_enclose_densified_s0"), job("drow_softmax_k5_enclose_s0", phase1.JOBS)) == {"frog_mode": "official-densified"}

    def test_its_stage_3_is_the_reference_s_on_the_densified_partition(self):
        stage3 = job("drow_softmax_k5_enclose_densified_stage3_s0")
        assert differences(stage3, job("drow_softmax_k5_enclose_stage3_s0", phase1.JOBS)) == {"frog_mode": "official-densified"}
        assert path(stage3, "stage2") == ("drow_softmax_k5_enclose_densified_s0", k5.VAL_CHOSEN)


class TestJrdbRemainingLevers:
    def test_val_chooses_the_average_and_stage_2_is_scored_alone_on_it(self):
        average = job("jrdb_field_k5_enclose_s0_val_chosen")
        assert average.cli == ("average_checkpoints.py", str(q.JRDB_ADOPTED), "--dataset", "jrdb", "--val-chosen")
        score = parsed(job("jrdb_field_k5_enclose_val_chosen_score_s0").cli)
        assert score["memory"] is None and score["dataset"] == "jrdb" and score["stage2"].name == k5.VAL_CHOSEN

    def test_dr_spaam_s_jrdb_targets_on_the_adopted_stage_2(self):
        assert differences(job("jrdb_field_k5_enclose_unseen08_s0"), job("jrdb_field_k5_enclose_s0", phase2.JOBS)) == {"ignore_unseen_m": 0.8}


class TestTransplant:
    def test_the_transplant_replaces_the_room_on_drow_and_jrdb(self):
        assert differences(job("drow_softmax_k5_transplant_s0"), job("drow_softmax_k5_enclose_s0", phase1.JOBS)) == {"enclose": 0.0, "transplant": 0.5}
        assert differences(job("jrdb_field_k5_transplant_s0"), job("jrdb_field_k5_enclose_s0", phase2.JOBS)) == {"enclose": 0.0, "transplant": 0.5}
