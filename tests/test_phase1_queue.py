"""What phase 1's no-code queue runs: each arm parsed by the parser that will receive it, and one variable per arm.

Every arm is an existing run plus exactly one change, so that the pair prices that change alone: the scan-wide DROW
stage 2 plus the softmax head, and two scan-wide FROG runs (DROW's annotation pattern, 0.5 deg) plus the per-beam norm
at kernel 5. One seed, 0, as the owner's one-seed rule sets it.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drow_handling as handling  # noqa: E402
import queue_drow_validation as validation  # noqa: E402
import queue_phase1 as q  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

PER_BEAM_K5 = {"norm": "position", "kernel_size": 5}


def job(name, jobs):
    return next(j for j in jobs if j.name == name)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    args = vars(build_parser().parse_args(list(cli[1:])))
    return {k: v for k, v in args.items() if k != "out_dir"}


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if a[k] != b.get(k)}


def test_every_arm_parses_and_declares_the_file_its_stage_writes_last():
    for arm in (j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "step2")):
        assert parsed(arm.cli)["seed"] == 0
        assert [p.name for p in arm.outputs] == ["step2_results.json"]


def test_the_drow_arm_is_the_scan_wide_stage_2_plus_the_softmax_head():
    reference = k5.drow_stage2("drow_softmax_k5", 0)
    diff = differences(job("drow_scan_softmax_s0", q.JOBS), reference)
    assert diff == {"norm": "scan", "kernel_size": None}     # the frozen network's own defaults: scan-wide, kernel 7


def test_the_frog_pattern_arm_is_the_scan_wide_pattern_run_plus_the_per_beam_norm():
    reference = job("frog_drow_pattern_s0", validation.JOBS)
    assert differences(job("frog_field_k5_drow_pattern_s0", q.JOBS), reference) == PER_BEAM_K5


def test_the_frog_half_arm_is_the_scan_wide_half_run_plus_the_per_beam_norm():
    reference = job("frog_half_stage2", handling.JOBS)
    assert differences(job("frog_field_k5_half_s0", q.JOBS), reference) == PER_BEAM_K5


def test_the_launcher_imports_no_torch():
    import subprocess
    probe = f"import sys; sys.path.insert(0, {str(UTILS)!r}); import queue_phase1; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=UTILS, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr


def test_the_geometry_arms_are_their_stage_2s_plus_enclose_alone():
    import queue_frog_field as frog_field
    pairs = {"drow_field_k5_enclose_s0": (k5.drow_stage2("drow_field_k5", 0), 0.5),
             "drow_field_k5_enclose_all_s0": (k5.drow_stage2("drow_field_k5", 0), 1.0),
             "drow_balanced_k5_enclose_s0": (k5.drow_stage2("drow_balanced_k5", 0), 0.5),
             "frog_field_k5_enclose_s0": (frog_field.stage2("frog_field_k5", 0), 0.5)}
    for name, (reference, probability) in pairs.items():
        assert differences(job(name, q.JOBS), reference) == {"enclose": probability}, name


def test_the_combined_arm_is_the_softmax_run_plus_enclose_alone():
    reference = k5.drow_stage2("drow_softmax_k5", 0)
    assert differences(job("drow_softmax_k5_enclose_s0", q.JOBS), reference) == {"enclose": 0.5}


def test_the_augmented_stage_2_goes_end_to_end_as_the_drow_runs_did():
    """Averaged by val's choice and stage 3 at the frozen recipe, flag for flag the DROW end-to-end runs' commands."""
    average = job("drow_field_k5_enclose_s0_val_chosen", q.JOBS)
    assert average.cli[0] == "average_checkpoints.py" and average.needs == ("drow_field_k5_enclose_s0",)
    stage3 = job("drow_field_k5_enclose_stage3_s0", q.JOBS)
    reference = job("drow_field_k5_stage3_s0", k5.JOBS)
    swap = [a.replace("drow_field_k5_s0", "drow_field_k5_enclose_s0").replace("drow_field_k5_stage3_s0", "drow_field_k5_enclose_stage3_s0")
            for a in reference.cli]
    assert list(stage3.cli) == swap
    assert stage3.needs == ("drow_field_k5_enclose_s0_val_chosen",)


def test_the_combined_stage_2_goes_end_to_end_as_the_softmax_run_did():
    stage3 = job("drow_softmax_k5_enclose_stage3_s0", q.JOBS)
    reference = job("drow_softmax_k5_stage3_s0", k5.JOBS)
    swap = [a.replace("drow_softmax_k5_s0", "drow_softmax_k5_enclose_s0").replace("drow_softmax_k5_stage3_s0", "drow_softmax_k5_enclose_stage3_s0")
            for a in reference.cli]
    assert list(stage3.cli) == swap
    assert job("drow_softmax_k5_enclose_s0_val_chosen", q.JOBS).needs == ("drow_softmax_k5_enclose_s0",)


def test_the_metric_field_arms_are_their_stage_2s_plus_the_field_alone():
    import queue_frog_field as frog_field
    pairs = {"drow_field_k5_metric_1m_s0": (k5.drow_stage2("drow_field_k5", 0), 1.0),
             "drow_field_k5_metric_2m_s0": (k5.drow_stage2("drow_field_k5", 0), 2.0),
             "frog_field_k5_metric_1m_s0": (frog_field.stage2("frog_field_k5", 0), 1.0),
             "frog_field_k5_metric_2m_s0": (frog_field.stage2("frog_field_k5", 0), 2.0)}
    for name, (reference, field) in pairs.items():
        assert differences(job(name, q.JOBS), reference) == {"field_m": field}, name


def test_the_corridor_arms_are_the_room_arms_with_the_other_shape():
    for name in ("drow_field_k5", "frog_field_k5"):
        room = job(f"{name}_enclose_s0", q.JOBS)
        assert differences(job(f"{name}_corridor_s0", q.JOBS), room) == {"enclose_shape": "corridor"}, name
