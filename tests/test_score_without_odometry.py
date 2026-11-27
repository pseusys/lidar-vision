"""`train_takheliped.py score --no-odometry`: a trained stage 3 scored as if the robot never moved.

The JRDB memory scores below its own candidates; with the frames checked model-free (`utils/odometry_alignment.py`),
this is the model-side half of the same question -- does that memory gain or lose from the odometry it is given --
answered by re-scoring, without retraining.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train_takheliped import SequenceCandidates, Split, build_parser, without_odometry  # noqa: E402


def _split(frames=4, people=2):
    rng = np.random.default_rng(0)
    data = SequenceCandidates(
        xy=rng.normal(size=(frames, 3, 2)).astype(np.float32), score=rng.random((frames, 3)).astype(np.float32),
        valid=np.ones((frames, 3), bool), target=np.zeros((frames, 3), bool),
        pose=rng.normal(size=(frames, 3)).astype(np.float32), time=np.arange(frames, dtype=np.float64),
        annotated=np.ones(frames, bool), gt_xy=rng.normal(size=(frames, people, 2)).astype(np.float32),
        gt_valid=np.ones((frames, people), bool), gt_covered=np.zeros((frames, people), bool),
        features=rng.normal(size=(frames, 3, 5)).astype(np.float32), free_range=np.ones((frames, 3), np.float32))
    return Split(data, np.array([0]), np.array([frames]), np.full(frames, 0.1))


def test_every_pose_becomes_the_origin():
    out = without_odometry(_split())
    assert out.data.pose.shape == (4, 3) and not out.data.pose.any()


def test_nothing_else_changes():
    split = _split()
    out = without_odometry(split)
    for name in ("xy", "score", "valid", "time", "gt_xy", "features", "free_range"):
        np.testing.assert_array_equal(getattr(out.data, name), getattr(split.data, name))
    np.testing.assert_array_equal(out.lengths, split.lengths)
    np.testing.assert_array_equal(out.dt, split.dt)


def test_the_split_it_was_given_is_left_alone():
    split = _split()
    before = split.data.pose.copy()
    without_odometry(split)
    np.testing.assert_array_equal(split.data.pose, before)


def test_the_flag_is_off_unless_asked_for():
    assert build_parser().parse_args(["score", "--stage2", "s2.pth"]).no_odometry is False
    assert build_parser().parse_args(["score", "--stage2", "s2.pth", "--memory", "m.pth", "--no-odometry"]).no_odometry


def test_it_refuses_stage_two_alone_which_reads_no_pose():
    args = build_parser().parse_args(["score", "--stage2", "s2.pth", "--no-odometry"])
    with pytest.raises(SystemExit, match="--memory"):
        train_takheliped.score_checkpoint(args)


def test_the_score_path_zeroes_the_split_it_scores():
    """Wiring: `score_checkpoint` hands `without_odometry`'s split to `evaluate`, under the flag."""
    tree = ast.parse(inspect.getsource(train_takheliped.score_checkpoint))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "without_odometry"]
    assert calls, "score_checkpoint never calls without_odometry"
    guarded = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "no_odometry" in ast.unparse(n.test)
               and any(c in ast.walk(n) for c in calls)]
    assert guarded, "without_odometry is not under `args.no_odometry`"


# ---- `--eval-drift-m-per-s`: the same memory scored on odometry that drifts, the robustness sweep any dataset can take


def test_drift_is_off_unless_asked_for():
    args = build_parser().parse_args(["score", "--stage2", "s2.pth"])
    assert args.eval_drift_m_per_s == 0.0 and args.eval_heading_deg_per_s == 0.0
    args = build_parser().parse_args(["score", "--stage2", "s2.pth", "--memory", "m.pth", "--eval-drift-m-per-s", "0.05",
                                      "--eval-heading-deg-per-s", "0.5"])
    assert args.eval_drift_m_per_s == 0.05 and args.eval_heading_deg_per_s == 0.5


def test_drift_refuses_stage_two_alone_which_reads_no_pose():
    args = build_parser().parse_args(["score", "--stage2", "s2.pth", "--eval-drift-m-per-s", "0.05"])
    with pytest.raises(SystemExit, match="--memory"):
        train_takheliped.score_checkpoint(args)


def test_the_score_path_hands_the_drift_to_evaluate():
    """Wiring: every `evaluate` call in `score_checkpoint` carries both drift flags, as `slot_experiments.py odometry`
    passes them, so the sweep reads `evaluate`'s own corruption rather than a second one."""
    tree = ast.parse(inspect.getsource(train_takheliped.score_checkpoint))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "evaluate"]
    assert calls
    for call in calls:
        keywords = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert keywords.get("drift_m_per_s") == "args.eval_drift_m_per_s"
        assert keywords.get("heading_deg_per_s") == "args.eval_heading_deg_per_s"


def test_the_results_say_which_drift_they_were_read_at():
    source = inspect.getsource(train_takheliped.score_checkpoint)
    assert "drift_m_per_s=args.eval_drift_m_per_s" in source.replace(" ", "")
    assert "heading_deg_per_s=args.eval_heading_deg_per_s" in source.replace(" ", "")
