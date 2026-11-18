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
