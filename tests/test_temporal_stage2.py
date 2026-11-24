"""Stage 2's coarse temporal convolution, restored from e76aa94 with its taps in seconds (item 125).

A zero-initialised convolution over past frames' bottleneck features, each rotated onto the current sectors by the
heading change and carrying its pose in the current frame, is added to the bottleneck's `context`. Off -- the default --
it builds nothing, so every checkpoint and number on file is untouched; on, a new network starts as the single-frame one.
Training reads clips of past frames, streaming reads a cache, and the two must agree. Augmentations draw once per clip:
the mirror and the roll move the past poses with the scans, and the transplant's background is re-projected into each
past frame through its pose, so a pasted wall stands still in the room.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, align_sectors, relative_pose  # noqa: E402
from train_takheliped import (  # noqa: E402
    FrameSplit, build_parser, mirror_past_poses, network_shape, past_frames, relative_poses, reproject_background,
    roll_past_poses, temporal_lags, transplant, transplant_background,
)

ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 64)
SMALL = dict(channels=(8, 16, 32), aggregator=False, norm="position")


def _net(lags=(), **kw):
    torch.manual_seed(0)
    return CalibrationNetwork(torch.from_numpy(ANGLES).float(), temporal_lags=lags, **{**SMALL, **kw}).eval()


def _scans(t, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).uniform(1.0, 9.0, (t, len(ANGLES))).astype(np.float32))


class TestTheNetwork:
    def test_off_by_default_it_builds_nothing_new(self):
        net = _net()
        assert net.temporal_lags == () and not any(k.startswith("temporal") for k in net.state_dict())

    def test_a_new_temporal_network_starts_as_the_single_frame_one(self):
        plain, timed = _net(), _net((2, 4))
        timed.load_state_dict({**plain.state_dict(), **{k: v for k, v in timed.state_dict().items() if k.startswith("temporal")}})
        scans = _scans(3)
        poses = torch.tensor([[[-0.5, 0.1, 0.05], [-1.0, 0.2, 0.1]]]).float()
        with torch.no_grad():
            a = plain(scans[2:3])
            b = timed(scans[2:3], past_ranges=scans[None, :2], past_poses=poses)
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y)

    def test_it_refuses_to_run_without_its_past(self):
        with pytest.raises(ValueError, match="past"):
            _net((2,))(_scans(1))

    def test_it_refuses_the_memory_prior(self):
        with pytest.raises(ValueError, match="prior"):
            _net((2,), prior_channels=4)

    def test_streaming_reproduces_the_clip_forward(self):
        net = _net((2, 4))
        with torch.no_grad():
            for p in net.temporal.parameters():
                p.normal_(0, 0.05)
        scans = _scans(7, seed=1)
        poses = torch.from_numpy(np.cumsum(np.random.default_rng(2).normal(0, 0.1, (7, 3)), 0).astype(np.float32))
        cache = None
        with torch.no_grad():
            for t in range(7):
                streamed = net.step(scans[t:t + 1], poses[t:t + 1], cache)
                cache = streamed[3]
            past = [max(6 - lag, 0) for lag in (2, 4)]
            rel = torch.stack([relative_pose(poses[p:p + 1], poses[6:7]) for p in past], dim=1)
            clipped = net(scans[6:7], past_ranges=scans[past][None], past_poses=rel)
        for x, y in zip(streamed[:3], clipped, strict=True):
            torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


class TestTheGeometry:
    def test_a_past_frame_s_sectors_turn_with_the_heading_change(self):
        features = torch.zeros(1, 1, 10)
        features[0, 0, 3] = 1.0
        width = 0.1
        out = align_sectors(features, torch.tensor([[0.0, 0.0, 2 * width]]), width)
        assert out.shape == (1, 4, 10)
        assert out[0, 0].argmax() == 5 and out[0, 0].sum() == 1.0
        torch.testing.assert_close(out[0, 1:, 0], torch.tensor([0.0, 0.0, 2 * width]))

    def test_the_relative_pose_is_the_past_sensor_in_the_current_frame(self):
        now = torch.tensor([[2.0, 0.0, np.pi / 2]])
        past = torch.tensor([[2.0, -1.0, np.pi / 2]])                  # one metre behind, facing the same way
        torch.testing.assert_close(relative_pose(past, now), torch.tensor([[-1.0, 0.0, 0.0]]), atol=1e-6, rtol=0)


class TestTheTaps:
    def test_set_in_seconds_they_land_on_each_dataset_s_own_frames(self):
        assert temporal_lags(2.5, 5, 12.7) == (8, 16, 24, 32)
        assert temporal_lags(0.8, 5, 40.0) == (8, 16, 24, 32)
        assert temporal_lags(0.0, 5, 12.7) == ()

    def test_a_span_too_short_for_distinct_taps_is_refused(self):
        with pytest.raises(ValueError):
            temporal_lags(0.05, 5, 12.7)


def _split():
    lengths = (5, 8)
    start = np.concatenate([np.full(n, sum(lengths[:i])) for i, n in enumerate(lengths)])
    poses = np.zeros((len(start), 3), np.float32)
    poses[:, 1] = np.arange(len(start), dtype=np.float32)               # driving forward one metre a frame along y
    poses[:, 2] = np.pi / 2
    return FrameSplit(np.zeros((len(start), 4), np.float32), poses, start, np.arange(len(start)), [np.zeros((0, 2))] * len(start),
                      [np.zeros((0, 2))] * len(start), [() for _ in start], time=np.arange(len(start), dtype=float))


class TestTheClips:
    def test_past_frames_never_cross_into_another_recording(self):
        split = _split()
        np.testing.assert_array_equal(past_frames(split, np.array([2, 6, 12]), (2, 4)), [[0, 0], [5, 5], [10, 8]])

    def test_the_past_poses_are_seen_from_the_current_frame(self):
        split = _split()
        frames = np.array([12])
        rel = relative_poses(split.poses, frames, past_frames(split, frames, (2, 4)))
        np.testing.assert_allclose(rel[0], [[-2.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], atol=1e-5)

    def test_a_frame_with_no_past_in_its_recording_reads_itself_at_rest(self):
        split = _split()
        rel = relative_poses(split.poses, np.array([5]), past_frames(split, np.array([5]), (2,)))
        np.testing.assert_allclose(rel[0], [[0.0, 0.0, 0.0]], atol=1e-6)


def _bearing(xy):
    return np.arctan2(xy[1], xy[0])


class TestTheAugmentationsMoveThePast:
    def test_the_mirror_reflects_the_past_pose(self):
        np.testing.assert_allclose(mirror_past_poses(np.array([[[1.0, 0.5, 0.2]]])), [[[1.0, -0.5, -0.2]]])

    def test_the_roll_turns_the_past_position_with_the_bearings(self):
        """A still point seen at bearing b from the current frame is seen from the past sensor at the bearing the past
        pose predicts; rolling every scan by theta must keep that prediction true at b + theta."""
        point, past = np.array([3.0, 1.0]), np.array([-1.0, 0.5, 0.0])
        theta = 0.3
        rolled = roll_past_poses(past[None, None], np.array([theta]))[0, 0]
        rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        seen_now = rotate @ point                                       # the point in the rolled current frame
        seen_then = seen_now - rolled[:2]                               # ... from the rolled past sensor (no turn)
        assert _bearing(seen_then) == pytest.approx(_bearing(point - past[:2]) + theta)
        assert rolled[2] == past[2]

    def test_a_pasted_wall_stands_still_when_seen_from_the_past(self):
        """A straight wall 3 m ahead, re-projected into a frame taken 1 m further back, reads 4 m ahead there."""
        wall = 3.0 / np.cos(ANGLES)
        wall[np.abs(ANGLES) > 1.2] = 30.0                               # beyond the wall's ends, nothing
        past = reproject_background(wall, ANGLES, np.array([-1.0, 0.0, 0.0]), 30.0)
        central = np.abs(ANGLES) < 0.6
        np.testing.assert_allclose(past[central], 4.0 / np.cos(ANGLES[central]), rtol=0.03)

    def test_the_transplant_is_its_background_laid_over_the_scan(self):
        scan, donor = np.full(len(ANGLES), 8.0), np.full(len(ANGLES), 3.0)
        people = np.array([[4.0, 0.0]])
        a = transplant(scan, people, (), ANGLES, donor, np.random.default_rng(5))
        b = np.minimum(scan, transplant_background(people, (), ANGLES, donor, np.random.default_rng(5)))
        np.testing.assert_allclose(a, b)


class TestTheFlags:
    def test_off_unless_asked(self):
        args = build_parser().parse_args(["step2"])
        assert args.temporal_span_s == 0.0 and args.temporal_taps == 5

    def test_the_lags_travel_with_the_checkpoint(self):
        assert network_shape({"temporal_lags": "(8, 16, 24, 32)"})["temporal_lags"] == (8, 16, 24, 32)
        assert network_shape({})["temporal_lags"] == ()

    def test_what_a_clip_cannot_carry_yet_is_refused(self):
        tree = ast.parse(inspect.getsource(train_takheliped.train_calibration))
        refusals = [ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n, ast.If)
                    and "temporal" in ast.unparse(n.test) and any(isinstance(x, ast.Raise) for x in ast.walk(n))]
        assert any("enclose" in r for r in refusals) and any("context_dropout" in r for r in refusals)

    def test_the_joint_stage_refuses_a_temporal_stage_2(self):
        assert "temporal_lags" in inspect.getsource(train_takheliped.train_joint)
