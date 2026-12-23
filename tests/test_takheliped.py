"""Step 0 of the three-horizon detector: input features, sector alignment, causal temporal convolution.

`docs/ARCHITECTURE.md` sections 2-3.1. Conventions pinned here:

    beam angle   0 = forward, counterclockwise positive, beams in increasing angle
    pose         world odometry (x, y, theta): x forward at theta = 0, y left, theta CCW
    features     [range, range - local median,
                  along(-2), across(-2), along(-1), across(-1), along(+1), across(+1), along(+2), across(+2)]
                 where along/across are the neighbour's endpoint in the beam's own frame, relative to the beam's endpoint
"""
import math
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))

from takheliped.detectors.takheliped import (
    BLOCKS, N_BEAM_FEATURES, RECURRENCES, VOTE_FRAMES, CalibrationNetwork, ChannelNorm, ConvNeXtBlock, MetricGather, ObjectMemory,
    ResidualBlock, SlotRules, beam_features, scan_scale,
    fold_legacy_calibration, gather_beams, metric_offsets,
    Slots, free_range_profile, initial_slots, lfe_features, load_calibration_weights, manage_slots, render_prior, sanitize_ranges,
    sensor_to_world, visibility_feature, world_to_sensor,
)
from takheliped.detectors.lfe_detector import _normalize_scan
from takheliped.utils.drow_utils import _win2global, swap_vote_frame


def _angles(n: int, fov_deg: float = 180.0) -> torch.Tensor:
    """Beams from -fov/2 upward in steps of fov/n, the FROG layout."""
    return torch.tensor(np.deg2rad(-fov_deg / 2 + np.arange(n) * fov_deg / n), dtype=torch.float32)


def _raycast(pose, angles, circles, room_radius):
    """Ranges and world endpoints of rays from `pose` against solid circles inside a circular room."""
    x0, y0, th = pose
    phi = th + angles.double().numpy()
    d = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    o = np.array([x0, y0])
    best = np.full(len(phi), np.inf)
    for cx, cy, rad in circles:
        oc = o - np.array([cx, cy])
        b = d @ oc
        disc = b ** 2 - (oc @ oc - rad ** 2)
        t = -b - np.sqrt(np.where(disc >= 0, disc, np.nan))
        hit = (disc >= 0) & (t > 0)
        best = np.where(hit & (t < best), t, best)
    b = d @ o
    wall = -b + np.sqrt(b ** 2 - (o @ o - room_radius ** 2))
    best = np.minimum(best, wall)
    return best, o + best[:, None] * d


class TestBeamFeatures:

    def test_constant_range_matches_hand_geometry(self):
        angles = _angles(180)                      # 1 degree per beam
        f = beam_features(torch.full((180,), 2.0), angles)
        d = math.radians(1.0)
        want = [2.0, 0.0,
                2 * math.cos(2 * d) - 2, -2 * math.sin(2 * d),
                2 * math.cos(d) - 2, -2 * math.sin(d),
                2 * math.cos(d) - 2, 2 * math.sin(d),
                2 * math.cos(2 * d) - 2, 2 * math.sin(2 * d)]
        assert f.shape == (10, 180)
        assert f[:, 90].tolist() == pytest.approx(want, abs=1e-5)

    def test_a_leg_gives_the_same_numbers_at_any_bearing(self):
        angles = _angles(720)                      # FROG: 0.25 degree per beam
        centre = {}
        for name, bearing_deg, beam in (("right", -40.0, 200), ("left", 25.0, 460)):
            b = math.radians(bearing_deg)
            ranges, _ = _raycast((0.0, 0.0, 0.0), angles, [(3.0 * math.cos(b), 3.0 * math.sin(b), 0.06)], room_radius=1e4)
            ranges = np.where(ranges > 1e3, np.inf, ranges)
            f = beam_features(torch.tensor(ranges, dtype=torch.float32), angles)
            centre[name] = f[:, beam - 2:beam + 3]
        assert torch.allclose(centre["right"][[0, 2, 3, 4, 5, 6, 7, 8, 9]], centre["left"][[0, 2, 3, 4, 5, 6, 7, 8, 9]], atol=1e-4)

    def test_missing_and_out_of_range_returns_all_read_as_the_range_limit(self):
        """One rule for every dataset's encoding (`memory/noise-structure.md`): FROG's +inf and 61.0 m, DROW's 29.96 m, a real
        wall beyond the limit, and a non-positive reading all mean "nothing within range", and read as the limit itself."""
        angles = _angles(8)
        f = beam_features(torch.tensor([float("inf"), float("nan"), 61.0, 29.96, 15.0, 0.0, -1.0, 3.0]), angles)
        assert f[0].tolist() == pytest.approx([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 3.0])
        assert torch.isfinite(f).all()

    def test_the_range_limit_is_a_parameter(self):
        angles = _angles(4)
        f = beam_features(torch.tensor([float("inf"), 12.0, 25.0, 3.0]), angles, max_range_m=20.0)
        assert f[0].tolist() == pytest.approx([20.0, 12.0, 20.0, 3.0])

    def test_sanitize_ranges(self):
        r = sanitize_ranges(torch.tensor([float("inf"), float("-inf"), float("nan"), 0.0, -2.0, 7.5, 12.0]), 10.0)
        assert r.tolist() == pytest.approx([10.0, 10.0, 10.0, 10.0, 10.0, 7.5, 10.0])

    def test_range_minus_median_marks_a_return_in_front_of_its_surroundings(self):
        angles = _angles(180)
        ranges = torch.full((180,), 5.0)
        ranges[90] = 1.0
        f = beam_features(ranges, angles)
        assert f[1, 88:93].tolist() == pytest.approx([0.0, 0.0, -4.0, 0.0, 0.0])

    def test_leading_dimensions_are_kept(self):
        angles = _angles(36)
        ranges = torch.rand(2, 3, 36) * 5 + 0.5
        f = beam_features(ranges, angles)
        assert f.shape == (2, 3, 10, 36)
        assert torch.allclose(f[1, 2], beam_features(ranges[1, 2], angles))


class TestTheDepthTunnel:
    """The cutout's depth axis on the whole-scan input: every depth delta clipped to +-1 m, as DROW's window clips
    returns more than its depth away from the centre beam, and everything else exactly as the adopted input reads it."""

    DEPTHS = [1, 2, 4, 6, 8]          # range minus median, then each neighbour's along offset
    ELSE = [0, 3, 5, 7, 9]            # the range itself and each neighbour's across offset

    def _step(self):
        """A wall at 4 m with a doorway to a wall at 12 m: depth deltas of 8 m at the edge."""
        ranges = torch.full((64,), 4.0)
        ranges[32:] = 12.0
        return ranges, _angles(64, 60.0)

    def test_inside_the_tunnel_nothing_changes(self):
        angles = _angles(64, 60.0)
        ranges = 4.0 + 0.05 * torch.sin(torch.arange(64.0))
        assert torch.equal(beam_features(ranges, angles, 30.0, depth_m=1.0), beam_features(ranges, angles, 30.0))

    def test_a_depth_edge_is_clipped_to_the_tunnel(self):
        ranges, angles = self._step()
        assert beam_features(ranges, angles, 30.0)[self.DEPTHS].abs().max() > 1.0
        assert beam_features(ranges, angles, 30.0, depth_m=1.0)[self.DEPTHS].abs().max() == pytest.approx(1.0)

    def test_the_range_and_the_across_offsets_are_untouched(self):
        ranges, angles = self._step()
        assert torch.equal(beam_features(ranges, angles, 30.0, depth_m=1.0)[self.ELSE], beam_features(ranges, angles, 30.0)[self.ELSE])

    def test_the_network_reads_it_when_asked(self):
        ranges, angles = self._step()
        net = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, max_range_m=30.0,
                                 input_features="tunnel").eval()
        seen = {}
        net.stem.register_forward_hook(lambda module, inputs, output: seen.update(features=inputs[0]))
        net(ranges[None])
        assert torch.equal(seen["features"], beam_features(ranges[None], angles, 30.0, depth_m=1.0))


class TestTheScanNormalisedRange:
    """Item 104's arm N: the beam's absolute range, the one input channel that states the room's size outright, read
    as a ratio to the scan's median return range; the nine local channels stay metric, so a person stays person-sized."""

    def _room(self):
        angles = _angles(64, 60.0)
        return 2.0 + 0.5 * torch.sin(torch.arange(64.0) / 5) + 0.05 * torch.cos(torch.arange(64.0)), angles

    def test_channel_zero_is_the_range_over_the_scan_s_median_return(self):
        ranges, angles = self._room()
        ranges[60:] = 30.0                                    # no return: excluded from the median
        expected = ranges / ranges[:60].median()
        assert torch.allclose(beam_features(ranges, angles, 30.0, scan_normalised=True)[0], expected)
        assert scan_scale(ranges, 30.0) == pytest.approx(float(ranges[:60].median()))

    def test_the_same_room_reads_the_same_at_any_size(self):
        ranges, angles = self._room()
        small = beam_features(ranges, angles, 30.0, scan_normalised=True)[0]
        large = beam_features(2.5 * ranges, angles, 30.0, scan_normalised=True)[0]
        assert torch.allclose(small, large, atol=1e-5)

    def test_the_other_nine_channels_are_the_adopted_ones(self):
        ranges, angles = self._room()
        assert torch.equal(beam_features(ranges, angles, 30.0, scan_normalised=True)[1:], beam_features(ranges, angles, 30.0)[1:])

    def test_a_scan_with_no_return_reads_finite(self):
        angles = _angles(64, 60.0)
        assert torch.isfinite(beam_features(torch.full((64,), 30.0), angles, 30.0, scan_normalised=True)).all()

    def test_the_network_reads_it_when_asked(self):
        ranges, angles = self._room()
        net = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, max_range_m=30.0,
                                 input_features="scan-norm").eval()
        seen = {}
        net.stem.register_forward_hook(lambda module, inputs, output: seen.update(features=inputs[0]))
        net(ranges[None])
        assert torch.equal(seen["features"], beam_features(ranges[None], angles, 30.0, scan_normalised=True))


class TestTheNormalisation:
    """Item 107 (f): every block normalised `GroupNorm(1, C)` -- over the channels *and every beam of the scan*, so each
    layer rescales each beam by the whole scene's statistics -- against ConvNeXt's own LayerNorm, per position over the
    channels (`norm="position"`). The scan-wide one stays the default, so every checkpoint on file reads the same."""

    @staticmethod
    def _reach(norm):
        """How many input beams beam 32's logit reads, by gradient, in a network whose kernels alone span a few beams."""
        torch.manual_seed(0)
        net = CalibrationNetwork(_angles(64, 60.0), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=0, kernel_size=3,
                                 max_range_m=30.0, aggregator=False, norm=norm).eval()
        x = torch.full((1, 64), 5.0, requires_grad=True)
        net(x)[0][0, 32].backward()
        return int((x.grad[0].abs() > 0).sum())

    def test_the_scan_wide_norm_reads_the_whole_scan(self):
        assert self._reach("scan") == 64

    def test_the_per_position_norm_reads_only_its_receptive_field(self):
        assert self._reach("position") < 64

    def test_the_per_position_norm_standardises_each_beam_over_its_channels(self):
        norm = ChannelNorm(4)
        x = torch.randn(2, 4, 7)
        y = norm(x)
        assert torch.allclose(y.mean(dim=1), torch.zeros(2, 7), atol=1e-5)
        assert torch.allclose(y.var(dim=1, unbiased=False), torch.ones(2, 7), atol=1e-3)

    def test_the_per_position_norm_is_its_formula_with_any_learnt_scale_and_shift(self):
        """Whatever kernel computes it, the norm stays `(x - mean) / sqrt(var + eps) * w + b` over the channels alone,
        so every checkpoint trained with it reads the same numbers."""
        torch.manual_seed(0)
        norm = ChannelNorm(6)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(6))
            norm.bias.copy_(torch.randn(6))
        x = torch.randn(3, 6, 11) * 5.0 + 2.0
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        expected = (x - mean) / (var + norm.eps).sqrt() * norm.weight[:, None] + norm.bias[:, None]
        torch.testing.assert_close(norm(x), expected, atol=1e-5, rtol=1e-5)

    def test_the_default_is_the_scan_wide_norm_every_checkpoint_was_trained_with(self):
        net = CalibrationNetwork(_angles(64, 60.0), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, max_range_m=30.0)
        assert isinstance(net.encoder[0][0].norm, torch.nn.GroupNorm)
        assert set(net.state_dict()) == set(CalibrationNetwork(_angles(64, 60.0), channels=(8, 16, 32), blocks=(1, 1, 1),
                                                               bottleneck_blocks=1, max_range_m=30.0, norm="position").state_dict())


class TestTheLocalLevel:
    """Item 104's arm L: a cutout-like branch -- the 1 m depth clip and a 1 m metric window -- sets each beam's logit, and
    the U-Net's logit is added with its mean over the scan removed, so whole-scan context can re-rank beams inside a
    scan but cannot raise or lower the scan as a whole: the level the locality measurement found moving between scans."""

    @staticmethod
    def _net(local_level=True, seed=0):
        torch.manual_seed(seed)
        return CalibrationNetwork(_angles(64, 60.0), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, max_range_m=30.0,
                                  local_level=local_level).eval()

    @staticmethod
    def _scans():
        wall = torch.full((64,), 4.0)
        legs = wall.clone()
        legs[20:23] = 2.0
        return torch.stack([wall, legs])

    def test_off_it_adds_no_weights(self):
        assert set(self._net(False).state_dict()) == set(CalibrationNetwork(_angles(64, 60.0), channels=(8, 16, 32), blocks=(1, 1, 1),
                                                                            bottleneck_blocks=1, max_range_m=30.0).state_dict())
        assert not any(k.startswith("local") for k in self._net(False).state_dict())

    def test_the_whole_scan_part_cannot_move_a_scan_s_level(self):
        net = self._net()
        with torch.no_grad():
            for p in net.local_head.parameters():
                p.zero_()
            logit = net(self._scans())[0]
        assert torch.allclose(logit.mean(dim=-1), torch.zeros(2), atol=1e-5)

    def test_the_logit_is_the_local_one_plus_the_centred_whole_scan_one(self):
        net = self._net()
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.zero_()
            logit = net(self._scans())[0]
            assert torch.allclose(logit, net.local_logit(self._scans()), atol=1e-6)

    def test_the_local_logit_reads_only_its_metric_window(self):
        """At 4 m the 1 m window spans about 15 beams of this fan; beams 45 and on are more than 2 m of arc from beam 10."""
        net, scans = self._net(), self._scans()
        moved = scans.clone()
        moved[:, 45:] = 1.5
        with torch.no_grad():
            assert torch.allclose(net.local_logit(scans)[:, 10], net.local_logit(moved)[:, 10], atol=1e-6)
            assert not torch.allclose(net(scans)[0][:, 10], net(moved)[0][:, 10], atol=1e-6), "the whole-scan part does see it"

    def test_the_votes_are_the_u_net_s(self):
        on, off = self._net(True), self._net(False)
        off.load_state_dict({k: v for k, v in on.state_dict().items() if not k.startswith("local")})
        with torch.no_grad():
            assert torch.equal(on(self._scans())[1], off(self._scans())[1])


def _pose(x, y, th):
    return torch.tensor([[x, y, th]], dtype=torch.float32)


class TestFrames:

    def test_sensor_to_world_uses_the_project_detection_frame(self):
        # detection frame: x right, y forward; robot at (1, 2) facing world +y
        pose = _pose(1.0, 2.0, math.pi / 2)
        pts = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
        assert sensor_to_world(pts, pose)[0].tolist() == [pytest.approx([1.0, 3.0], abs=1e-6), pytest.approx([2.0, 2.0], abs=1e-6)]

    def test_world_to_sensor_inverts_it(self):
        pose = _pose(0.4, -1.2, 2.3)
        pts = torch.tensor([[[0.3, 2.0], [-1.5, 0.7]]])
        assert torch.allclose(world_to_sensor(sensor_to_world(pts, pose), pose), pts, atol=1e-5)


# ---------------------------------------------------------------- slot bookkeeping: the rules of ARCHITECTURE.md section 3.4

def _rules(**kw):
    args = dict(capacity=4, floor=0.05, margin=0.1, fade_time_s=10.0, gain=0.1, gate_m=0.6, velocity_smoothing=0.1)
    args.update(kw)
    return SlotRules(**args)


def _step(slots, rules, pts=(), scores=(), dt=0.04):
    p = max(len(pts), 1)
    xy, s, valid = torch.zeros(1, p, 2), torch.zeros(1, p), torch.zeros(1, p, dtype=torch.bool)
    for i, (pt, sc) in enumerate(zip(pts, scores)):
        xy[0, i], s[0, i], valid[0, i] = torch.tensor(pt), sc, True
    return manage_slots(slots, xy, s, valid, torch.tensor([dt]), rules)


def _alive_values(slots):
    return sorted(slots.value[0][slots.alive[0]].tolist())


def _decay(dt, rules):
    return math.exp(-dt * math.log(1 / rules.floor) / rules.fade_time_s)


class TestSlotRules:

    def test_candidates_below_the_floor_never_spawn(self):
        r = _rules()
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0)], [0.04])
        assert slots.alive.sum() == 0

    def test_free_slots_go_to_the_strongest_candidates_first(self):
        r = _rules(capacity=2)
        slots, events = _step(initial_slots(1, r, 8), r, [(0, 0), (5, 0), (10, 0)], [0.2, 0.9, 0.5])
        assert _alive_values(slots) == pytest.approx([0.5, 0.9])
        assert sorted(events.source[0][events.source[0] >= 0].tolist()) == [1, 2]

    def test_a_candidate_inside_the_gate_updates_rather_than_spawns(self):
        r = _rules()
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0)], [0.5])
        slots, events = _step(slots, r, [(0.3, 0)], [0.8])
        k = int(slots.alive[0].nonzero()[0])
        assert slots.alive.sum() == 1 and bool(events.matched[0, k])
        assert slots.value[0, k].item() == pytest.approx(0.5 + 0.1 * (1 - 0.5) * 0.8)
        assert slots.position[0, k].tolist() == pytest.approx([0.3, 0.0])

    def test_a_candidate_matches_at_most_one_slot(self):
        r = _rules()
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0), (1.0, 0)], [0.5, 0.5])
        slots, _ = _step(slots, r, [(0.5, 0)], [0.5])
        assert slots.alive.sum() == 2
        assert _alive_values(slots)[0] < 0.5

    def test_an_unmatched_slot_decays_exponentially(self):
        r = _rules()
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0)], [0.5])
        slots, _ = _step(slots, r, dt=1.0)
        assert _alive_values(slots) == pytest.approx([0.5 * _decay(1.0, r)], rel=1e-5)

    def test_full_certainty_fades_to_the_floor_in_exactly_the_fade_time(self):
        r = _rules()
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0)], [1.0])
        slots, _ = _step(slots, r, dt=9.0)
        assert slots.alive.sum() == 1
        slots, _ = _step(slots, r, dt=2.0)
        assert slots.alive.sum() == 0

    def _full(self):
        r = _rules(capacity=2)
        slots, _ = _step(initial_slots(1, r, 8), r, [(0, 0), (5, 0)], [0.3, 0.6])
        return slots, r

    def test_a_clearly_stronger_candidate_replaces_the_weakest_slot(self):
        slots, r = self._full()
        slots, events = _step(slots, r, [(20, 0)], [0.9])
        assert _alive_values(slots) == pytest.approx([0.6 * _decay(0.04, r), 0.9], rel=1e-5)
        assert int((events.source[0] == 0).sum()) == 1

    def test_no_replacement_within_the_margin(self):
        slots, r = self._full()
        slots, _ = _step(slots, r, [(20, 0)], [0.35])
        assert _alive_values(slots) == pytest.approx([0.3 * _decay(0.04, r), 0.6 * _decay(0.04, r)], rel=1e-5)

    def test_a_slot_matched_this_step_is_never_replaced(self):
        slots, r = self._full()
        slots, _ = _step(slots, r, [(0.1, 0), (20, 0)], [0.06, 0.95])
        assert _alive_values(slots) == pytest.approx([0.3 + 0.1 * 0.7 * 0.06, 0.95], rel=1e-5)

    def test_a_long_tracked_person_survives_a_phantom_flicker(self):
        r = _rules(capacity=1)
        slots = initial_slots(1, r, 8)
        for _ in range(60):
            slots, _ = _step(slots, r, [(0, 0)], [0.9])
        slots, _ = _step(slots, r, dt=0.5)
        slots, _ = _step(slots, r, [(10, 0)], [0.3])
        assert slots.position[0, 0].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)

    def test_velocity_is_learned_from_matches_and_used_to_predict(self):
        r = _rules()
        slots = initial_slots(1, r, 8)
        for i in range(60):
            slots, _ = _step(slots, r, [(0.04 * i, 0)], [0.9])          # 1 m/s along x
        assert slots.velocity[0, 0].tolist() == pytest.approx([1.0, 0.0], abs=0.02)
        x_last = slots.position[0, 0, 0].item()
        slots, _ = _step(slots, r, dt=0.5)
        assert slots.position[0, 0, 0].item() == pytest.approx(x_last + 0.5, abs=0.02)

    def test_streams_in_a_batch_do_not_interact(self):
        r = _rules(capacity=3)
        g = torch.Generator().manual_seed(3)
        both = initial_slots(2, r, 8)
        alone = [initial_slots(1, r, 8), initial_slots(1, r, 8)]
        for _ in range(30):
            xy = torch.rand(2, 5, 2, generator=g) * 4
            s = torch.rand(2, 5, generator=g)
            valid = torch.rand(2, 5, generator=g) > 0.3
            dt = torch.full((2,), 0.04)
            both, _ = manage_slots(both, xy, s, valid, dt, r)
            for b in range(2):
                alone[b], _ = manage_slots(alone[b], xy[b:b + 1], s[b:b + 1], valid[b:b + 1], dt[b:b + 1], r)
        for b in range(2):
            assert torch.equal(both.alive[b], alone[b].alive[0])
            assert torch.allclose(both.value[b], alone[b].value[0])
            assert torch.allclose(both.position[b], alone[b].position[0])


# ---------------------------------------------------------------- the learned object memory

def _memory_inputs(g, batch=2, p=6):
    xy = torch.rand(batch, p, 2, generator=g) * torch.tensor([6.0, 6.0]) - torch.tensor([3.0, 0.0])
    score = torch.rand(batch, p, generator=g) * 0.98 + 0.01
    valid = torch.rand(batch, p, generator=g) > 0.2
    return xy, score, valid


class TestObjectMemory:

    def _run(self, model, steps, seed=0, batch=2):
        g = torch.Generator().manual_seed(seed)
        slots = model.initial_state(batch)
        outs = []
        for t in range(steps):
            xy, score, valid = _memory_inputs(g, batch)
            out = model.step(xy, score, valid, torch.tensor([[0.02 * t, 0.0, 0.01 * t]] * batch), torch.full((batch,), 0.04), slots)
            slots = out.slots
            outs.append((out, score, valid))
        return outs

    def test_a_step_says_which_slot_backs_each_candidate(self):
        """Diagnosing the memory needs the association observable: a rescored candidate's score rests on the slot matched to
        it, so diagnosing the memory's phantoms means reading that slot's age -- and the phantom audit established that 99.997% of
        the person-free phantoms are rescored candidates rather than coasting reports, so every one of them has one."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)

        for out, _, valid in self._run(model, 8):
            assert out.events.match_index.shape == out.slots.alive.shape
            matched = out.events.matched
            assert (out.events.match_index[matched] >= 0).all()
            assert (out.events.match_index[matched] < valid.shape[1]).all()
            assert not matched[~out.slots.alive].any()      # a dead slot matches nothing

    def test_the_slot_backing_a_candidate_carries_its_age(self):
        """Age is the quantity a creation or confirmation rule is written against."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)

        outs = self._run(model, 10)
        out = outs[-1][0]
        backed = out.events.matched & out.slots.alive

        assert out.slots.age_s[backed].min() >= 0.0
        assert out.slots.age_s[backed].max() > 0.0          # by frame 10 some slot has aged

    def test_untrained_rescoring_reproduces_the_detector_scores(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        for out, score, valid in self._run(model, 12):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_untrained_slots_report_nobody(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        for out, _, _ in self._run(model, 12):
            assert (torch.sigmoid(out.slot_logit)[out.coasting] < 1e-3).all()

    def test_a_reset_clears_one_stream_and_leaves_the_other(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        g = torch.Generator().manual_seed(1)
        slots = model.initial_state(2)
        for _ in range(5):
            xy, score, valid = _memory_inputs(g)
            xy, score, valid = xy[:1].expand(2, -1, -1), score[:1].expand(2, -1), valid[:1].expand(2, -1)
            slots = model.step(xy, score, valid, torch.zeros(2, 3), torch.full((2,), 0.04), slots).slots
        xy, score, valid = _memory_inputs(g)
        xy, score, valid = xy[:1].expand(2, -1, -1), score[:1].expand(2, -1), valid[:1].expand(2, -1)
        pose, dt = torch.zeros(2, 3), torch.full((2,), 0.04)
        reset = model.step(xy, score, valid, pose, dt, slots, reset=torch.tensor([True, False]))
        kept = model.step(xy, score, valid, pose, dt, slots)
        fresh = model.step(xy[:1], score[:1], valid[:1], pose[:1], dt[:1], model.initial_state(1))
        assert torch.equal(reset.slots.alive[0], fresh.slots.alive[0])
        assert torch.allclose(reset.slots.state[0], fresh.slots.state[0], atol=1e-6)
        assert torch.equal(reset.slots.alive[1], kept.slots.alive[1])
        assert torch.allclose(reset.slots.state[1], kept.slots.state[1], atol=1e-6)

    def test_gradients_reach_matching_exchange_and_recurrence_once_the_gates_open(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        with torch.no_grad():
            model.rescore_gate.fill_(1.0)
        loss = sum(out.candidate_logit[valid].sum() + out.slot_logit.sum() for out, _, valid in self._run(model, 6))
        loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
        for part in ("match", "exchange", "decay"):
            assert any(g.abs().sum() > 0 for name, g in grads.items() if part in name), part

    def test_candidate_features_reach_the_rescoring_once_the_gate_opens(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, feature_dim=6)
        g = torch.Generator().manual_seed(2)
        xy, score, valid = _memory_inputs(g)
        pose, dt = torch.zeros(2, 3), torch.full((2,), 0.04)
        a = torch.randn(2, 6, 6, generator=g)
        closed = model.step(xy, score, valid, pose, dt, model.initial_state(2), cand_features=a)
        assert torch.allclose(torch.sigmoid(closed.candidate_logit)[valid], score[valid], atol=1e-5)
        with torch.no_grad():
            model.rescore_gate.fill_(1.0)
        with_a = model.step(xy, score, valid, pose, dt, model.initial_state(2), cand_features=a)
        with_b = model.step(xy, score, valid, pose, dt, model.initial_state(2), cand_features=a + 1.0)
        assert not torch.allclose(with_a.candidate_logit, with_b.candidate_logit)

    def test_without_the_scalar_gate_rescoring_still_starts_silent(self):
        # T1: the same "untrained stage 3 is exactly stage 2" property, from a zero-initialised last layer
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, rescore_gate=False)
        assert model.rescore_gate is None
        for out, score, valid in self._run(model, 8):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_the_scalar_gate_starves_the_rescoring_head_of_gradient_and_dropping_it_does_not(self):
        """Why T1 exists: with `delta = gate * mlp(...)` and `gate` starting at zero, the head's own gradient is scaled by zero, so
        the run's first steps train the scalar alone -- it stayed at +0.03 to +0.05 through step 3a."""
        def head_gradient(**kwargs):
            torch.manual_seed(0)
            model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, **kwargs)
            sum(out.candidate_logit[valid].sum() for out, _, valid in self._run(model, 3)).backward()
            return sum(p.grad.abs().sum().item() for p in model.rescore.parameters())

        assert head_gradient() == pytest.approx(0.0, abs=1e-9)
        assert head_gradient(rescore_gate=False) > 0.0

    def test_a_rescoring_limit_bounds_the_correction_both_ways(self):
        # O1: the signed correction is what shifted the whole score distribution down
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, rescore_gate=False, rescore_limit=3.0)
        for out, score, valid in self._run(model, 4):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)
        with torch.no_grad():                                   # a trained head, with weights far larger than it would reach
            for p in model.rescore.parameters():
                p.copy_(torch.randn_like(p) * 20.0)
        for out, score, valid in self._run(model, 4):
            shift = (out.candidate_logit - torch.logit(score.clamp(1e-6, 1 - 1e-6)))[valid]
            assert shift.abs().max() <= 3.0 + 1e-5
            assert shift.abs().max() > 1.0                      # and the limit binds rather than silencing the head

    def test_in_sensor_coordinates_a_static_object_drifts_as_the_robot_moves(self):
        """Room coordinates are the design's central claim -- a chair keeps zero velocity because the
        slot stays put while the robot moves. The ablation keeps slots in the sensor frame, where the same chair appears to move."""
        # the robot drives 0.2 m forward in 0.1 s, so the same static object is 0.2 m nearer in its own frame -- small enough that
        # association still holds either way, which is what isolates the frame from the gate
        score, valid = torch.full((1, 1), 0.9), torch.ones(1, 1, dtype=torch.bool)
        frames = ((torch.tensor([[[0.0, 4.0]]]), torch.zeros(1, 3)), (torch.tensor([[[0.0, 3.8]]]), torch.tensor([[0.2, 0.0, 0.0]])))
        out = {}
        for name, room in (("room", True), ("sensor", False)):
            torch.manual_seed(0)
            model = ObjectMemory(SlotRules(capacity=8), dim=32, heads=4, room_frame=room)
            slots = model.initial_state(1)
            for xy, pose in frames:
                slots = model.step(xy, score, valid, pose, torch.full((1,), 0.1), slots).slots
            out[name] = slots.velocity.norm(dim=-1).max().item()
        assert out["room"] == pytest.approx(0.0, abs=1e-6)    # the object stands still in the room
        assert out["sensor"] > 0.1                            # and appears to move in the sensor frame

    def test_the_latest_score_rule_replaces_the_accumulated_value(self):
        """D2: a slot is held by accumulated value, so a person hidden for a moment keeps their slot; the ablation ranks on the
        latest score instead."""
        xy, score, valid = torch.tensor([[[0.0, 4.0]]]), torch.full((1, 1), 0.8), torch.ones(1, 1, dtype=torch.bool)
        values = {}
        for name, latest in (("accumulate", False), ("latest", True)):
            torch.manual_seed(0)
            model = ObjectMemory(SlotRules(capacity=8, latest_value=latest), dim=32, heads=4)
            slots = model.initial_state(1)
            for _ in range(3):
                slots = model.step(xy, score, valid, torch.zeros(1, 3), torch.full((1,), 0.04), slots).slots
            values[name] = slots.value.max().item()
        # a slot is created at the candidate's score either way; from then on the rule decides
        assert values["latest"] == pytest.approx(0.8, abs=1e-5)
        assert values["accumulate"] > 0.8                    # it climbs towards certainty rather than copying the score

    def test_a_fixed_decay_removes_the_learned_one(self):
        """D3: the selective recurrence decays each slot at a learned, input-dependent rate; the ablation gives every slot one
        fixed time constant, which is verified by the parameters it removes."""
        torch.manual_seed(0)
        learned = ObjectMemory(SlotRules(capacity=8), dim=32, heads=4)
        torch.manual_seed(0)
        fixed = ObjectMemory(SlotRules(capacity=8), dim=32, heads=4, fixed_decay_s=8.0)
        assert fixed.decay is None and learned.decay is not None
        removed = sum(p.numel() for p in learned.decay.parameters()) + learned.decay_bias.numel()
        assert sum(p.numel() for p in learned.parameters()) - sum(p.numel() for p in fixed.parameters()) == removed
        for out, score, valid in TestObjectMemory()._run(fixed, 6):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_learning_the_value_rule_gives_its_constants_a_gradient(self):
        """D4 (the question of 2026-09-20): the bookkeeping is a fixed rule under `no_grad`, so the loss cannot shape it. With
        `learn_value` the two constants of the value rule become parameters that the loss can reach."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=8), dim=32, heads=4, learn_value=True, rescore_gate=False)
        names = dict(model.named_parameters())
        assert "value_gain" in names and "value_fade" in names
        with torch.no_grad():                                # a trained rescoring head: at init its last layer is zero, which stops
            model.rescore[-1].weight.normal_(0.0, 0.1)       # every gradient from reaching what the head reads, value included
        # one candidate held still, then absent for a frame, then back: the slot is created, matched (gain), faded (fade), matched
        here, gone = torch.tensor([[[0.0, 4.0]]]), torch.tensor([[[0.0, 4.0]]])
        present, absent = torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.bool)
        slots, loss = model.initial_state(1), 0.0
        for xy, valid in ((here, present), (here, present), (gone, absent), (here, present)):
            out = model.step(xy, torch.full((1, 1), 0.8), valid, torch.zeros(1, 3), torch.full((1,), 0.2), slots)
            slots, loss = out.slots, loss + out.candidate_logit.sum()
        loss.backward()
        assert names["value_gain"].grad is not None and names["value_gain"].grad.abs().sum() > 0
        assert names["value_fade"].grad is not None and names["value_fade"].grad.abs().sum() > 0

    def test_the_value_rule_is_a_fixed_rule_by_default(self):
        model = ObjectMemory(SlotRules(capacity=8), dim=32, heads=4)
        assert not any(name.startswith("value_") for name, _ in model.named_parameters())

    def test_without_the_exchange_its_parameters_are_gone_and_rescoring_still_starts_silent(self):
        """E6: the slot-to-slot self-attention is one of the three learned mechanisms, has never been
        ablated, and is the design's only O(K^2) term."""
        torch.manual_seed(0)
        full = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        torch.manual_seed(0)
        without = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, exchange=False)
        assert without.exchange is None and without.exchange_norm is None
        removed = sum(p.numel() for p in full.exchange.parameters()) + sum(p.numel() for p in full.exchange_norm.parameters())
        assert sum(p.numel() for p in full.parameters()) - sum(p.numel() for p in without.parameters()) == removed
        for out, score, valid in self._run(without, 6):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_without_learned_matching_the_bookkeeping_still_carries_candidates_into_the_slots(self):
        """E7: with the cross-attention gone, a slot reads only the candidate the hand-coded association gave it. The point is that
        candidate information must still reach the slot state, or the ablation would be testing something else."""
        torch.manual_seed(0)
        full = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, feature_dim=6)
        torch.manual_seed(0)
        without = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, feature_dim=6, learned_match=False)
        assert without.match is None
        removed = sum(p.numel() for p in full.match.parameters())
        assert sum(p.numel() for p in full.parameters()) - sum(p.numel() for p in without.parameters()) == removed

        g = torch.Generator().manual_seed(5)
        xy, score, valid = _memory_inputs(g)
        pose, dt = torch.zeros(2, 3), torch.full((2,), 0.04)
        features = torch.randn(2, 6, 6, generator=g)
        first = without.step(xy, score, valid, pose, dt, without.initial_state(2), cand_features=features)
        second = without.step(xy, score, valid, pose, dt, without.initial_state(2), cand_features=features + 2.0)
        assert not torch.allclose(first.slots.state, second.slots.state)

    def test_without_recurrence_only_the_bookkeeping_reaches_the_rescoring(self):
        """E10: with no slot state, the head sees a candidate and the statistics of the slot the hand-coded
        association gave it -- value, age, time since match, displacement, speed, hit rate. If that matches the full model, the
        memory is a tracker with a learned scorer rather than a learned memory."""
        torch.manual_seed(0)
        plain = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, recurrent=False)
        for name in ("spawn", "match", "exchange", "exchange_norm", "update", "decay", "recall"):
            assert getattr(plain, name) is None, name
        assert plain.decay_bias is None
        torch.manual_seed(0)
        full = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)
        assert sum(p.numel() for p in plain.parameters()) < sum(p.numel() for p in full.parameters()) / 2
        for out, score, valid in self._run(plain, 6):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_without_recurrence_the_slot_statistics_still_move_the_scores(self):
        """The ablation must still be a memory of something: a slot that has been tracked for a while has to score differently
        from one just created, or the arm would be testing an empty head."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, recurrent=False)
        with torch.no_grad():                                  # a trained head, so the gate is not what silences it
            model.rescore[-1].weight.normal_(0.0, 0.5)
            model.rescore_gate.fill_(1.0)
        xy, score = torch.tensor([[[0.0, 4.0]]]), torch.full((1, 1), 0.8)
        valid, pose, dt = torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 3), torch.full((1,), 0.2)
        slots = model.initial_state(1)
        first = model.step(xy, score, valid, pose, dt, slots)   # the slot is created this frame
        slots = first.slots
        for _ in range(8):                                     # the same person, tracked for eight more frames
            out = model.step(xy, score, valid, pose, dt, slots)
            slots = out.slots
        assert not torch.allclose(first.candidate_logit, out.candidate_logit, atol=1e-4)

    def test_decay_times_start_spread_over_the_short_and_long_horizons(self):
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, decay_init_s=(1.0, 60.0))
        times = 1.0 / torch.nn.functional.softplus(model.decay_bias)
        assert times.min().item() == pytest.approx(1.0, rel=1e-3)
        assert times.max().item() == pytest.approx(60.0, rel=1e-3)


# ---------------------------------------------------------------- stages 1-2: the calibration network

def _small_network():
    torch.manual_seed(0)
    return CalibrationNetwork(_angles(48), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1).eval()


def _scans(frames, n=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(frames, n, generator=g) * 4 + 1


class TestCalibrationNetwork:

    def test_readings_beyond_the_range_limit_are_the_same_as_no_return(self):
        """`max_range_m` is the model's configurable range: past it, a real return and a missing one are indistinguishable."""
        ranges = _scans(3)
        far, missing = ranges.clone(), ranges.clone()
        far[:, 10] = 14.0
        missing[:, 10] = float("inf")
        with torch.no_grad():
            short = _small_network()
            assert torch.allclose(short(far)[0], short(missing)[0])
            torch.manual_seed(0)
            long = CalibrationNetwork(_angles(48), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, max_range_m=20.0).eval()
            assert not torch.allclose(long(far)[0], long(missing)[0])

    def test_frames_in_a_batch_do_not_see_each_other(self):
        ranges = _scans(4)
        with torch.no_grad():
            together = _small_network()(ranges)
            alone = [_small_network()(ranges[i:i + 1]) for i in range(4)]
        for i, single in enumerate(alone):
            for got, want in zip(single, together, strict=True):
                assert torch.allclose(got[0], want[i], atol=1e-5)


# ---------------------------------------------------------------- feedback: memory drawn into stage 2's bottleneck

class TestStage2WithoutTime:
    """The coarse temporal convolution was removed 2026-10-08 (end to end it lost 0.87 pp). Every stage-3 result
    rests on no-temporal checkpoints, whose one-lag `coarse.conv` was a plain 3-tap convolution across bottleneck sectors; it is now
    `context`, and such a checkpoint must load into today's network and compute exactly what it did. The fixture was written by the
    code at commit e76aa94 (`tests/fixtures/make_no_temporal_stage2.py`). A checkpoint whose convolution read past frames cannot be
    carried over, and the error says where the code that can still run it lives."""

    FIXTURE = Path(__file__).parent / "fixtures" / "no_temporal_stage2.pt"

    def _net(self, saved, prior_channels):
        net = CalibrationNetwork(saved["angles"], channels=(4, 8, 16), blocks=(1, 1, 1), bottleneck_blocks=1, expansion=2, prior_channels=prior_channels).eval()
        load_calibration_weights(net, saved["plain" if not prior_channels else "with_prior"]["state"])
        return net

    def test_a_no_temporal_checkpoint_from_before_the_removal_computes_exactly_what_it_did(self):
        saved = torch.load(self.FIXTURE, weights_only=False)
        with torch.no_grad():
            got = self._net(saved, 0)(saved["ranges"])
        for g, want in zip(got, (saved["plain"]["logit"], saved["plain"]["votes"], saved["plain"]["features"]), strict=True):
            assert torch.equal(g, want)

    def test_so_does_one_with_a_trained_memory_prior(self):
        saved = torch.load(self.FIXTURE, weights_only=False)
        with torch.no_grad():
            got = self._net(saved, 2)(saved["ranges"], saved["prior"])
        for g, want in zip(got, (saved["with_prior"]["logit"], saved["with_prior"]["votes"], saved["with_prior"]["features"]), strict=True):
            assert torch.equal(g, want)

    def test_a_checkpoint_whose_convolution_read_past_frames_is_refused_with_where_to_run_it(self):
        state = {k: v.clone() for k, v in _small_network().state_dict().items()}
        c2 = state["context.weight"].shape[0]
        del state["context.weight"], state["context.bias"]
        state["coarse.conv.weight"], state["coarse.conv.bias"] = torch.randn(c2, 5 * c2 + 4 * 3, 3), torch.randn(c2)
        with pytest.raises(ValueError, match="e76aa94"):
            load_calibration_weights(_small_network(), state)

    def test_one_scan_in_needs_no_pose_and_no_state(self):
        logit, votes, features = _small_network()(_scans(2))
        assert logit.shape == (2, 48) and votes.shape == (2, 48, 2) and features.shape == (2, 8, 48)


class TestAttributionArms:
    """Two of the arms that test why stage 2 beats LFE: LFE's input alone, and LFE's widths. Each is a
    constructor option; the default network is pinned by the fixture above."""

    def test_the_lfe_input_is_lfe_s_own_normalisation(self):
        ranges = torch.tensor([[0.05, 0.2, 0.7, 4.0, 9.99, 10.0, 61.0, math.inf]])
        got = lfe_features(ranges, 10.0)
        assert got.shape == (1, 1, 8)
        assert np.allclose(got[:, 0].numpy(), _normalize_scan(ranges.numpy()), atol=1e-7)

    def test_a_missing_return_reads_as_far_whatever_its_encoding(self):
        assert torch.equal(lfe_features(torch.tensor([0.0, -1.0, math.nan, math.inf, 61.0]), 10.0), torch.zeros(1, 5))

    def test_the_lfe_input_network_reads_one_channel(self):
        net = CalibrationNetwork(_angles(48), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, input_features="lfe").eval()
        assert net.stem.in_channels == 1 and _small_network().stem.in_channels == N_BEAM_FEATURES
        logit, votes, _ = net(_scans(2))
        assert logit.shape == (2, 48) and votes.shape == (2, 48, 2)

    def test_an_unknown_input_is_refused(self):
        with pytest.raises(ValueError, match="input_features"):
            CalibrationNetwork(_angles(48), input_features="raw")

    def test_lfe_s_widths_give_the_parameter_count_the_arm_was_planned_at(self):
        assert sum(p.numel() for p in CalibrationNetwork(_angles(720)).parameters()) == 976_707
        assert sum(p.numel() for p in CalibrationNetwork(_angles(720), channels=(8, 16, 32)).parameters()) == 63_891


class TestLegacyCheckpoints:
    """Checkpoints trained before 2026-09-17 carry an 11-channel stem, whose third input was the validity channel, followed by a
    1x1 fine convolution. With one fine tap (`--fine-lags 0`: the no-fine and static arms) both are linear 1x1 convolutions with
    nothing between them, and on FROG's clamped input the validity channel was always 1, so the pair folds exactly into the new
    10-channel stem. More than one tap read past frames and cannot be folded."""

    def _legacy_state(self, taps):
        net = _small_network()
        torch.manual_seed(3)
        state = {k: v.clone() for k, v in net.state_dict().items()}
        c0 = state["stem.weight"].shape[0]
        state["stem.weight"] = torch.randn(c0, N_BEAM_FEATURES + 1, 1)
        state["stem.bias"] = torch.randn(c0)
        state["fine.conv.weight"] = torch.randn(c0, c0 * taps, 1)
        state["fine.conv.bias"] = torch.randn(c0)
        return net, state

    def test_a_one_tap_checkpoint_folds_exactly(self):
        net, state = self._legacy_state(taps=1)
        features = beam_features(_scans(1), _angles(48))                              # [1, 10, 48]
        legacy_input = torch.cat([features[:, :2], torch.ones_like(features[:, :1]), features[:, 2:]], dim=1)
        stem = torch.nn.functional.conv1d(legacy_input, state["stem.weight"], state["stem.bias"])
        want = torch.nn.functional.conv1d(stem, state["fine.conv.weight"], state["fine.conv.bias"])
        load_calibration_weights(net, state)
        with torch.no_grad():
            assert torch.allclose(net.stem(features), want, atol=1e-4)
        assert not any(k.startswith("fine.") for k in fold_legacy_calibration(state))

    def test_a_multi_tap_checkpoint_is_refused(self):
        net, state = self._legacy_state(taps=3)
        with pytest.raises(ValueError, match="fine"):
            load_calibration_weights(net, state)

    def test_a_current_checkpoint_is_untouched(self):
        state = _small_network().state_dict()
        assert fold_legacy_calibration(state) is state


class TestCalibrationDropout:
    """Dropout is opt-in: off by default, on the head's input only, and parameter-free."""

    def _net(self, dropout):
        torch.manual_seed(0)
        return CalibrationNetwork(_angles(48), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, dropout=dropout)

    def test_the_default_leaves_train_and_eval_identical(self):
        net, ranges = self._net(0.0), _scans(6)
        with torch.no_grad():
            net.train()
            trained = net(ranges)
            net.eval()
            evaluated = net(ranges)
        for got, want in zip(trained, evaluated):
            assert torch.allclose(got, want, atol=1e-6)

    def test_it_perturbs_the_logits_in_train_mode_and_never_in_eval(self):
        net, ranges = self._net(0.5), _scans(6)
        with torch.no_grad():
            net.train()
            first, second = net(ranges)[0], net(ranges)[0]
            net.eval()
            once, twice = net(ranges)[0], net(ranges)[0]
        assert not torch.allclose(first, second)
        assert torch.allclose(once, twice)

    def test_the_decoder_features_stage_3_pools_are_never_dropped(self):
        net, ranges = self._net(0.5), _scans(6)
        net.train()
        with torch.no_grad():
            assert torch.allclose(net(ranges)[2], net(ranges)[2])

    def test_it_adds_no_parameters_so_existing_checkpoints_still_load(self):
        assert set(self._net(0.5).state_dict()) == set(self._net(0.0).state_dict())
        self._net(0.5).load_state_dict(_small_network().state_dict())


class TestFreeRangeProfile:
    """S2: the nearest thing the laser actually saw, per angular sector -- the evidence a coasting slot is or is not occluded."""

    def test_it_keeps_the_nearest_return_in_each_sector(self):
        ranges = torch.tensor([[3.0, 2.0, 5.0, 4.0, 9.0, 8.0]])           # three sectors of two beams
        assert free_range_profile(ranges, sectors=3, max_range_m=30.0)[0].tolist() == pytest.approx([2.0, 4.0, 8.0])

    def test_a_missing_return_counts_as_nothing_there_rather_than_as_an_obstacle(self):
        # FROG writes +inf and 61.0 m for "no return"; read literally, a minimum would make them the nearest obstacle
        ranges = torch.tensor([[float("inf"), 61.0, 0.0, -1.0]])
        assert free_range_profile(ranges, sectors=2, max_range_m=30.0)[0].tolist() == pytest.approx([30.0, 30.0])

    def test_one_real_return_beside_missing_ones_still_wins_its_sector(self):
        ranges = torch.tensor([[float("inf"), 4.0, 61.0, 61.0]])
        assert free_range_profile(ranges, sectors=2, max_range_m=30.0)[0].tolist() == pytest.approx([4.0, 30.0])

    def test_every_sector_is_covered_once(self):
        ranges = torch.arange(1, 13, dtype=torch.float32)[None]
        assert free_range_profile(ranges, sectors=4, max_range_m=30.0).shape == (1, 4)


class TestVisibilityFeature:
    """S2: is a coasting slot hidden behind something, or standing in space the laser saw straight through?"""

    def test_a_slot_behind_a_nearer_return_reads_as_occluded(self):
        # slot 5 m straight ahead, something at 2 m in the same sector: the person could plausibly still be there
        free = torch.full((1, 6), 30.0)
        free[0, 3] = 2.0
        assert visibility_feature(torch.tensor([[[0.0, 5.0]]]), free, _angles(48), sectors=6, scale=2.0)[0, 0].item() < 0

    def test_a_slot_the_laser_saw_past_reads_as_free_space(self):
        # the beam reached 9 m through the slot's own position, so nobody is standing there
        assert visibility_feature(torch.tensor([[[0.0, 5.0]]]), torch.full((1, 6), 9.0), _angles(48), sectors=6, scale=2.0)[0, 0].item() > 0

    def test_it_saturates_rather_than_growing_without_bound(self):
        near = visibility_feature(torch.tensor([[[0.0, 5.0]]]), torch.full((1, 6), 0.01), _angles(48), 6, 2.0)
        far = visibility_feature(torch.tensor([[[0.0, 5.0]]]), torch.full((1, 6), 300.0), _angles(48), 6, 2.0)
        assert near[0, 0].item() == pytest.approx(-1.0) and far[0, 0].item() == pytest.approx(1.0)

    def test_a_slot_outside_the_field_of_view_reads_as_nothing_known(self):
        behind = torch.tensor([[[0.0, -4.0]]])
        assert visibility_feature(behind, torch.full((1, 6), 30.0), _angles(48), sectors=6, scale=2.0)[0, 0].item() == 0.0


class TestMemoryWithVisibility:
    """S2: the feature reaches the heads, and switching it off leaves the model exactly as it was."""

    def _model(self, **kw):
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, **kw)

    def test_the_statistics_vector_is_one_wider_and_the_heads_follow(self):
        # The coasting head reads the statistics, so it is the probe -- opt in, since it left the architecture when its ablation cost nothing.
        on, off = self._model(visibility=True, coast=True), self._model(coast=True)
        assert on.coast.in_features == off.coast.in_features + 1
        assert on.statistics.in_features == off.statistics.in_features + 1

    def test_it_refuses_to_run_without_the_free_range_it_needs(self):
        model = self._model(visibility=True)
        with pytest.raises(ValueError, match="free_range"):
            TestObjectMemory()._run(model, 1)

    def test_the_default_model_is_untouched(self):
        # the flag must not perturb any existing checkpoint's shape or numbers
        off = self._model(coast=True)
        assert off.coast.in_features == 32 + 8
        for out, score, valid in TestObjectMemory()._run(off, 4):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)


class TestRescoringOff:
    """With the correction gone, the memory's only route to the loss is the prior it draws into stage 2."""

    def _model(self, **kw):
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, **kw)

    def test_the_candidate_keeps_its_own_logit_exactly(self):
        # not "close to": with no correction term there is nothing to add, so the equality is exact bar the logit round trip
        model = self._model(rescore=False)
        for out, score, valid in TestObjectMemory()._run(model, 8):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-6)

    def test_it_holds_no_rescoring_parameters(self):
        off, on = self._model(rescore=False), self._model()
        assert off.rescore is None and off.rescore_gate is None
        assert not [name for name, _ in off.named_parameters() if name.startswith("rescore")]
        assert [name for name, _ in on.named_parameters() if name.startswith("rescore")]
        assert sum(p.numel() for p in off.parameters()) < sum(p.numel() for p in on.parameters())

    def test_the_slots_and_the_coasting_head_are_untouched(self):
        # only the rescoring path goes; everything the memory is for still has to run
        off = self._model(rescore=False)
        outs = TestObjectMemory()._run(off, 8)
        assert any(out.slots.alive.any() for out, _, _ in outs)
        assert all(torch.isfinite(out.slot_logit).all() for out, _, _ in outs)

    def test_a_gate_is_never_created_even_when_one_is_asked_for(self):
        assert self._model(rescore=False, rescore_gate=True).rescore_gate is None


class TestRenderPrior:

    def test_live_slots_mark_their_sector_with_value_and_person_probability(self):
        angles = _angles(48)                        # 6 sectors of 30 degrees, from -90
        xy = torch.tensor([[[0.0, 2.0], [0.0, 3.0], [0.0, -2.0], [-2.0, 0.1], [0.0, 2.5]]])
        # ahead; ahead again (weaker value, stronger person); behind the sensor; far left; ahead but dead
        value = torch.tensor([[0.8, 0.3, 0.9, 0.5, 1.0]])
        person = torch.tensor([[0.6, 0.7, 0.9, 0.4, 1.0]])
        alive = torch.tensor([[True, True, True, True, False]])
        prior = render_prior(xy, value, person, alive, angles, sectors=6)
        assert prior.shape == (1, 2, 6)
        assert prior[0, 0].tolist() == pytest.approx([0, 0, 0, 0.8, 0, 0.5])      # the strongest slot per sector
        assert prior[0, 1].tolist() == pytest.approx([0, 0, 0, 0.7, 0, 0.4])


class TestCalibrationPrior:

    def _with_prior(self):
        torch.manual_seed(1)
        return CalibrationNetwork(_angles(48), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, prior_channels=2).eval()

    def test_a_trained_network_loaded_with_prior_channels_is_unchanged_until_they_are_trained(self):
        base = _small_network()
        net = self._with_prior()
        load_calibration_weights(net, base.state_dict())
        ranges = _scans(10)
        prior = torch.rand(10, 2, 6)
        with torch.no_grad():
            for got, want in zip(net(ranges, prior), base(ranges), strict=True):
                assert torch.allclose(got, want, atol=1e-6)


class TestCoastingAblation:
    """does the coasting head earn its parameters?

    It is the mechanism that lets a slot report a person no candidate covers, and the measurements say it almost never
    does: **0.0012 / 0.0000 / 0.0020 times per scored frame** on the populated split -- one seed emits nothing at all --
    and the phantom audit found **2 / 0 / 0** reports across all 72,533 person-free frames at the operating threshold, with zero at
    0.5 and 0.9. A paper should not describe a mechanism that never acts, so either removing it costs nothing, which is a
    result, or it costs something, which is the defence.

    Ablating it means removing the head's parameters *and* the reports, not merely zeroing its loss: a weight of zero
    stops it training while leaving it free to fire at inference.
    """

    def test_the_ablated_memory_does_not_carry_the_heads_parameters(self):
        torch.manual_seed(0)
        with_head = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, coast=True)
        without = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4)

        assert sum(p.numel() for p in without.parameters()) < sum(p.numel() for p in with_head.parameters())
        assert not any("coast" in name for name, _ in without.named_parameters())

    def test_no_slot_ever_reports_a_person_no_candidate_covers(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, coast=False)

        for out, _, _ in TestObjectMemory()._run(model, 12):
            assert not out.coasting.any()

    def test_the_slot_logit_stays_silent_so_nothing_could_be_reported(self):
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, coast=False)

        for out, _, _ in TestObjectMemory()._run(model, 8):
            assert (torch.sigmoid(out.slot_logit) < 1e-3).all()

    def test_rescoring_is_untouched_by_the_ablation(self):
        """The ablation must remove the coasting head and nothing else -- the rescoring is the memory's other output."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, coast=False)

        for out, score, valid in TestObjectMemory()._run(model, 12):
            assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_asking_for_the_head_restores_it(self):
        """Removed from the architecture, kept reachable: every number published before 2026-10-16 was produced with it."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, coast=True)

        assert any("coast" in name for name, _ in model.named_parameters())


class TestMetricOffsets:
    """a first layer that reads a fixed width **in metres** instead of a fixed number of beams.

    A person 0.8 m wide subtends 42 beams at 2 m and 9 at 9 m, so a fixed 7-beam kernel is correct at exactly one range
    and wrong everywhere else -- which is what Tier 0's 1-NN probe measured when it priced the adaptive angular window at
    **+2.5 pp**, with the advantage **purely long-range**: +4.9 pp at 8-10 m, zero at 4 m. DROW gets this for free because
    its cutout is resampled per beam; a full-scan network has to be given it.

    The feature arm shifted the prior against input-*feature* changes -- swapping our ten channels for LFE's measured
    nothing. This is not that: it changes which beams the first layer reads, not what each beam says.
    """

    STEP = np.pi / 720          # FROG's angular increment, one beam

    def test_the_window_is_a_fixed_width_in_metres_so_it_shrinks_with_range(self):
        near = metric_offsets(torch.tensor([[2.0]]), self.STEP, width_m=1.66, samples=9)
        far = metric_offsets(torch.tensor([[8.0]]), self.STEP, width_m=1.66, samples=9)

        assert near[0, 0].abs().max() > 3 * far[0, 0].abs().max()

    def test_the_span_matches_the_angle_the_width_subtends(self):
        """Half-width 0.83 m at 4 m subtends atan(0.83/4) radians, which is that many beams at this increment."""
        offsets = metric_offsets(torch.tensor([[4.0]]), self.STEP, width_m=1.66, samples=11)

        assert offsets[0, 0].max().item() == pytest.approx(np.arctan(0.83 / 4.0) / self.STEP, rel=1e-5)
        assert offsets[0, 0].min().item() == pytest.approx(-np.arctan(0.83 / 4.0) / self.STEP, rel=1e-5)

    def test_the_offsets_are_centred_and_evenly_spaced(self):
        offsets = metric_offsets(torch.tensor([[3.0]]), self.STEP, width_m=1.66, samples=7)[0, 0]

        assert offsets[len(offsets) // 2].item() == pytest.approx(0.0, abs=1e-6)
        assert torch.allclose(torch.diff(offsets), torch.diff(offsets)[0].expand(len(offsets) - 1), atol=1e-6)

    def test_one_sample_reads_the_beam_itself(self):
        assert metric_offsets(torch.tensor([[5.0]]), self.STEP, width_m=1.66, samples=1)[0, 0].item() == pytest.approx(0.0)


class TestGatherBeams:
    def test_integer_offsets_read_their_beams_exactly(self):
        x = torch.arange(5, dtype=torch.float32).view(1, 1, 5)
        offsets = torch.tensor([[[-1.0, 0.0, 1.0]] * 5])

        out = gather_beams(x, offsets)

        assert out[0, 0, 2].tolist() == [1.0, 2.0, 3.0]

    def test_a_fractional_offset_interpolates_between_neighbours(self):
        x = torch.tensor([[[0.0, 10.0, 20.0]]])
        offsets = torch.tensor([[[0.0], [0.5], [0.0]]])

        out = gather_beams(x, offsets)

        assert out[0, 0, 1, 0].item() == pytest.approx(15.0)

    def test_the_scan_edges_clamp_rather_than_wrap(self):
        """Beam 0 has no left neighbour; reading past the edge must repeat the edge, not fetch the far side of the scan."""
        x = torch.tensor([[[7.0, 1.0, 2.0, 99.0]]])
        offsets = torch.tensor([[[-3.0], [0.0], [0.0], [3.0]]])

        out = gather_beams(x, offsets)

        assert out[0, 0, 0, 0].item() == 7.0
        assert out[0, 0, 3, 0].item() == 99.0

    def test_the_gathered_axis_is_the_sample_axis(self):
        out = gather_beams(torch.zeros(2, 4, 16), torch.zeros(2, 16, 5))

        assert out.shape == (2, 4, 16, 5)


class TestMetricGather:
    def test_it_returns_the_shape_it_was_given(self):
        gather = MetricGather(channels=8, width_m=1.66, samples=9, step_rad=np.pi / 720)

        out = gather(torch.randn(2, 8, 64), torch.full((2, 64), 4.0))

        assert out.shape == (2, 8, 64)

    def test_gradients_reach_it(self):
        gather = MetricGather(channels=8, width_m=1.66, samples=9, step_rad=np.pi / 720)
        x = torch.randn(1, 8, 32, requires_grad=True)

        gather(x, torch.full((1, 32), 4.0)).sum().backward()

        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_two_ranges_read_different_neighbourhoods(self):
        """The whole point: the same beam pattern seen at 2 m and at 9 m is read through different windows."""
        torch.manual_seed(0)
        gather = MetricGather(channels=4, width_m=1.66, samples=9, step_rad=np.pi / 720)
        x = torch.randn(1, 4, 128)

        near = gather(x, torch.full((1, 128), 2.0))
        far = gather(x, torch.full((1, 128), 9.0))

        assert not torch.allclose(near, far, atol=1e-4)


class TestTheNetworkKeepsItsDefault:
    def test_zero_width_leaves_the_network_exactly_as_it_was(self):
        """Off by default, and bit-identical when off -- every trained checkpoint must keep reading the same."""
        torch.manual_seed(0)
        angles = torch.linspace(-np.pi / 2, np.pi / 2, 128)
        plain = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1))
        torch.manual_seed(0)
        same = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), gather_width_m=0.0)
        scan = torch.rand(2, 128) * 8 + 1

        with torch.no_grad():
            a, b = plain(scan), same(scan)

        assert torch.allclose(a[0], b[0], atol=0) and torch.allclose(a[1], b[1], atol=0)

    def test_a_width_adds_the_gather_and_still_runs(self):
        torch.manual_seed(0)
        angles = torch.linspace(-np.pi / 2, np.pi / 2, 128)
        net = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), gather_width_m=1.66)

        logits, votes, features = net(torch.rand(2, 128) * 8 + 1)

        assert logits.shape == (2, 128) and votes.shape == (2, 128, 2)
        assert any("gather" in name for name, _ in net.named_parameters())


class TestTheRecurrenceFamily:
    """why a bespoke selective diagonal recurrence and not a GRU?

    This is the question a reviewer asks about the paper's central mechanism, and D3 made it sharper rather than softer:
    fixing the decay rate costs **1.04 pp**, so the learned, input-dependent rate is load-bearing. The defence therefore
    has to be against the obvious alternatives, not against nothing.

    **The arms are not interchangeable in one respect, and that is the point.** The adopted recurrence decays in
    `exp(-dt * rate)` -- real seconds -- because a robot's frames are not uniformly spaced. A GRU and a minGRU have no
    notion of elapsed time at all; they take a step. Comparing them *is* comparing "does real-time decay matter", so the
    arms deliberately do not get a `dt` bolted on.
    """

    @staticmethod
    def _memory(recurrence):
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, recurrence=recurrence)

    def test_the_adopted_recurrence_is_the_default(self):
        assert ObjectMemory(SlotRules(capacity=8), dim=16, heads=2).recurrence == "selective"

    def test_every_arm_runs_and_keeps_the_interface(self):
        for name in RECURRENCES:
            model = self._memory(name)
            for out, score, valid in TestObjectMemory()._run(model, 6):
                assert out.slots.state.shape == (2, 16, 32)
                assert torch.isfinite(out.candidate_logit).all()

    def test_an_untrained_arm_still_reproduces_the_detector_scores(self):
        """Whatever the recurrence, the rescoring starts silent: that is what makes the memory's gain attributable."""
        for name in RECURRENCES:
            model = self._memory(name)
            for out, score, valid in TestObjectMemory()._run(model, 6):
                assert torch.allclose(torch.sigmoid(out.candidate_logit)[valid], score[valid], atol=1e-5)

    def test_only_the_adopted_arms_rule_reads_elapsed_time(self):
        """The comparison's content: a GRU takes a step, the adopted recurrence decays in seconds.

        Tested on `_recur` rather than through `step`, because a whole step is *not* time-blind in any arm -- the slot
        statistics fed to every recurrence include `age_s`, `since_match_s` and the hit rate, which move with `dt`
        whatever the rule does with them. That is correct and worth stating: **the arms differ in whether elapsed time
        enters the recurrence, not in whether the model can see it at all.**
        """
        u = torch.randn(2, 16, 32 + 8)
        state = torch.randn(2, 16, 32)

        for name, time_aware in (("selective", True), ("gru", False), ("mingru", False)):
            model = self._memory(name)
            quick = model._recur(state, u, torch.full((2,), 0.025))
            slow = model._recur(state, u, torch.full((2,), 0.5))

            assert torch.allclose(quick, slow) is not time_aware, f"{name} read dt: {time_aware}"

    def test_mingru_has_no_reset_gate_so_it_is_cheaper_than_a_gru(self):
        """minGRU (Feng et al. 2024) drops the reset gate and the hidden-state dependence inside the gates."""
        gru = sum(p.numel() for p in self._memory("gru").parameters())
        mingru = sum(p.numel() for p in self._memory("mingru").parameters())

        assert mingru < gru

    def test_an_unknown_recurrence_is_refused_rather_than_silently_ignored(self):
        with pytest.raises(ValueError, match="recurrence"):
            ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence="lstm")

    def test_a_dead_slot_carries_no_state_in_any_arm(self):
        """The bookkeeping clears retired slots; a recurrence that leaked state through them would break eviction."""
        for name in RECURRENCES:
            model = self._memory(name)
            for out, _, _ in TestObjectMemory()._run(model, 6):
                assert (out.slots.state[~out.slots.alive] == 0).all()


class TestTheVoteFrame:
    """the head regresses the offset to the person's centre -- in which frame?

    DROW's convention, which this project inherited, is the **beam's own** frame: `(across, along)`, where `along` is
    measured from the beam's own endpoint outward along the beam and `across` is perpendicular to it. Every beam
    therefore regresses in a frame rotated by its own bearing, so the same person at the same place is a different
    target for each beam that sees it. The alternative is the **sensor's** Cartesian frame, shared by every beam.

    The decomposition put about half this project's lead over LFE-Peaks in the output head, which is why this test exists and also why
    it is a defence rather than an improvement: the head is already the good part. The two parameterisations name the
    same point, so the conversion is exact and the question is purely what is easier to learn.
    """

    ANGLES = np.deg2rad(np.linspace(-90.0, 90.0, 91))

    @staticmethod
    def _endpoints(scan, angles):
        return np.stack([scan * -np.sin(angles), scan * np.cos(angles)], axis=-1)

    def test_the_beam_frame_is_the_default_so_every_trained_checkpoint_keeps_its_meaning(self):
        assert CalibrationNetwork(_angles(64), channels=(8, 16, 32), blocks=(1, 1, 1)).vote_frame == "beam"

    def test_an_unknown_frame_is_refused_rather_than_silently_ignored(self):
        with pytest.raises(ValueError, match="vote_frame"):
            CalibrationNetwork(_angles(64), channels=(8, 16, 32), blocks=(1, 1, 1), vote_frame="world")

    def test_the_frame_is_a_label_on_the_head_and_changes_nothing_the_network_computes(self):
        """Where the change lives: in the targets and at the decoders' door, never inside `forward`.

        A `forward` that rotated would take the loss in the wrong frame and leave the arm measuring nothing, so both
        frames must give bit-identical outputs from the same seed.
        """
        outputs = []
        for name in VOTE_FRAMES:
            torch.manual_seed(0)
            net = CalibrationNetwork(_angles(128), channels=(8, 16, 32), blocks=(1, 1, 1), vote_frame=name)
            with torch.no_grad():
                outputs.append(net(torch.rand(2, 128) * 8 + 1)[:2])

        for a, b in zip(*outputs, strict=True):
            assert torch.allclose(a, b, atol=0)

    def test_the_rotation_is_its_own_inverse(self):
        """One function converts both ways, which is why there is one and not two."""
        votes = np.random.default_rng(0).normal(size=(len(self.ANGLES), 2))

        there = swap_vote_frame(votes, self.ANGLES)
        back = swap_vote_frame(there, self.ANGLES)

        assert not np.allclose(there, votes)
        assert np.allclose(back, votes, atol=1e-12)

    def test_a_sensor_frame_vote_lands_where_the_beam_frame_one_does(self):
        """The two parameterisations are the same point, so the decoder's geometry must agree with plain addition."""
        scan = np.linspace(1.0, 9.0, len(self.ANGLES))
        target = np.array([0.7, 4.2])
        sensor = target[None, :] - self._endpoints(scan, self.ANGLES)

        beam = swap_vote_frame(sensor, self.ANGLES)
        r, phi = _win2global(scan, self.ANGLES, beam[:, 0], beam[:, 1])

        assert np.allclose(np.stack([r * -np.sin(phi), r * np.cos(phi)], axis=-1), target, atol=1e-9)

    def test_a_beam_voting_for_its_own_endpoint_votes_zero_in_both_frames(self):
        zero = np.zeros((len(self.ANGLES), 2))

        assert np.allclose(swap_vote_frame(zero, self.ANGLES), zero)

    def test_the_offsets_keep_their_length_because_a_frame_change_is_a_rotation(self):
        votes = np.random.default_rng(1).normal(size=(len(self.ANGLES), 2))

        assert np.allclose(np.linalg.norm(swap_vote_frame(votes, self.ANGLES), axis=-1),
                           np.linalg.norm(votes, axis=-1))


class TestThePlainResidualBlock:
    """is the ConvNeXt block the reason, or would a plain residual block do?

    The width arm priced *shrinking* to LFE's widths at 1.4 pp and bought no speed at batch 1, so capacity is not where
    the score is -- but the block itself has never been ablated. A plain residual block (He et al., CVPR 2016) is two
    full convolutions with a normalisation and a non-linearity between them: no depthwise separation, no inverted
    bottleneck, no large kernel budget spent on a per-channel filter. The widening arm needs no code -- `--channels`
    already exists -- so only the block does.
    """

    @staticmethod
    def _net(block):
        torch.manual_seed(0)
        return CalibrationNetwork(_angles(128), channels=(8, 16, 32), blocks=(1, 1, 1), block=block)

    def test_the_convnext_block_is_the_default(self):
        assert CalibrationNetwork(_angles(64), channels=(8, 16, 32), blocks=(1, 1, 1)).block == "convnext"
        assert isinstance(self._net("convnext").encoder[0][0], ConvNeXtBlock)

    def test_an_unknown_block_is_refused_rather_than_silently_ignored(self):
        with pytest.raises(ValueError, match="block"):
            CalibrationNetwork(_angles(64), channels=(8, 16, 32), blocks=(1, 1, 1), block="transformer")

    def test_every_block_runs_and_keeps_the_interface(self):
        for name in BLOCKS:
            logits, votes, features = self._net(name)(torch.rand(2, 128) * 8 + 1)

            assert logits.shape == (2, 128) and votes.shape == (2, 128, 2) and features.shape[-1] == 128

    def test_the_residual_block_is_two_full_convolutions_and_not_a_depthwise_one(self):
        """The distinction being ablated: ConvNeXt spends its large kernel per channel, the plain block across all."""
        plain = ResidualBlock(16, kernel_size=7)
        convnext = ConvNeXtBlock(16, kernel_size=7)

        assert [c.groups for c in plain.modules() if isinstance(c, torch.nn.Conv1d)] == [1, 1]
        assert convnext.depthwise.groups == 16
        assert all(c.kernel_size == (7,) for c in plain.modules() if isinstance(c, torch.nn.Conv1d))

    def test_a_block_adds_to_what_it_was_given(self):
        """Residual in both arms, which is what lets the depth be compared at all."""
        for make in (ResidualBlock, ConvNeXtBlock):
            torch.manual_seed(0)
            block = make(8, kernel_size=3)
            for parameter in block.parameters():
                torch.nn.init.zeros_(parameter)
            x = torch.randn(2, 8, 16)

            assert torch.allclose(block(x), x)

    def test_the_block_choice_changes_which_weights_exist(self):
        """So a checkpoint cannot be read back into the wrong block and silently half-load."""
        plain = set(self._net("residual").state_dict())
        convnext = set(self._net("convnext").state_dict())

        assert plain != convnext
        assert not any("depthwise" in name for name in plain)

    def test_widening_needs_no_new_code(self):
        """The second half is `--channels`, which already exists; this pins that it reaches the weights."""
        wide = CalibrationNetwork(_angles(128), channels=(64, 128, 256), blocks=(1, 1, 1))
        narrow = CalibrationNetwork(_angles(128), channels=(32, 64, 128), blocks=(1, 1, 1))

        assert wide.stem.out_channels == 2 * narrow.stem.out_channels
        assert sum(p.numel() for p in wide.parameters()) > 3 * sum(p.numel() for p in narrow.parameters())


class TestTheRecallWidthIsReplayable:
    """`sigma_m` is the width of the recall attention's distance bias, and it has never been varied.

    The global-state ablation settled that **addressing is the entire mechanism** -- one global state captures 5% of the slots' gain -- so
    `sigma_m` is the parameter that defines the thing that matters, and a grep of `memory/` and `CHANGELOG.md` finds it
    never swept in any form. S4's sweep was of `gate_m`, the *association* gate inside `manage_slots`, which is a
    different parameter in a different component.

    It can be probed by **replay** rather than by training, which is minutes instead of hours, because `step` reads
    `self.sigma_m` on every call. These tests pin that: a replay knob that silently did nothing would produce a flat
    curve and we would read it as "the width does not matter" -- the same failure mode as `--global-state` reaching the
    parser but not the model.
    """

    @staticmethod
    def _memory():
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=16), dim=32, heads=4, exchange=False, learned_match=False)
        with torch.no_grad():
            model.rescore_gate.fill_(1.0)       # the head starts silent, so a replay could not show anything
        return model

    @staticmethod
    def _play(model, steps=3):
        g = torch.Generator().manual_seed(1)
        xy = torch.rand(2, 6, 2, generator=g) * 6 - 3
        score = torch.rand(2, 6, generator=g)
        valid = torch.ones(2, 6, dtype=torch.bool)
        pose = torch.zeros(2, 3)
        slots = model.initial_state(2)
        out = None
        for _ in range(steps):
            out = model.step(xy, score, valid, pose, torch.full((2,), 0.025), slots)
            slots = out.slots
        return out

    def test_the_default_width_is_the_adopted_one(self):
        assert ObjectMemory(SlotRules(capacity=8), dim=16, heads=2).sigma_m == 0.6

    def test_changing_the_width_changes_what_the_candidates_are_rescored_to(self):
        """The knob the sweep turns. If this passed trivially, a flat sweep would mean nothing."""
        model = self._memory()

        with torch.no_grad():
            tight = self._play(model)
            model.sigma_m = 0.3
            narrow = self._play(model)
            model.sigma_m = 1.5
            wide = self._play(model)

        assert not torch.allclose(tight.candidate_logit, narrow.candidate_logit, atol=1e-6)
        assert not torch.allclose(narrow.candidate_logit, wide.candidate_logit, atol=1e-6)

    def test_it_is_read_at_call_time_so_a_replay_needs_no_rebuild(self):
        """Why the probe is minutes: the trained weights are reused and only the bias width moves."""
        model = self._memory()
        before = {k: v.clone() for k, v in model.state_dict().items()}

        with torch.no_grad():
            model.sigma_m = 1.0
            self._play(model)

        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())

    def test_a_very_wide_bias_flattens_the_addressing(self):
        """The limit the sweep brackets: at a large enough width every slot is equally near, which is the global-state arm
        reached from the other direction -- so the curve should have a shape rather than be flat by construction."""
        model = self._memory()

        with torch.no_grad():
            model.sigma_m = 0.6
            adopted = self._play(model)
            model.sigma_m = 1e6
            flattened = self._play(model)

        assert not torch.allclose(adopted.candidate_logit, flattened.candidate_logit, atol=1e-4)


class TestTheWholeScanAggregator:
    """stage 2's whole-scan max, named as a defining feature everywhere and never ablated.

    The write-up of the time and `performance-log.md` both described this network as "a ConvNeXt U-Net **with a whole-scan
    aggregator**". The decomposition put about half the lead over LFE-Peaks in the output head and left the rest with
    "the network's form"; the shape sweeps have since shown the widths flat in both directions and the block interchangeable, so
    the aggregator is the leading unexplained candidate for stage 2's advantage.
    """

    @staticmethod
    def _net(aggregator: bool, **kwargs):
        torch.manual_seed(0)
        return CalibrationNetwork(_angles(128), channels=(8, 16, 32), blocks=(1, 1, 1), aggregator=aggregator, **kwargs)

    def test_the_aggregator_is_on_by_default(self):
        assert CalibrationNetwork(_angles(64), channels=(8, 16, 32), blocks=(1, 1, 1)).aggregator is True

    def test_a_network_built_without_the_flag_computes_exactly_what_it_did(self):
        torch.manual_seed(0)
        plain = CalibrationNetwork(_angles(128), channels=(8, 16, 32), blocks=(1, 1, 1))
        scan = torch.rand(2, 128) * 8 + 1

        with torch.no_grad():
            a, b = plain(scan), self._net(True)(scan)

        assert torch.allclose(a[0], b[0], atol=0) and torch.allclose(a[1], b[1], atol=0)

    def test_without_it_the_bottleneck_reads_half_as_wide_and_still_runs(self):
        with_it, without = self._net(True), self._net(False)

        logits, votes, features = without(torch.rand(2, 128) * 8 + 1)

        assert without.aggregate.in_channels * 2 == with_it.aggregate.in_channels
        assert logits.shape == (2, 128) and votes.shape == (2, 128, 2)
        assert sum(p.numel() for p in without.parameters()) < sum(p.numel() for p in with_it.parameters())

    # **No behavioural test of "it carries information across the scan", deliberately.** Two attempts failed for
    # instructive reasons. Asserting that the far end stops moving without the aggregator is false: on a 128-beam
    # network the U-Net's own receptive field already spans the scan. Asserting that silencing the pooled block
    # *reduces* the far end's response is also false, because at random initialisation the max path can cancel against
    # the convolutional one, so the sign is arbitrary (0.00141 against 0.00176 on seed 0). Whether the aggregator earns
    # its place is exactly what the trained ablation measures; a unit test that depended on the sign of an untrained
    # draw would be flaky and would prove nothing. The structural tests above -- default on, bit-identical when on, the
    # bottleneck's width, and the prior's zeroed slice -- are what can be pinned here.

    def test_the_memory_prior_still_starts_silent_without_it(self):
        """`aggregate`'s prior columns are zeroed at construction, and the slice depends on the aggregator's width."""
        net = self._net(False, prior_channels=2)

        assert (net.aggregate.weight[:, -2:] == 0).all()


class TestHungarianAssociation:
    """the standard primitive in place of this project's mutual-nearest-neighbour rule.

    The adopted association is **mutual** nearest-neighbour: a slot's nearest candidate and that candidate's nearest
    slot must agree, within `gate_m`. That is already a principled heuristic, and it differs from a globally optimal
    assignment **only under contention** -- when several slots compete for the same candidate. The association sweep measured the
    association as already reaching 99.2% of annotated people, so the accuracy headroom is about 0.8%; the reason to run
    it is that "why not Hungarian?" is a reviewer's question about the one component the global-state ablation proved load-bearing.

    **Solved over the gated sub-problem only.** `dist` is `inf` outside `alive & usable`, and `linear_sum_assignment`
    cannot take that; the gated block is also far smaller -- roughly 24 live slots by 22 usable candidates rather than
    256 by 64 -- which matters because `manage_slots` runs every frame inside the phase that already dominates the CPU
    budget: the memory is 9.1 ms of 19.4.
    """

    RULES = SlotRules(capacity=2, gate_m=0.6)

    @staticmethod
    def _slots(positions, rules, state_dim=4):
        """Live slots at `positions`, each confidently held, so nothing retires during the test."""
        xy = torch.tensor(positions, dtype=torch.float32)[None]
        k = xy.shape[1]
        return Slots(alive=torch.ones(1, k, dtype=torch.bool), value=torch.full((1, k), 0.9), position=xy,
                     velocity=torch.zeros(1, k, 2), origin=xy.clone(), age_s=torch.full((1, k), 1.0),
                     since_match_s=torch.zeros(1, k), hit_rate=torch.full((1, k), 1.0),
                     state=torch.zeros(1, k, state_dim))

    def _run(self, association, slot_xy, cand_xy, scores=(0.9, 0.9)):
        rules = replace(self.RULES, capacity=len(slot_xy), association=association)
        slots = self._slots(slot_xy, rules)
        cand = torch.tensor(cand_xy, dtype=torch.float32)[None]
        score = torch.tensor(scores, dtype=torch.float32)[None]
        valid = torch.ones_like(score, dtype=torch.bool)
        return manage_slots(slots, cand, score, valid, torch.full((1,), 0.025), rules)

    def test_mutual_nearest_neighbour_is_the_default(self):
        assert SlotRules().association == "mutual"

    def test_an_unknown_association_is_refused_rather_than_silently_ignored(self):
        with pytest.raises(ValueError, match="association"):
            manage_slots(self._slots([[0.0, 2.0]], self.RULES), torch.zeros(1, 1, 2), torch.ones(1, 1),
                         torch.ones(1, 1, dtype=torch.bool), torch.full((1,), 0.025),
                         replace(self.RULES, capacity=1, association="greedy"))

    def test_the_contention_case_is_exactly_where_the_two_differ(self):
        """The whole point of the item, constructed so the outcome is decidable by hand.

        Slots at x = 0.0 and 0.45; candidates at x = 0.1 and 0.9; gate 0.6. Both slots' nearest candidate is the first
        one (0.1 and 0.35 away), but that candidate's nearest slot is the first slot -- so the **second slot is mutual
        with nothing and goes unmatched**. A global assignment instead pays 0.1 + 0.45 = 0.55 and matches both, rather
        than 0.9 + 0.35 = 1.25 the other way round.

        The distances are deliberately all distinct: a first version put the second slot equidistant from both
        candidates (0.4 and 0.4), which made the outcome depend on `torch.argmin`'s tie-breaking rather than on the
        rule, and it matched both slots.
        """
        slot_xy, cand_xy = [[0.0, 2.0], [0.45, 2.0]], [[0.1, 2.0], [0.9, 2.0]]

        _, mutual = self._run("mutual", slot_xy, cand_xy)
        _, hungarian = self._run("hungarian", slot_xy, cand_xy)

        assert mutual.matched[0].tolist() == [True, False]
        assert hungarian.matched[0].tolist() == [True, True]
        assert hungarian.match_index[0].tolist() == [0, 1]

    def test_it_never_matches_two_slots_to_one_candidate(self):
        """A one-to-one assignment is the property the primitive is chosen for."""
        slot_xy = [[0.0, 2.0], [0.1, 2.0], [0.2, 2.0]]
        cand_xy = [[0.05, 2.0], [0.15, 2.0]]

        _, events = self._run("hungarian", slot_xy, cand_xy, scores=(0.9, 0.9))
        taken = [i for i, m in enumerate(events.matched[0].tolist()) if m]

        assert len(set(events.match_index[0, taken].tolist())) == len(taken)

    def test_nothing_beyond_the_gate_is_matched_however_good_the_assignment_would_be(self):
        """Hungarian minimises a total, so without the gate check it would happily pair a slot to a distant candidate."""
        _, events = self._run("hungarian", [[0.0, 2.0]], [[0.0, 8.0]])

        assert not events.matched.any()

    def test_a_frame_with_no_usable_candidate_matches_nothing_and_does_not_raise(self):
        rules = replace(self.RULES, capacity=2, association="hungarian")
        slots = self._slots([[0.0, 2.0], [0.5, 2.0]], rules)
        cand = torch.tensor([[[0.1, 2.0]]], dtype=torch.float32)
        score = torch.full((1, 1), rules.floor / 2)          # under the floor, so not usable

        _, events = manage_slots(slots, cand, score, torch.ones(1, 1, dtype=torch.bool), torch.full((1,), 0.025), rules)

        assert not events.matched.any()

    def test_streams_in_a_batch_are_assigned_independently(self):
        rules = replace(self.RULES, capacity=2, association="hungarian")
        one = self._slots([[0.0, 2.0], [0.5, 2.0]], rules)
        both = Slots(**{f.name: torch.cat([getattr(one, f.name), getattr(one, f.name)]) for f in fields(Slots)})
        cand = torch.tensor([[[0.1, 2.0], [0.9, 2.0]], [[5.0, 5.0], [6.0, 6.0]]], dtype=torch.float32)
        score = torch.full((2, 2), 0.9)

        _, events = manage_slots(both, cand, score, torch.ones(2, 2, dtype=torch.bool),
                                 torch.full((2,), 0.025), rules)

        assert events.matched[0].tolist() == [True, True]     # the near stream matches both
        assert not events.matched[1].any()                    # the far stream is all out of gate



class TestASpawnedSlotReadsItsOwnCandidate:
    """A slot spawned this frame must take *its own* candidate's encoding into its first update.

    `step` gathers the encoding by `events.match_index`, which `manage_slots` sets to **-1** for any slot that did not
    *match* -- and a slot that **spawned** did not match. `clamp(min=0)` then turns that into index 0, and because
    `decode_candidates` sorts by descending score, index 0 is the frame's **strongest** candidate. The mask
    `matched | refill` still admits it, so the strongest candidate's encoding lands in every new slot's first update.

    The two sibling lines in the same function already do this correctly -- `observed_score` and the non-recurrent
    path's `target`, both via `where(refill, source, match_index)` -- which is why this is a slip rather than a design
    choice. The spawned *state* is correct (`spawn(own encoding)`); only the update's input is wrong.
    """

    @staticmethod
    def _memory():
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence="mingru",
                            exchange=False, learned_match=False)

    def test_moving_another_candidate_does_not_change_a_spawned_slots_state(self):
        """Two candidates spawn two slots. Moving the *first* must leave the *second*'s slot untouched."""
        memory = self._memory()
        xy = torch.tensor([[[0.0, 2.0], [5.0, -1.0]]])
        score = torch.tensor([[0.9, 0.5]])          # sorted by score, as decode_candidates emits them
        valid = torch.ones(1, 2, dtype=torch.bool)
        moved = xy.clone()
        moved[0, 0] = torch.tensor([-40.0, 40.0])   # candidate 0 only; candidate 1 is untouched

        with torch.no_grad():
            a = memory.step(xy, score, valid, torch.zeros(1, 3), torch.full((1,), 0.025), memory.initial_state(1))
            b = memory.step(moved, score, valid, torch.zeros(1, 3), torch.full((1,), 0.025), memory.initial_state(1))

        own = a.events.source == 1                  # the slot that spawned from candidate 1
        assert own.any(), "candidate 1 must spawn a slot for this test to mean anything"
        assert torch.allclose(a.slots.state[own], b.slots.state[own], atol=1e-7), \
            "a spawned slot's state depends on another candidate"

    def test_a_matched_slot_still_reads_the_candidate_it_matched(self):
        """The guard on the fix: it must not break the matched path, which was always correct."""
        memory = self._memory()
        xy = torch.tensor([[[0.0, 2.0], [5.0, -1.0]]])
        score = torch.tensor([[0.9, 0.5]])
        valid = torch.ones(1, 2, dtype=torch.bool)
        dt = torch.full((1,), 0.025)

        with torch.no_grad():
            first = memory.step(xy, score, valid, torch.zeros(1, 3), dt, memory.initial_state(1))
            # Second frame: both slots exist and match, so match_index is real and refill is empty.
            second = memory.step(xy, score, valid, torch.zeros(1, 3), dt, first.slots)

        assert second.events.matched.any(), "the slots must match on the second frame"
        assert not (second.events.source >= 0).any(), "nothing should spawn on the second frame"
        assert torch.isfinite(second.slots.state).all()


class TestFixedDecayNeedsTheSelectiveRecurrence:
    """Found by a pre-freeze audit, 2026-10-28: `--fixed-decay-s` is a silent no-op under the adopted recurrence.

    `fixed_decay_s` is read in exactly one place -- inside `_recur`'s `selective` branch, as `1 / fixed_decay_s`.
    `gru` and `mingru` have no decay term at all, so under them the flag is stored, restored from a checkpoint,
    passed to the constructor, and then **ignored**. `--recurrence` now defaults to `mingru`, so
    `step3a --fixed-decay-s 8` today trains a model bit-identical to the control and would report the control's
    number as the arm's -- which `TODO.md` queues for re-running on the adopted recipe. That is exactly the
    `--global-state` failure class: parsed, plumbed, inert.

    `TestEveryStage3FlagReachesTheModel` cannot catch it, because the flag *does* reach the constructor. Refusing the
    combination is the same guard `iterations` and `global_state` already use.
    """

    def test_a_fixed_decay_with_mingru_is_refused(self):
        with pytest.raises(ValueError, match="fixed_decay_s"):
            ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence="mingru", fixed_decay_s=8.0)

    def test_a_fixed_decay_with_the_plain_gru_is_refused_too(self):
        with pytest.raises(ValueError, match="fixed_decay_s"):
            ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence="gru", fixed_decay_s=8.0)

    def test_the_selective_recurrence_still_accepts_it(self):
        """The guard must not break D3 itself, which is the arm the flag exists for."""
        memory = ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence="selective", fixed_decay_s=8.0)

        assert memory.decay is None, "a fixed decay replaces the learned one"
        assert memory.fixed_decay_s == 8.0

    def test_zero_means_off_under_every_recurrence(self):
        """0.0 is the default and must stay inert, or every adopted run would refuse to build."""
        for recurrence in ("selective", "gru", "mingru"):
            ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, recurrence=recurrence, fixed_decay_s=0.0)
