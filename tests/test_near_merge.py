"""A merge radius that widens near the robot: the near-range decode fix.

On JRDB at 0-1 m the whole detector misses fewer people than the cutout but reports 0.216 false positives a frame
against its 0.019, 0.095 of them beside a person (`CHANGELOG.md`, 2026-11-28) -- the shape of one near person decoded
twice. `nms-mean` suppresses every vote within one radius wherever it is; here a kept person vote nearer the sensor
than `near_m` suppresses within `near_radius_m` instead. It is off unless a checkpoint is stamped with it, and then
every decoder and every cache key is what it was.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import train_takheliped  # noqa: E402
from merge_radius_sweep import sweep_near  # noqa: E402
from train_takheliped import (NMS_DIST_M, TOP_P, DecodeSettings, decode_candidates, decode_frame,  # noqa: E402
                              decode_settings, joint_decode, person_detections, stamp_decode, voting_beams)

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)
NEAR = DecodeSettings((NMS_DIST_M,), 0.0, near_m=1.5, near_radius_m=0.8)


def voted(targets, classes=1, rng=None):
    """A wall at 8 m and, per `(class, xy, beams)`, those beams voting for `xy` with that class's probability."""
    rng = rng or np.random.default_rng(0)
    scan = np.full(N_BEAMS, 8.0)
    probs, votes = np.zeros((N_BEAMS, classes)), np.zeros((N_BEAMS, 2))
    for c, (x, y), beams in targets:
        scan[beams] = np.hypot(x, y) - 0.1
        r, phi = np.hypot(x, y), np.arctan2(-x, y)
        votes[beams, 0] = r * np.sin(phi - ANGLES[beams])
        votes[beams, 1] = r * np.cos(phi - ANGLES[beams]) - scan[beams]
        probs[beams, c] = 0.6 + 0.3 * rng.random(len(beams))
    return scan, probs, votes


def split_person(range_m, half_gap_m=0.35, classes=1, c=0):
    """One object at `range_m` straight ahead whose beams vote for two centres `2 * half_gap_m` apart."""
    return voted([(c, (-half_gap_m, range_m), np.arange(200, 220)), (c, (half_gap_m, range_m), np.arange(230, 250))], classes)


class TestDecodeSettings:
    def test_off_unless_a_range_is_given(self):
        assert DecodeSettings().is_default
        assert DecodeSettings(near_m=0.0, near_radius_m=0.8).is_default
        assert not NEAR.is_default

    def test_an_old_setting_keeps_its_tag_so_no_cache_key_moves(self):
        assert DecodeSettings((0.4,), 0.3).tag == "merge-0.4-x0.3"
        assert DecodeSettings().tag == "merge-0.5-x0"

    def test_the_near_merge_is_named_in_the_tag(self):
        assert NEAR.tag == "merge-0.5-x0-near1.5-0.8"

    def test_it_travels_with_the_checkpoint(self, tmp_path):
        source = tmp_path / "step2_calibration.best.pth"
        torch.save(dict(model={}, args={"head": "binary"}), source)
        stamped = stamp_decode(source, NEAR)
        assert decode_settings(torch.load(stamped, weights_only=False)["args"]) == NEAR
        assert decode_settings({}) == DecodeSettings()


class TestDecode:
    def test_a_near_person_voted_twice_becomes_one_detection(self):
        scan, probs, votes = split_person(0.8)
        assert len(joint_decode(scan, ANGLES, probs, votes, DecodeSettings())) == 2
        assert len(joint_decode(scan, ANGLES, probs, votes, NEAR)) == 1

    def test_the_same_pair_far_away_stays_two(self):
        scan, probs, votes = split_person(4.0)
        assert len(joint_decode(scan, ANGLES, probs, votes, NEAR)) == 2

    def test_only_the_person_class_widens(self):
        scan, probs, votes = split_person(0.8, classes=3, c=1)
        rows = joint_decode(scan, ANGLES, probs, votes, NEAR)
        assert (rows[:, 0] == 1).sum() == 2

    def test_off_it_is_todays_decoder_bit_for_bit(self):
        scan, probs, votes = split_person(0.8)
        clean, prob = voting_beams(scan, probs[:, 0], 29.0)
        assert np.array_equal(person_detections(clean, ANGLES, prob, votes, 29.0), decode_frame(clean, ANGLES, prob, votes))

    def test_a_binary_head_honours_a_stamped_setting_without_class_columns(self):
        """The trap this closes: given no class probabilities, a non-default setting used to fall back to the default."""
        scan, probs, votes = split_person(0.8)
        candidates, _ = decode_candidates(scan, ANGLES, probs[:, 0], votes, TOP_P, 29.0, settings=NEAR)
        assert len(candidates) == 1


class TestStageTwoAlone:
    def test_score_stage2_decodes_a_stamped_checkpoint_as_stamped(self):
        """Wiring: a stage 2 scored alone reads the decode its checkpoint carries, as the candidates the memory reads do."""
        tree = ast.parse(inspect.getsource(train_takheliped.score_stage2))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "calibration_frames"]
        assert calls
        for call in calls:
            assert "settings" in {k.arg for k in call.keywords}


def near_frame(rng, range_m, people_m):
    """A frame whose one person at `range_m` votes for two centres 0.7 m apart, labelled at `people_m` (one or two)."""
    scan, probs, votes = voted([(0, (-0.35, range_m), np.arange(200, 220)), (0, (0.35, range_m), np.arange(230, 250))], rng=rng)
    return (scan, probs, votes), [np.array(people_m, np.float64).reshape(-1, 2)]


class TestSweepNear:
    def test_a_near_person_decoded_twice_chooses_a_near_merge(self):
        rng = np.random.default_rng(0)
        frames, labels = zip(*(near_frame(rng, 0.8, [(0.0, 0.8)]) for _ in range(20)), strict=True)
        chosen, table = sweep_near(frames, labels, ANGLES, DecodeSettings(), near_m=(1.0, 1.5), radii=(0.6, 0.8))
        assert not chosen.is_default and chosen.near_radius_m >= 0.8
        assert table[(chosen.near_m, chosen.near_radius_m)] > table[(0.0, 0.0)]

    def test_two_real_people_side_by_side_keep_the_default(self):
        rng = np.random.default_rng(1)
        frames, labels = zip(*(near_frame(rng, 0.8, [(-0.35, 0.8), (0.35, 0.8)]) for _ in range(20)), strict=True)
        chosen, _ = sweep_near(frames, labels, ANGLES, DecodeSettings(), near_m=(1.0, 1.5), radii=(0.6, 0.8))
        assert chosen == DecodeSettings()

    def test_the_settings_already_chosen_are_kept_beside_the_near_merge(self):
        rng = np.random.default_rng(2)
        frames, labels = zip(*(near_frame(rng, 0.8, [(0.0, 0.8)]) for _ in range(10)), strict=True)
        base = DecodeSettings((0.4,), 0.0)
        chosen, _ = sweep_near(frames, labels, ANGLES, base, near_m=(1.5,), radii=(0.8,))
        assert chosen.radii_m == (0.4,) and chosen.near_m == 1.5
