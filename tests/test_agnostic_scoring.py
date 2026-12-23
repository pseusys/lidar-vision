"""DROW's per-class and "any object" readings of a stage 2, the way DROW's own papers report them (decided 2026-11-26).

Per class: the joint decode at the fixed radii, each class scored against its own labels. "Any object": each beam's
summed class probability -- the chance it is any annotated object -- decoded at the default radius and scored against
every label whatever its class, as DROW 2016 and DROW3 2018 report their agnostic curve. It is reported beside person
AP, never in its place: the one column swap this project has already made once inflated DROW by 15-20 pp.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from merge_radius_sweep import build_parser, score_at  # noqa: E402
from train_takheliped import NMS_DIST_M, DecodeSettings, agnostic_decode, nms_decode, score_agnostic  # noqa: E402

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)


def scene(objects):
    """A wall, and per object `(class, xy, beams, p)` beams voting for it with that class's probability."""
    scan = np.full(N_BEAMS, 8.0)
    probs, votes = np.zeros((N_BEAMS, 3)), np.zeros((N_BEAMS, 2))
    for c, xy, beams, p in objects:
        r, phi = np.hypot(*xy), np.arctan2(-xy[0], xy[1])
        votes[beams, 0] = r * np.sin(phi - ANGLES[beams])
        votes[beams, 1] = r * np.cos(phi - ANGLES[beams]) - scan[beams]
        probs[beams, c] = p
    return scan, probs, votes


def test_any_object_is_the_summed_class_probability_decoded_at_the_default_radius():
    scan, probs, votes = scene([(0, (0.0, 3.0), np.arange(220, 224), 0.6), (1, (1.0, 3.0), np.arange(200, 210), 0.8)])
    np.testing.assert_array_equal(agnostic_decode(scan, ANGLES, probs, votes),
                                  nms_decode(scan, ANGLES, probs.sum(axis=1), votes, NMS_DIST_M, average=True))


def test_any_object_counts_a_detection_of_any_class_at_a_label_of_any_class():
    frames = [np.array([[0.9, 1.0, 3.0], [0.8, 0.0, 3.0]])]
    labels = [[np.array([[0.0, 3.0]]), np.array([[1.0, 3.0]]), np.zeros((0, 2))]]       # a person and a wheelchair
    scored = score_agnostic(frames, labels)
    assert scored["people"] == 2 and scored["recall"] == pytest.approx(1.0) and scored["precision"] == pytest.approx(1.0)


def test_score_at_reads_every_class_and_any_object_at_the_given_radii():
    scan, probs, votes = scene([(0, (0.0, 3.0), np.arange(220, 224), 0.9), (1, (1.2, 3.0), np.arange(196, 206), 0.8)])
    labels = [np.array([[0.0, 3.0]]), np.array([[1.2, 3.0]]), np.zeros((0, 2))]
    per_class, agnostic = score_at([(scan, probs, votes)] * 4, [labels] * 4, ANGLES, DecodeSettings((0.5, 1.0, 1.2)))
    assert set(per_class) == {0, 1, 2} and per_class[0]["recall"] == pytest.approx(1.0) and per_class[1]["recall"] == pytest.approx(1.0)
    assert agnostic["people"] == 8 and agnostic["recall"] == pytest.approx(1.0)


def test_the_cli_scores_at_fixed_radii_without_sweeping():
    args = build_parser().parse_args(["--stage2", "s.pth", "--score-at", "0.5", "1.0", "1.2", "--out", "o.json"])
    assert args.score_at == [0.5, 1.0, 1.2]
