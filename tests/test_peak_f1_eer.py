"""Peak F1 and the equal error rate beside AP in `score_detections`, as DROW3's and DR-SPAAM's tables report them.

The definitions are DROW's own (`takheliped/utils/plot_utils.py`, from the DROW repository): peak F1 is the best
harmonic mean of precision and recall along the curve, EER the point where they meet. The scorer mirrors them rather
than importing them, since that module pulls in matplotlib; these tests hold the two copies to one another.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from takheliped.utils.plot_utils import _eer, _peakf1  # noqa: E402
from takheliped.utils.drow_utils import _prec_rec_2d  # noqa: E402
from train_takheliped import score_detections  # noqa: E402


def frames(rng, n=40):
    out = []
    for _ in range(n):
        people = rng.uniform(-4, 4, (rng.integers(0, 4), 2))
        seen = people[rng.random(len(people)) < 0.8]
        hits = seen + rng.normal(0, 0.15, seen.shape)
        noise = rng.uniform(-4, 4, (rng.integers(0, 3), 2))
        xy = np.concatenate([hits, noise]) if len(hits) or len(noise) else np.zeros((0, 2))
        scores = np.concatenate([rng.uniform(0.4, 1.0, len(hits)), rng.uniform(0.0, 0.7, len(noise))])
        out.append((scores, xy, people))
    return out


def curve(fs):
    d_s = np.concatenate([s for s, _, _ in fs]).astype(np.float32)
    d_xy = np.concatenate([x for _, x, _ in fs]).astype(np.float32)
    d_f = np.concatenate([np.full(len(s), i) for i, (s, _, _) in enumerate(fs)])
    g_xy = np.concatenate([g for _, _, g in fs]).astype(np.float32)
    g_f = np.concatenate([np.full(len(g), i) for i, (_, _, g) in enumerate(fs)])
    recs, precs, _ = _prec_rec_2d(d_s, d_xy, d_f, g_xy, g_f, np.full(len(g_f), 0.5, np.float32))
    return np.asarray(recs), np.asarray(precs)


def test_peak_f1_and_eer_are_drows_own_on_the_same_curve():
    fs = frames(np.random.default_rng(0))
    result = score_detections(fs)
    recs, precs = curve(fs)
    assert result["peak_f1"] == pytest.approx(float(_peakf1(recs, precs)))
    assert result["eer"] == pytest.approx(float(_eer(recs, precs)))


def test_a_perfect_detector_scores_one_on_both():
    people = np.array([[0.0, 2.0], [1.0, 3.0]])
    result = score_detections([(np.array([0.9, 0.8]), people.copy(), people)] * 3)
    assert result["peak_f1"] == pytest.approx(1.0) and result["eer"] == pytest.approx(1.0)


def test_nothing_detected_scores_zero_on_both():
    result = score_detections([(np.zeros(0), np.zeros((0, 2)), np.array([[0.0, 2.0]]))])
    assert result["peak_f1"] == 0.0 and result["eer"] == 0.0
