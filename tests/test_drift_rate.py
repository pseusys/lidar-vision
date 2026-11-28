"""The odometry perturbation drifts at the rate it is labelled with, however long a recording has run.

`perturb_poses` used to scale a fast wander by the elapsed time, so its frame-to-frame rate grew with the clock: 600 s
into a DROW test recording, "0.005 m/s and 0.5 deg/s" moved the pose by up to 19 m/s and 150 deg/s (`CHANGELOG.md`,
2026-11-28). A slot keyed on room coordinates suffers the rate between the scans that wrote and read it, not the
accumulated error, so the rate is what the label has to mean -- at every elapsed time, or a sweep's severity is set by
the dataset's recording length.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from train_takheliped import perturb_poses  # noqa: E402

CLOCK_S = np.arange(0.0, 1000.0, 0.05)


def drifted(drift, heading):
    return perturb_poses(np.zeros((len(CLOCK_S), 3), np.float32), CLOCK_S, drift, heading)


def rates(out):
    """Per-second translation and heading change between consecutive samples of the clock."""
    step = np.diff(CLOCK_S)
    return np.linalg.norm(np.diff(out[:, :2].astype(np.float64), axis=0), axis=1) / step, np.abs(np.diff(out[:, 2].astype(np.float64))) / step


@pytest.mark.parametrize("drift", [0.005, 0.02, 0.1])
def test_the_translation_never_moves_faster_than_its_label(drift):
    translation, _ = rates(drifted(drift, 0.0))
    assert translation.max() <= drift * 1.002


@pytest.mark.parametrize("heading", [0.5, 2.0])
def test_the_heading_never_turns_faster_than_its_label(heading):
    _, turn = rates(drifted(0.0, heading))
    assert turn.max() <= np.radians(heading) * 1.002


def test_late_in_a_recording_the_translation_still_drifts_at_its_label():
    """The error keeps accumulating: a bounded rate is not a rate that stops."""
    translation, _ = rates(drifted(0.02, 0.0))
    assert translation[CLOCK_S[1:] > 600].min() >= 0.02 * 0.99


def test_over_a_short_span_the_error_is_the_rate_times_the_time():
    out = perturb_poses(np.zeros((1, 3), np.float32), np.array([5.0]), 0.1, 2.0)
    assert np.linalg.norm(out[0, :2]) == pytest.approx(0.5, rel=0.01)
    assert abs(float(out[0, 2])) == pytest.approx(np.radians(10.0), rel=0.01)


def test_the_rate_does_not_depend_on_how_long_the_recording_ran():
    translation, turn = rates(drifted(0.05, 0.5))
    early, late = (CLOCK_S[1:] > 10) & (CLOCK_S[1:] < 70), CLOCK_S[1:] > 900
    assert translation[late].max() == pytest.approx(translation[early].max(), rel=0.01)
    assert turn[late].max() == pytest.approx(turn[early].max(), rel=0.05)


def test_one_rate_per_stream_still_broadcasts():
    out = perturb_poses(np.zeros((2, 3), np.float32), np.array([30.0, 30.0]), np.array([0.0, 0.1]), np.array([0.0, 1.0]))
    assert np.allclose(out[0], 0.0)
    assert np.linalg.norm(out[1, :2]) > 1.0 and abs(float(out[1, 2])) > 0.1
