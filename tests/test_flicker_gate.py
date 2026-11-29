"""Does the one-sided scan's gain follow the scan's flicker? (owner, 2026-11-29: "let's run the experiment b").

Sixth-Sense's one-sided scan gained 3.19 pp on its test's full circle and lost 1.0 on its val, the camera's crop. If the
gain sits where the scan flickers, the rule can be keyed to a reading's own measured flicker -- "in these circumstances
use that" -- rather than to a dataset. What these pin:

- a ray's flicker is the share of its consecutive valid readings that move by more than the match radius, the scan
  checker's measure, per ray;
- the gated rule applies `one_sided` only on rays whose flicker exceeds a gate fixed in advance (6%, above every band of
  FROG, DROW and JRDB), and leaves every other ray as read;
- detections and labels are cut by bearing sector as `range_bands` cuts them by range.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets.sixth_sense_dataset import FLICKER_GATE, one_sided_gated, ray_flicker  # noqa: E402
from train_takheliped import DATASETS, score_detections, sector_bands  # noqa: E402


def test_a_rays_flicker_is_its_share_of_jumps_past_the_match_radius():
    scans = np.array([[3.0, 5.0], [3.0, 5.9], [3.0, 5.0], [3.0, 5.1], [3.0, 10.0]], np.float32)   # ray 1 jumps twice of three valid pairs
    flicker = ray_flicker(scans, no_return_m=9.999)
    assert flicker[0] == 0.0 and flicker[1] == pytest.approx(2 / 3)


def test_the_gate_is_fixed_above_the_cleaner_sensors():
    assert FLICKER_GATE == 0.06


def test_only_rays_past_the_gate_are_smoothed():
    history = np.array([[[9.0, 9.0], [4.0, 4.0], [4.0, 4.0]]], np.float32)      # both rays read a far spike this frame
    out = one_sided_gated(history, np.array([0.01, 0.20]))
    assert out[0, 0] == 9.0 and out[0, 1] == 4.0


def test_the_gated_circle_is_its_own_dataset():
    assert DATASETS["sixth-sense-circle-one-sided-gated"].source_beams == 360


def test_sectors_cut_detections_and_labels_by_bearing():
    front, left = np.array([[0.0, 3.0]]), np.array([[-2.12, -2.12]])           # bearings 0 and +135 deg (x = -r sin phi)
    # three frames each: a precision-recall curve needs more than one point (`test_range_bands.py` met the same)
    frames = ([(np.array([0.9 - 0.1 * k]), front, front) for k in range(3)]
              + [(np.array([0.9 - 0.1 * k]), left + [0.0, 0.02], left) for k in range(3)])
    bands = sector_bands(frames, n_sectors=4)
    assert list(bands) == ["-180--90", "-90-0", "0-90", "90-180"]
    assert bands["0-90"]["people"] == 3 and bands["90-180"]["people"] == 3
    assert bands["0-90"]["ap"] == pytest.approx(score_detections(frames[:3], 0.5)["ap"]) and np.isnan(bands["-180--90"]["ap"])


def test_a_sectors_flicker_is_the_mean_over_its_own_rays():
    from sixth_sense_flicker import sector_flicker
    angles = np.radians(np.array([-135.0, -45.0, 45.0, 135.0]))
    flicker = np.array([0.1, 0.2, 0.3, 0.4])
    assert sector_flicker(flicker, angles, 4) == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert sector_flicker(flicker, angles, 2) == pytest.approx([0.15, 0.35])
