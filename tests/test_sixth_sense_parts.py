"""`utils/sixth_sense_parts.py`: TAKHeLiPeD's Sixth-Sense gap split part by part against the third parties' cells.

What must hold: inside and outside the camera's window cut detections and people alike at the window's edge; the range
bands hold a quarter of the people each; a detector whose frames do not reproduce its cell, or are not the same frames
as the others', stops the reading before any part is scored; and the gap is the seeds' mean against each reference.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import sixth_sense_parts as parts  # noqa: E402


def at(bearing_deg: float, r: float = 3.0) -> np.ndarray:
    """One point at `bearing_deg` (0 forward, counterclockwise) and `r` metres, in the project's frame."""
    phi = np.radians(bearing_deg)
    return np.array([[-r * np.sin(phi), r * np.cos(phi)]])


def hit(score: float = 0.9):
    return np.array([score]), at(0), at(0)


def test_the_window_is_half_the_cameras_crop_either_side():
    assert parts.HALF_WINDOW_DEG == 32.0


def test_the_window_cuts_detections_and_people_alike_at_its_edge():
    frame = (np.array([0.9, 0.8, 0.7]), np.concatenate([at(0), at(31.9), at(-40)]), np.concatenate([at(-31.9), at(90)]))
    (s_in, xy_in, gt_in), = parts.window_frames([frame], inside=True)
    (s_out, xy_out, gt_out), = parts.window_frames([frame], inside=False)
    assert list(s_in) == [0.9, 0.8] and list(s_out) == [0.7]
    assert np.allclose(xy_in, frame[1][:2]) and np.allclose(xy_out, at(-40))
    assert np.allclose(gt_in, at(-31.9)) and np.allclose(gt_out, at(90))


def test_the_range_bands_hold_a_quarter_of_the_people_each():
    rng = np.random.default_rng(0)
    people = [np.stack([rng.uniform(-5, 5, 4), rng.uniform(0.5, 8, 4)], 1) for _ in range(100)]
    edges = parts.quartile_edges(people)
    ranges = np.hypot(*np.concatenate(people).T)
    assert len(edges) == 5 and edges[0] == 0 and np.isinf(edges[-1])
    assert all(abs(int(((ranges >= lo) & (ranges < hi)).sum()) - 100) <= 1 for lo, hi in zip(edges[:-1], edges[1:]))


def test_every_property_is_read_and_the_window_holds_every_person_once():
    frames = [(np.array([0.9, 0.4]), np.concatenate([at(0), at(100)]), np.concatenate([at(0), at(100, 5.0), at(-20, 2.0)]))]
    table = parts.read_parts(frames, edges=(0.0, 2.5, np.inf))
    assert set(table) == {"window", "range", "people per frame"}
    assert table["window"]["inside"]["people"] + table["window"]["outside"]["people"] == 3
    assert sum(band["people"] for band in table["range"].values()) == 3


def test_a_detector_that_does_not_reproduce_its_cell_stops_the_reading():
    parts.reproduces("DR-SPAAM", 0.79685, 0.79690)
    with pytest.raises(SystemExit, match="DR-SPAAM"):
        parts.reproduces("DR-SPAAM", 0.7900, 0.7969)


def test_frames_that_are_not_the_same_frames_stop_the_reading():
    frames = [hit(), (np.zeros(0), np.zeros((0, 2)), np.concatenate([at(10), at(-50)]))]
    reordered = [hit(), (np.zeros(0), np.zeros((0, 2)), np.concatenate([at(-50), at(10)]))]
    parts.same_frames({"a": frames, "b": reordered})          # a frame's people in another order are its people
    with pytest.raises(SystemExit, match="b"):
        parts.same_frames({"a": frames, "b": frames[::-1]})
    with pytest.raises(SystemExit, match="b"):
        parts.same_frames({"a": frames, "b": frames[:1]})


def test_the_gap_is_the_seeds_mean_against_each_reference():
    table = {f"{parts.OURS} s0": {"window": {"inside": {"ap": 0.5}}}, f"{parts.OURS} s1": {"window": {"inside": {"ap": 0.7}}},
             "DR-SPAAM": {"window": {"inside": {"ap": 0.8}}}}
    assert parts.gaps(table, "DR-SPAAM")["window"]["inside"] == pytest.approx(-0.2)
