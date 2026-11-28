"""The head camera's people as labels on Sixth-Sense's test: how far they agree with OptiTrack, and adaptation on them.

Online adaptation was rejected because self-labels gave it only negatives; its reopen condition is a second sensor that
sees people, and Sixth-Sense's test recording carries one -- an RGB-D body tracker on the head camera, whose people
exist inside the camera's 65 deg (`humans_*_sensor`, `camera_fov_mask`) beside OptiTrack's over the full circle
(`TODO.md`, 2026-11-28). What these pin, on the synthetic recordings `test_sixth_sense_dataset.py` writes:

- the loader reads either source on the test split's full circle, and keeps each row's camera window;
- a person is inside the window when the ray nearest its bearing is; the tracker is scored against OptiTrack's people
  inside the window, one to one within the match radius;
- the adaptation's `camera` arm teaches the window alone: its people are people, its other beams background, every
  beam outside it out of the loss -- and `oracle-window` is the same rule with OptiTrack's people, the bound.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from place_adaptation import LABELS, WINDOW_LABELS, frame_labels  # noqa: E402
from sixth_sense_camera import agreement, in_window, window_people  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES, SixthSense_Dataset  # noqa: E402
from test_sixth_sense_dataset import recordings  # noqa: E402,F401


def _xy(r, phi):
    return np.array([-r * np.sin(phi), r * np.cos(phi)])


def _window(first, last):
    w = np.zeros(360, bool)
    w[first:last + 1] = True
    return w


class TestTheLoader:
    def test_the_full_circle_reads_the_tracker_s_people_when_asked(self, recordings):  # noqa: F811
        ds = SixthSense_Dataset(recordings, split="test", view="circle", labels="sensor", verbose=False)
        assert all(len(p) == 1 and p[0][0] == 2.5 for p in ds.det_wp[0])

    def test_by_default_the_test_is_optitrack_s(self, recordings):  # noqa: F811
        ds = SixthSense_Dataset(recordings, split="test", view="circle", verbose=False)
        assert all(sorted(p[:, 0].tolist()) == [3.0, 6.0] for p in ds.det_wp[0])

    def test_each_row_keeps_its_camera_window(self, recordings):  # noqa: F811
        ds = SixthSense_Dataset(recordings, split="test", view="circle", labels="sensor", verbose=False)
        masks = ds.camera_masks[0]
        assert masks.shape == (30, 360) and masks.dtype == bool
        for row, people in enumerate(ds.det_wp[0]):
            ray = int(np.argmin(np.abs(np.angle(np.exp(1j * (RAY_ANGLES - people[0][1]))))))
            assert masks[row, ray]

    def test_an_unknown_source_is_refused(self, recordings):  # noqa: F811
        with pytest.raises(ValueError, match="labels"):
            SixthSense_Dataset(recordings, split="test", view="circle", labels="camera", verbose=False)


class TestTheWindow:
    def test_a_person_is_inside_when_its_nearest_ray_is(self):
        window = _window(170, 190)                       # rays 170-190: bearings -10 to +10 deg
        people = np.stack([_xy(3.0, np.radians(5.0)), _xy(3.0, np.radians(40.0))])
        assert in_window(people, window, RAY_ANGLES).tolist() == [True, False]
        assert np.allclose(window_people(people, window, RAY_ANGLES), people[:1])

    def test_the_tracker_is_scored_against_optitrack_inside_the_window_alone(self):
        window = _window(170, 190)
        optitrack = [np.stack([_xy(3.0, 0.0), _xy(3.0, np.radians(60.0))])]     # the second is outside the window
        tracker = [np.stack([_xy(3.2, 0.0), _xy(5.0, np.radians(5.0))])]        # one match, one on no one
        r = agreement(tracker, optitrack, [window], RAY_ANGLES, radius=0.5)
        assert r["optitrack_in_window"] == 1 and r["tracker"] == 2
        assert r["recall"] == pytest.approx(1.0) and r["precision"] == pytest.approx(0.5)

    def test_agreement_is_also_split_by_range(self):
        window = _window(170, 190)
        r = agreement([np.stack([_xy(0.8, 0.0)])], [np.stack([_xy(0.8, 0.0), _xy(4.0, 0.0)])], [window], RAY_ANGLES,
                      radius=0.5, edges=(1.0, 3.0))
        assert r["by_range"]["0-1"]["recall"] == 1.0 and r["by_range"]["3-inf"]["recall"] == 0.0


class TestTheWindowLabels:
    def test_both_window_arms_are_label_arms(self):
        assert set(WINDOW_LABELS) == {"camera", "oracle-window"} and set(WINDOW_LABELS) <= set(LABELS)

    def test_inside_the_window_people_are_people_and_the_rest_background_outside_nothing(self):
        window, covered = _window(170, 190), np.zeros(360, bool)
        covered[178:183] = True
        people = np.stack([_xy(3.0, 0.0)])
        background, taught = frame_labels("camera", np.zeros(360, bool), np.zeros((0, 2)), people, covered, window=window)
        assert np.allclose(taught, people)
        assert background[170] and not background[180] and not background[100]

    def test_no_window_teaches_nothing(self):
        assert frame_labels("camera", np.zeros(360, bool), np.zeros((0, 2)), np.zeros((0, 2)), None, window=None) is None


def test_a_window_with_no_one_in_it_is_all_background():
    """An empty frame still teaches: with no person in the window, every beam in it is background."""
    window = _window(170, 190)
    background, taught = frame_labels("camera", np.zeros(360, bool), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(360, bool), window=window)
    assert len(taught) == 0 and (background == window).all()


class TestTheScanChecker:
    """The scan checker reads Sixth-Sense's fused scan, the one dataset it had not, so the fine temporal convolution's
    reopen condition -- jitter comparable to the match radius -- is read on every dataset."""

    def test_the_fused_scan_s_empty_rays_are_no_return(self):
        from scan_anomalies import DATASETS, SENSORS
        config = DATASETS["sixth-sense"]
        assert config["no_return_m"] < 10.0 and config["sensor"] in SENSORS

    def test_every_recording_is_read_as_its_own_scans_at_ten_hertz(self, recordings):  # noqa: F811
        from scan_anomalies import sixth_sense_segments
        segments = list(sixth_sense_segments(None, root=recordings))
        assert segments and all(s.scans.shape[1] == 360 for s in segments)
        times = segments[0].times
        assert np.allclose(np.diff(times), 0.1)
        assert len(segments[0].people) == len(times)
