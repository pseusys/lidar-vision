"""`utils/trajectory_predictability.py`: JRDB's identities read back from its label files, and the oracle forecast.

The identities are attached to the extracted rows by exact content, so the first tests pin that the extraction and
this script compute a frame's values with the same arithmetic, and that a row finds its own frame even where frames
lost a shared scan. The rest pin the forecast against tracks whose answer is known.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from extract_jrdb import box_polar, labels_on_scans  # noqa: E402
from trajectory_predictability import continuous_spans, forecast_errors, identities  # noqa: E402


def _boxes(*xy, first_id=0):
    return [{"label_id": f"pedestrian:{first_id + i}", "box": {"cx": x, "cy": y}} for i, (x, y) in enumerate(xy)]


class TestIdentities:
    def test_the_extraction_writes_exactly_what_box_polar_computes(self):
        labels = {"000000.pcd": _boxes((3.1, -0.4), (7.25, 2.0)), "000001.pcd": _boxes((1.0, 1.0))}
        people, _ = labels_on_scans(labels, {"000000.pcd": 0.0, "000001.pcd": 0.1}, np.array([0.0, 0.1]))
        assert np.array_equal(people[0], box_polar(labels["000000.pcd"]))
        assert np.array_equal(people[1], box_polar(labels["000001.pcd"]))

    def test_each_row_takes_its_own_frame_s_ids(self):
        frames = [(["a", "b"], np.array([[1.0, 0.1], [2.0, 0.2]])), (["c"], np.array([[3.0, 0.3]]))]
        assert identities([frames[0][1], frames[1][1]], frames) == [["a", "b"], ["c"]]

    def test_a_frame_that_lost_its_scan_is_skipped(self):
        frames = [(["a"], np.array([[1.0, 0.1]])), (["x"], np.array([[9.0, 0.9]])), (["c"], np.array([[3.0, 0.3]]))]
        assert identities([frames[0][1], frames[2][1]], frames) == [["a"], ["c"]]

    def test_an_empty_row_has_no_ids_and_does_not_lose_its_place(self):
        frames = [(["a"], np.array([[1.0, 0.1]])), ([], np.zeros((0, 2))), (["c"], np.array([[3.0, 0.3]]))]
        assert identities([frames[0][1], np.zeros((0, 2)), frames[2][1]], frames) == [["a"], [], ["c"]]

    def test_a_row_no_frame_matches_is_refused_rather_than_guessed(self):
        frames = [(["a"], np.array([[1.0, 0.1]]))]
        with pytest.raises(ValueError, match="matches no labelled frame"):
            identities([np.array([[1.0, 0.1000001]])], frames)


class TestForecast:
    def test_a_steady_walker_is_forecast_exactly_and_standing_still_misses_by_the_distance_walked(self):
        t = np.arange(0, 10, 0.1)
        xy = np.stack([1.2 * t, np.full_like(t, 2.0)], 1)
        errors = forecast_errors(t, xy, horizons=(1.0,), window_s=0.5)
        forecast, still = (np.asarray(e) for e in errors[1.0])
        assert len(forecast) > 50 and np.allclose(forecast, 0.0, atol=1e-9)
        # 1.2 m/s for the time to the outcome: 1 s, or within the tolerance of it where the track ends sooner
        assert np.median(still) == pytest.approx(1.2) and still.min() >= 1.2 * 0.8 - 1e-9 and still.max() <= 1.2 * 1.2 + 1e-9

    def test_someone_standing_is_forecast_exactly_either_way(self):
        t = np.arange(0, 5, 0.1)
        forecast, still = forecast_errors(t, np.tile([[3.0, -1.0]], (len(t), 1)), horizons=(1.0,), window_s=0.5)[1.0]
        assert np.allclose(forecast, 0.0) and np.allclose(still, 0.0)

    def test_a_turn_is_missed_by_the_forecast(self):
        t = np.arange(0, 4, 0.1)
        xy = np.where((t < 2)[:, None], np.stack([t, 0 * t], 1), np.stack([np.full_like(t, 2.0), t - 2], 1))
        forecast, _ = forecast_errors(t, xy, horizons=(1.0,), window_s=0.5)[1.0]
        assert max(forecast) > 0.5

    def test_no_partner_within_tolerance_means_no_pair(self):
        """Observations 3 s apart: neither a 0.5 s velocity nor a 1 s outcome exists, so nothing is scored."""
        assert forecast_errors(np.array([0.0, 3.0, 6.0]), np.zeros((3, 2)), horizons=(1.0,), window_s=0.5)[1.0] == ([], [])

    def test_the_outcome_is_measured_at_the_time_it_was_observed(self):
        """A sparse track: the outcome 1.1 s on is inside a 1 s horizon's tolerance, and the forecast runs to 1.1 s."""
        t = np.array([0.0, 0.5, 1.6])
        xy = np.stack([t, 0 * t], 1)
        forecast, still = forecast_errors(t, xy, horizons=(1.0,), window_s=0.5, tol=0.2)[1.0]
        assert np.allclose(forecast, [0.0]) and np.allclose(still, [1.1])


class TestSpans:
    def test_a_gap_longer_than_the_limit_splits_the_track(self):
        np.testing.assert_allclose(continuous_spans(np.array([0.0, 0.1, 0.2, 1.5, 1.6]), max_gap_s=0.5), [0.2, 0.1])

    def test_a_single_observation_is_a_span_of_no_length(self):
        np.testing.assert_allclose(continuous_spans(np.array([4.0]), max_gap_s=0.5), [0.0])

    def test_nothing_seen_is_no_span(self):
        assert len(continuous_spans(np.zeros(0), max_gap_s=0.5)) == 0
