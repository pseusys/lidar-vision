"""`utils/sixth_sense_baseline.py`'s own geometry: their detections, in the base frame, read inside the camera's crop the
way `SixthSense_Dataset` reads the labels, and handed to this project's scorer. Their model and scorer are not
exercised here -- they are downloaded code, run as released -- only what this project adds around them."""
import math
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from sixth_sense_baseline import in_crop, ours, readings, summarise, xy  # noqa: E402


def _at(score, rng, bearing):
    return [score, rng * math.cos(bearing), rng * math.sin(bearing)]


class TestTheCrop:
    def test_a_detection_inside_the_view_is_kept_and_turned_into_its_frame(self):
        kept = in_crop(np.array([_at(0.9, 3.0, 1.0)]), frame=0.8)
        np.testing.assert_allclose(kept, [_at(0.9, 3.0, 0.2)], atol=1e-9)

    def test_one_outside_is_dropped(self):
        assert len(in_crop(np.array([_at(0.9, 3.0, 1.0)]), frame=-0.5)) == 0

    def test_the_view_wraps_round_the_seam(self):
        kept = in_crop(np.array([_at(0.5, 2.0, math.pi - 0.1)]), frame=-math.pi + 0.1)
        np.testing.assert_allclose(kept, [_at(0.5, 2.0, -0.2)], atol=1e-9)


class TestTheHandOff:
    """Read at the scorer's operating point: AP over a handful of detections carries the curve's endpoint
    conventions, which say nothing about the hand-off."""

    def test_detections_on_every_person_are_all_found_and_all_right(self):
        people = [np.array([[2.0, 0.3]]), np.array([[4.0, -1.0], [1.5, 2.0]])]
        detections = [np.array([[0.9, *xy(p)[0]]]) for p in people[:1]] + [np.array([[0.8, *row] for row in xy(people[1])])]
        result = ours(detections, people)
        assert result["recall"] == 1.0 and result["precision"] == 1.0 and result["people"] == 3

    def test_a_detection_past_the_match_radius_is_a_miss(self):
        result = ours([np.array([[0.9, 2.0, 0.6]])], [np.array([[2.0, 0.0]])])
        assert result["recall"] == 0.0 and result["fn_per_frame"] == 1.0


class TestTheViewsEachSplitCanBeScoredOn:
    """Val is labelled by the body tracker inside the camera's view alone; OptiTrack's full circle, which their scorer
    reads, exists on the test recording only."""

    def test_test_reads_their_scorer_the_circle_and_the_crop(self):
        assert readings("test") == ("their_scorer", "ours_circle", "ours_crop")

    def test_val_reads_the_crop_alone(self):
        assert readings("val") == ("ours_crop",)


class TestTheTiming:
    def test_warm_up_rows_are_run_and_not_recorded(self, monkeypatch):
        import sixth_sense_baseline
        import torch

        calls = []
        monkeypatch.setattr(sixth_sense_baseline, "peaks", lambda pred: [])
        model = lambda x: calls.append(x.shape) or {"presence": torch.zeros(1, 4), "distance": torch.zeros(1, 4)}  # noqa: E731

        result = sixth_sense_baseline.latency(model, np.zeros((10, 3, 4), np.float32), 3, rows=5, device="cpu", warmup=3)

        assert len(calls) == 8
        assert result["frames"] == 5

    def test_the_gpu_warms_up_longer_than_the_published_cpu_row(self):
        """ROCm compiles its kernels on first use; the CPU row of 2026-12-05 warmed up on one row, and keeps it."""
        from sixth_sense_baseline import LATENCY_WARMUP

        assert LATENCY_WARMUP["cpu"] == 1 and LATENCY_WARMUP["cuda"] >= 20

    def test_each_phase_and_their_sum_per_row_are_summarised(self):
        result = summarise({"network": [1.0, 2.0, 3.0], "suppression": [1.0, 1.0, 4.0]})
        assert result["network"]["median"] == 2.0 and result["suppression"]["median"] == 1.0
        assert result["total"]["median"] == 3.0 and result["total"]["mean"] == 4.0
        assert result["frames"] == 3
