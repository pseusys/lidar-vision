"""The model-free properties a deployment can measure before choosing a stage 2.

The per-beam norm wins on DROW and loses on FROG, and the condition that says which to use has to be a property of
the data, computable from scans and labels without a trained model. These tests pin the arithmetic of the candidates:
where a split's scan geometry falls in its training split's, how crowded and how empty its annotated frames are, how
far its people stand, and how many beams a person spans at the sensor's spacing.
"""
import sys
from math import atan, radians
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from dataset_properties import beams_across, geometry_shift, people_summary  # noqa: E402


class TestGeometryShift:
    def test_the_test_split_is_read_against_the_training_split_s_percentiles(self):
        train = np.arange(1.0, 101.0)                     # p10 10.9 m, p25 25.75 m
        r = geometry_shift(train, np.array([5.0, 20.0, 50.0, 80.0]))
        assert r["test_under_train_p10"] == 0.25 and r["test_under_train_p25"] == 0.5
        assert r["train_quartiles_m"] == pytest.approx(np.percentile(train, [25, 50, 75]).tolist())
        assert r["test_quartiles_m"] == pytest.approx(np.percentile([5.0, 20.0, 50.0, 80.0], [25, 50, 75]).tolist())

    def test_a_scan_with_no_return_in_range_is_left_out_rather_than_counted(self):
        train = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
        r = geometry_shift(train, np.array([np.nan, 0.5, 10.0]))
        assert r["test_scans"] == 2 and r["test_under_train_p25"] == 0.5


class TestPeopleSummary:
    PEOPLE = [np.zeros((0, 2)), np.array([[3.0, 0.0]]), np.array([[0.0, 6.0], [1.0, 0.0]])]
    OTHERS = [np.array([[2.0, 0.0]]), np.zeros((0, 2)), np.zeros((0, 2))]

    def test_density_emptiness_and_look_alikes_are_shares_of_annotated_frames(self):
        r = people_summary(self.PEOPLE, self.OTHERS)
        assert r["frames"] == 3 and r["people"] == 3
        assert r["people_per_frame"] == 1.0
        assert r["person_free_share"] == pytest.approx(1 / 3)
        assert r["look_alike_share"] == pytest.approx(1 / 3)

    def test_the_people_s_range_is_read_over_every_person(self):
        r = people_summary(self.PEOPLE, self.OTHERS)
        assert r["range_quartiles_m"] == pytest.approx(np.percentile([3.0, 6.0, 1.0], [25, 50, 75]).tolist())
        assert r["past_5m_share"] == pytest.approx(1 / 3)

    def test_a_one_class_dataset_has_no_look_alikes(self):
        r = people_summary(self.PEOPLE, [np.zeros((0, 2))] * 3)
        assert r["look_alike_share"] == 0.0


def test_a_person_spans_fewer_beams_the_further_away_and_the_coarser_the_spacing():
    assert beams_across(2.0, 0.5) == pytest.approx(2 * atan(0.25 / 2.0) / radians(0.5))
    assert beams_across(2.0, 0.25) == pytest.approx(2 * beams_across(2.0, 0.5))
    assert beams_across(8.0, 0.5) < beams_across(2.0, 0.5)
