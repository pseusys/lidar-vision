"""`utils/class_confusion.py`: where one class's labels go and where its detections land.

The rules it must keep: a label is paired with a detection of its own class first, as the per-class AP pairs them, so a
walker user's own person label keeps its pedestrian detection; only what is left is paired across classes; every label
and every kept detection is counted exactly once; a detection below its class's threshold is not kept; and the per-beam
view reads background as what the softmax leaves, on the beams a label covers and no others.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from types import SimpleNamespace  # noqa: E402

from class_confusion import (FEW_BEAMS, beam_mass, class_places, confusion, frame_recordings, labels_by_range,  # noqa: E402
                             objects_by_range, outcomes_by_range, outcomes_by_view, share_beside, val_thresholds, view_of,
                             within_range_ap)
from train_takheliped import OPERATING_THRESHOLD  # noqa: E402

PED, WC, WA, NONE = 0, 1, 2, 3
THRESHOLDS = (0.3, 0.3, 0.3)
N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)


def labels(ped=(), wc=(), wa=()):
    return [np.asarray(x, np.float64).reshape(-1, 2) for x in (ped, wc, wa)]


def rows(*dets):
    """Detections `(class, score, x, y)`."""
    return np.asarray(dets, np.float64).reshape(-1, 4)


class TestConfusion:
    def test_a_walker_found_as_a_walker_is_on_the_diagonal(self):
        counts, _ = confusion([rows((WA, 0.8, 0.0, 2.1))], [labels(wa=[(0.0, 2.0)])], THRESHOLDS)
        assert counts[WA, WA] == 1 and counts.sum() == 1

    def test_a_walker_seen_only_as_a_pedestrian_is_called_a_pedestrian(self):
        counts, _ = confusion([rows((PED, 0.7, 0.0, 2.1))], [labels(wa=[(0.0, 2.0)])], THRESHOLDS)
        assert counts[WA, PED] == 1 and counts.sum() == 1

    def test_the_walker_users_person_label_takes_its_pedestrian_detection_first(self):
        # The pedestrian detection lies within the radius of both labels; it is the person label's, so the walker is missed.
        counts, _ = confusion([rows((PED, 0.7, 0.0, 2.4))], [labels(ped=[(0.0, 2.45)], wa=[(0.0, 2.0)])], THRESHOLDS)
        assert counts[PED, PED] == 1 and counts[WA, NONE] == 1 and counts[WA, PED] == 0

    def test_a_detection_below_its_class_threshold_is_not_kept(self):
        counts, _ = confusion([rows((WA, 0.2, 0.0, 2.0), (PED, 0.2, 0.0, 2.1))], [labels(wa=[(0.0, 2.0)])], (0.1, 0.3, 0.3))
        assert counts[WA, PED] == 1 and counts[NONE, WA] == 0 and counts.sum() == 1

    def test_a_walker_detection_on_no_label_is_a_false_positive(self):
        counts, _ = confusion([rows((WA, 0.9, 5.0, 5.0))], [labels(ped=[(0.0, 2.0)])], THRESHOLDS)
        assert counts[NONE, WA] == 1 and counts[PED, NONE] == 1

    def test_beyond_the_radius_nothing_matches(self):
        counts, _ = confusion([rows((WA, 0.9, 0.0, 2.6))], [labels(wa=[(0.0, 2.0)])], THRESHOLDS, radius=0.5)
        assert counts[WA, NONE] == 1 and counts[NONE, WA] == 1

    def test_a_duplicate_beside_a_found_walker_is_a_detection_on_no_label(self):
        counts, _ = confusion([rows((WA, 0.9, 0.0, 2.0), (PED, 0.6, 0.0, 2.1))], [labels(wa=[(0.0, 2.0)])], THRESHOLDS)
        assert counts[WA, WA] == 1 and counts[NONE, PED] == 1 and counts[WA, PED] == 0

    def test_every_label_and_every_kept_detection_is_counted_once(self):
        rng = np.random.default_rng(0)
        frames, labs = [], []
        for _ in range(40):
            frames.append(np.column_stack([rng.integers(0, 3, 6), rng.random(6), rng.random((6, 2)) * 4]))
            labs.append([rng.random((int(rng.integers(0, 4)), 2)) * 4 for _ in range(3)])
        counts, _ = confusion(frames, labs, THRESHOLDS)
        for c in range(3):
            assert counts[c].sum() == sum(len(lab[c]) for lab in labs)
            assert counts[:, c].sum() == sum(int(((f[:, 0] == c) & (f[:, 1] >= THRESHOLDS[c])).sum()) for f in frames)
        assert counts[NONE, NONE] == 0

    def test_each_cell_keeps_the_scores_of_its_detections(self):
        _, scores = confusion([rows((PED, 0.7, 0.0, 2.1)), rows((PED, 0.5, 0.0, 2.0))],
                              [labels(wa=[(0.0, 2.0)]), labels(wa=[(0.0, 2.0)])], THRESHOLDS)
        assert sorted(scores[(WA, PED)]) == [0.5, 0.7]


class TestOutcomesByRange:
    def test_each_label_lands_in_its_range_band_with_its_outcome(self):
        frames = [rows((WA, 0.9, 0.0, 1.0), (PED, 0.9, 0.0, 5.0))]
        labs = [labels(wa=[(0.0, 1.0), (0.0, 5.0), (0.0, 8.0)])]
        bands = outcomes_by_range(frames, labs, THRESHOLDS, WA, (2.0, 7.0))
        assert bands == {"<2": {"walker": 1, "pedestrian": 0, "wheelchair": 0, "nothing": 0},
                         "2-7": {"walker": 0, "pedestrian": 1, "wheelchair": 0, "nothing": 0},
                         ">=7": {"walker": 0, "pedestrian": 0, "wheelchair": 0, "nothing": 1}}


class TestViewOf:
    """A walking aid is pushed ahead of its user, so where it lies against its user along the sensor's ray says which
    side of the user the sensor sees."""

    def test_an_aid_beyond_its_user_shows_the_user_from_behind(self):
        assert view_of(np.array([0.0, 2.45]), np.array([[0.0, 2.0]])) == "from behind"

    def test_an_aid_before_its_user_shows_the_user_from_the_front(self):
        assert view_of(np.array([0.0, 1.55]), np.array([[0.0, 2.0]])) == "from the front"

    def test_an_aid_beside_its_user_shows_the_user_from_the_side(self):
        assert view_of(np.array([0.45, 2.0]), np.array([[0.0, 2.0]])) == "from the side"

    def test_no_person_within_the_user_radius_leaves_the_aid_alone(self):
        assert view_of(np.array([0.0, 2.0]), np.array([[0.0, 4.0]])) == "alone"
        assert view_of(np.array([0.0, 2.0]), np.zeros((0, 2))) == "alone"

    def test_the_nearest_person_is_the_user(self):
        assert view_of(np.array([0.0, 2.45]), np.array([[1.5, 2.6], [0.0, 2.0]])) == "from behind"

    def test_the_ray_is_the_users_own_not_the_forward_axis(self):
        assert view_of(np.array([2.45, 0.0]), np.array([[2.0, 0.0]])) == "from behind"
        assert view_of(np.array([2.0, 0.45]), np.array([[2.0, 0.0]])) == "from the side"


class TestOutcomesByView:
    def test_each_label_lands_in_its_recording_and_view_with_its_outcome(self):
        frames = [rows((WA, 0.9, 0.0, 2.45)), rows((WC, 0.9, 0.0, 1.55)), rows(), rows((WA, 0.9, 0.0, 5.45))]
        labs = [labels(ped=[(0.0, 2.0)], wa=[(0.0, 2.45)]), labels(ped=[(0.0, 2.0)], wa=[(0.0, 1.55)]),
                labels(wa=[(0.0, 2.0)]), labels(ped=[(0.0, 5.0)], wa=[(0.0, 5.45)])]
        out = outcomes_by_view(frames, labs, THRESHOLDS, WA, ["run_a", "run_a", "run_b", "run_b"])
        empty = {"pedestrian": 0, "wheelchair": 0, "walker": 0, "nothing": 0}
        assert out["run_a"] == {"from behind": {**empty, "walker": 1}, "from the side": empty,
                                "from the front": {**empty, "wheelchair": 1}, "alone": empty}
        assert out["run_b"]["alone"] == {**empty, "nothing": 1} and out["run_b"]["from behind"] == {**empty, "walker": 1}
        assert out["all"]["from behind"] == {**empty, "walker": 2}

    def test_labels_past_the_range_are_left_out(self):
        frames = [rows((WA, 0.9, 0.0, 2.45)), rows((WA, 0.9, 0.0, 5.45))]
        labs = [labels(ped=[(0.0, 2.0)], wa=[(0.0, 2.45)]), labels(ped=[(0.0, 5.0)], wa=[(0.0, 5.45)])]
        out = outcomes_by_view(frames, labs, THRESHOLDS, WA, ["run_a", "run_a"], within_m=4.0)
        assert out["all"]["from behind"]["walker"] == 1


class TestFrameRecordings:
    def test_each_annotated_frame_takes_its_recordings_name(self):
        split = SimpleNamespace(start=np.array([0, 0, 0, 3, 3, 5, 5]), annotated=np.array([1, 4, 6, 0]))
        assert frame_recordings(split, ["a", "b", "c"]) == ["a", "b", "c", "a"]


class TestWithinRange:
    def test_labels_and_detections_past_the_range_leave_the_score(self):
        # A far false walker outranks every near one; if it were scored, it would sit at the top of the curve.
        frames = [rows((WA, 0.9, 0.0, 1.0), (WA, 0.2, 2.0, 2.0), (WA, 0.95, 0.0, 9.0)) for _ in range(5)]
        labs = [labels(wa=[(0.0, 1.0), (0.0, 8.0)]) for _ in range(5)]
        near = within_range_ap(frames, labs, 4.0)["walker"]
        without_far = within_range_ap([f[:2] for f in frames], [labels(wa=[(0.0, 1.0)]) for _ in range(5)], 30.0)["walker"]
        whole = within_range_ap(frames, labs, 30.0)["walker"]
        assert near["people"] == 5 and near["ap"] == without_far["ap"] and whole["ap"] < near["ap"] - 0.3

    def test_a_class_with_no_label_within_the_range_has_no_ap(self):
        ap = within_range_ap([rows((WA, 0.9, 0.0, 9.0))], [labels(wa=[(0.0, 9.0)])], 4.0)
        assert ap["walker"]["people"] == 0 and np.isnan(ap["walker"]["ap"])


class TestClassPlaces:
    def test_segments_of_one_recording_are_one_place_and_left_out_recordings_are_skipped(self):
        recordings = [("run_a-a.bag", np.array([1.0, 3.0])), ("run_a-b.bag", np.array([5.0])),
                      ("run_b.bag", np.array([9.0])), ("run_c.bag", np.array([2.0]))]
        split_of = {"run_a-a.bag": "test", "run_a-b.bag": "test", "run_b.bag": "train"}
        out = class_places(recordings, split_of, (2.0, 4.0, 7.0))
        assert out["test"]["places"] == {"run_a": 3} and out["train"]["places"] == {"run_b": 1}
        assert out["test"]["labels"] == 3 and out["val"]["labels"] == 0
        assert out["test"]["by_range"] == {"<2": 1, "2-4": 1, "4-7": 1, ">=7": 0}

    def test_views_are_counted_per_split_and_per_place(self):
        recordings = [("run_a-a.bag", np.array([1.0, 3.0])), ("run_a-b.bag", np.array([5.0])), ("run_b.bag", np.array([9.0]))]
        split_of = {"run_a-a.bag": "test", "run_a-b.bag": "test", "run_b.bag": "train"}
        views = {"run_a-a.bag": ["from behind", "alone"], "run_a-b.bag": ["from behind"], "run_b.bag": ["from the front"]}
        out = class_places(recordings, split_of, (2.0, 4.0, 7.0), views)
        assert out["test"]["by_view"] == {"from behind": 2, "from the side": 0, "from the front": 0, "alone": 1}
        assert out["test"]["views_by_place"] == {"run_a": {"from behind": 2, "from the side": 0, "from the front": 0, "alone": 1}}
        assert out["train"]["by_view"]["from the front"] == 1
        assert "by_view" not in class_places(recordings, split_of, (2.0, 4.0, 7.0))["test"]


class TestLabelsByRange:
    """`--ranges`: every class's labels band by band, from each frame's labels as (range, bearing), with no network."""

    def test_each_class_counts_its_own_labels_and_an_edge_falls_in_the_band_above(self):
        frames = [labels(ped=[(1.0, 0.0), (2.0, 0.3)], wa=[(4.5, -0.2)]), labels(ped=[(3.9, 0.0)], wc=[(7.0, 0.1)])]
        out = labels_by_range(frames, ("pedestrian", "wheelchair", "walker"), (2.0, 4.0, 7.0))
        assert out["pedestrian"] == {"<2": 1, "2-4": 2, "4-7": 0, ">=7": 0}
        assert out["wheelchair"] == {"<2": 0, "2-4": 0, "4-7": 0, ">=7": 1}
        assert out["walker"] == {"<2": 0, "2-4": 0, "4-7": 1, ">=7": 0}

    def test_a_one_class_dataset_reads_its_empty_frames_as_nothing(self):
        frames = [(np.empty((0, 2)),), (np.array([[5.0, 0.0], [12.0, 1.0]]),)]
        assert labels_by_range(frames, ("pedestrian",), (2.0, 4.0, 7.0, 10.0)) == \
            {"pedestrian": {"<2": 0, "2-4": 0, "4-7": 1, "7-10": 0, ">=10": 1}}


class TestBeamMass:
    @staticmethod
    def frame(probs_on, probs_off, beams=slice(198, 203), r=3.0):
        scan = np.full(N_BEAMS, 10.0)
        scan[beams] = r
        probs = np.tile(np.asarray(probs_off, np.float32), (N_BEAMS, 1))
        probs[beams] = probs_on
        return scan, probs

    def test_background_is_what_the_softmax_leaves(self):
        scan, probs = self.frame((0.1, 0.0, 0.3), (0.9, 0.0, 0.0))
        at = 3.0 * np.array([-np.sin(ANGLES[200]), np.cos(ANGLES[200])])
        mass, objects = beam_mass([(scan, probs)], [labels(wa=[at])], ANGLES, (0.35, 0.6, 0.4))
        assert objects[WA] == 1
        np.testing.assert_allclose(mass[WA], [0.6, 0.1, 0.0, 0.3], atol=1e-6)

    def test_beams_outside_the_label_radius_do_not_count(self):
        scan, probs = self.frame((0.0, 0.0, 1.0), (0.9, 0.0, 0.0))
        at = 3.0 * np.array([-np.sin(ANGLES[200]), np.cos(ANGLES[200])])
        mass, _ = beam_mass([(scan, probs)], [labels(wa=[at])], ANGLES, (0.35, 0.6, 0.4))
        np.testing.assert_allclose(mass[WA], [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    def test_a_label_no_beam_reaches_is_left_out(self):
        scan, probs = self.frame((0.0, 0.0, 1.0), (0.9, 0.0, 0.0))
        mass, objects = beam_mass([(scan, probs)], [labels(wa=[(0.0, 20.0)])], ANGLES, (0.35, 0.6, 0.4))
        assert objects[WA] == 0 and np.isnan(mass[WA]).all()


class TestObjectsByRange:
    """Per class and range band: how many beams the class's label radius takes in on each object -- the beams its
    targets train -- and what the softmax puts on them, so a class that fades with range shows whether it is short of
    beams or misread on the beams it has."""

    RADII = (0.35, 0.6, 0.4)

    @staticmethod
    def frame(r, beams, probs_on=(0.0, 0.1, 0.6)):
        scan = np.full(N_BEAMS, 29.99)
        scan[beams] = r
        probs = np.zeros((N_BEAMS, 3), np.float32)
        probs[beams] = probs_on
        return scan, probs

    def test_each_object_counts_its_beams_in_its_band_and_its_mass_where_it_has_one(self):
        frames = [self.frame(1.0, slice(223, 228)), self.frame(5.0, slice(225, 226)), self.frame(9.0, slice(0, 0))]
        ahead = float(ANGLES[225])
        labs = [labels(wa=[(r * -np.sin(ahead), r * np.cos(ahead))]) for r in (1.0, 5.0, 9.0)]
        out = objects_by_range(frames, labs, ANGLES, self.RADII, (2.0, 4.0, 7.0))["walker"]
        assert (out["<2"]["objects"], out["<2"]["beams"], out["<2"]["few_beams"]) == (1, 5.0, 0.0)
        assert (out["4-7"]["objects"], out["4-7"]["beams"], out["4-7"]["few_beams"]) == (1, 1.0, 1.0)
        assert (out[">=7"]["objects"], out[">=7"]["beams"], out[">=7"]["few_beams"]) == (1, 0.0, 1.0)
        assert out["<2"]["mass"] == pytest.approx({"background": 0.3, "pedestrian": 0.0, "wheelchair": 0.1, "walker": 0.6})
        assert np.isnan(out[">=7"]["mass"]["walker"]) and out["2-4"]["objects"] == 0

    def test_beams_outside_the_class_radius_are_not_the_objects(self):
        ahead = float(ANGLES[225])
        out = objects_by_range([self.frame(3.0, slice(225, 226))], [labels(wa=[(3.6 * -np.sin(ahead), 3.6 * np.cos(ahead))])],
                               ANGLES, self.RADII, (2.0, 4.0, 7.0))["walker"]
        assert out["2-4"]["beams"] == 0.0 and out["2-4"]["few_beams"] == 1.0

    def test_few_means_at_most_two_beams(self):
        assert FEW_BEAMS == 2


class TestShareBeside:
    def test_the_share_of_walkers_with_a_person_label_near(self):
        labs = [labels(ped=[(0.0, 2.4)], wa=[(0.0, 2.0)]), labels(ped=[(0.0, 5.0)], wa=[(0.0, 2.0)])]
        assert share_beside(labs, WA, PED, (0.3, 0.5, 5.0)) == {0.3: 0.0, 0.5: 0.5, 5.0: 1.0}

    def test_no_walker_gives_no_share(self):
        assert np.isnan(share_beside([labels(ped=[(0.0, 2.0)])], WA, PED, (0.5,))[0.5])


class TestValThresholds:
    def test_each_class_takes_its_own_peak_f1_threshold(self):
        frames = [rows((PED, 0.8, 0.0, 2.0), (PED, 0.2, 3.0, 3.0), (WA, 0.6, 1.0, 1.0)) for _ in range(5)]
        labs = [labels(ped=[(0.0, 2.0)], wa=[(1.0, 1.0)]) for _ in range(5)]
        t = val_thresholds(frames, labs)
        assert 0.2 < t[PED] <= np.float32(0.8) and t[WA] <= np.float32(0.6)

    def test_a_detection_at_the_chosen_threshold_is_kept(self):
        frames = [rows((PED, 0.8, 0.0, 2.0), (PED, 0.2, 3.0, 3.0)) for _ in range(5)]
        labs = [labels(ped=[(0.0, 2.0)]) for _ in range(5)]
        counts, _ = confusion(frames, labs, val_thresholds(frames, labs))
        assert counts[PED, PED] == 5 and counts[PED, NONE] == 0

    def test_a_class_never_detected_keeps_the_operating_threshold(self):
        frames = [rows((PED, 0.8, 0.0, 2.0))]
        t = val_thresholds(frames, [labels(ped=[(0.0, 2.0)], wc=[(4.0, 4.0)])])
        assert t[WC] == OPERATING_THRESHOLD and t[WA] == OPERATING_THRESHOLD
