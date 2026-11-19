"""`step2 --ignore-unseen-m`: DR-SPAAM's JRDB training targets in TAKHeLiPeD's trainer (item 122 (c)).

DR-SPAAM calls a beam background only beyond 0.8 m of every label, seen or not, and ignores the beams nearer a label
that are not a seen person's (`utils/train.py`'s `jrdb_targets`, which the cutout baseline trains with). Here that is an
ignore mask beside the person targets, so the two trainers must agree on which beams it silences; and JRDB's unseen
labels have to survive every subset the trainer takes of a split.
"""
import ast
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train import jrdb_targets, make_targets  # noqa: E402
from train_takheliped import FrameSplit, build_parser, first_recordings, fold_recordings, frames_from_dataset, ignore_near_labels  # noqa: E402

ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 181)


def _scene():
    """A wall at 6 m, one seen person at 3 m dead ahead and one unseen at 4 m off to the left -- well apart."""
    scan = np.full(len(ANGLES), 6.0)
    seen, unseen = np.array([[3.0, 0.0]]), np.array([[4.0, 0.9]])
    for r, phi in (seen[0], unseen[0]):
        near = np.abs(ANGLES - phi) < 0.08
        scan[near] = r
    return scan, seen, unseen


class TestTheMaskAgreesWithTheCutoutTrainer:
    def test_it_silences_exactly_the_beams_jrdb_targets_ignores(self):
        scan, seen, unseen = _scene()
        reference, _ = jrdb_targets(scan, ANGLES, seen, unseen, 0.4, 0.8)
        positives, _ = make_targets(scan, ANGLES, {3: [tuple(p) for p in seen]}, vote_collect_radius=0.4)
        mask = ignore_near_labels(scan, ANGLES, seen, unseen, 0.8, positives > 0)
        np.testing.assert_array_equal(positives > 0, reference == 3)
        np.testing.assert_array_equal(mask, reference == -1)

    def test_an_unseen_person_s_beams_are_ignored_not_background(self):
        scan, seen, unseen = _scene()
        mask = ignore_near_labels(scan, ANGLES, seen, unseen, 0.8, np.zeros(len(scan), bool))
        assert mask[np.abs(ANGLES - 0.9) < 0.05].all()

    def test_a_frame_with_no_labels_ignores_nothing(self):
        assert not ignore_near_labels(np.full(10, 5.0), ANGLES[:10], np.zeros((0, 2)), np.zeros((0, 2)), 0.8, np.zeros(10, bool)).any()


def _split(unseen):
    lengths = (3, 4, 2, 5)
    starts = np.concatenate([np.full(n, sum(lengths[:i])) for i, n in enumerate(lengths)])
    annotated = np.arange(len(starts))
    people = [np.array([[1.0 + a, 0.0]]) for a in annotated]
    return FrameSplit(np.zeros((len(starts), 4), np.float32), np.zeros((len(starts), 3), np.float32), starts, annotated, people,
                      people, [() for _ in annotated], time=np.arange(len(starts), dtype=float),
                      unseen=[np.array([[10.0 + a, 0.0]]) for a in annotated] if unseen else None)


class TestTheUnseenLabelsSurviveTheSubsets:
    def test_a_fold_keeps_its_frames_unseen_labels(self):
        out = fold_recordings(_split(True), 0, 2)
        assert [float(u[0, 0]) for u in out.unseen] == [10.0 + a for a in (0, 1, 2, 7, 8)]

    def test_the_first_recordings_keep_theirs(self):
        out = first_recordings(_split(True), 2)
        assert len(out.unseen) == len(out.annotated) == 7

    def test_a_split_without_them_stays_without(self):
        assert fold_recordings(_split(False), 1, 2).unseen is None

    def test_jrdb_s_hidden_labels_become_them_and_other_datasets_have_none(self):
        ds = SimpleNamespace(scans=[np.full((2, 4), 3.0)], scan_time=[np.arange(2.0)], odoms=[np.zeros(2, dtype=[("xya", np.float32, 3)])],
                             det_id=[np.array([0, 1])], idet2iscan=[{0: 0, 1: 1}], det_wp=[[np.zeros((0, 2)), np.zeros((0, 2))]],
                             det_hidden=[[np.array([[5.0, 0.1]]), np.zeros((0, 2))]])
        spec = train_takheliped.JRDB
        thin = SimpleNamespace(**{k: getattr(spec, k) for k in ("other_detections", "rated_range_m")},
                               thin=lambda x: x, real_people=spec.real_people)
        split = frames_from_dataset(ds, thin)
        assert len(split.unseen) == 2 and split.unseen[0].shape == (1, 2)
        del ds.det_hidden
        assert frames_from_dataset(ds, thin).unseen is None


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).ignore_unseen_m == 0.0

    def test_a_dataset_without_unseen_labels_is_refused(self):
        tree = ast.parse(inspect.getsource(train_takheliped.train_calibration))
        refusals = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "ignore_unseen_m" in ast.unparse(n.test)
                    and "unseen is None" in ast.unparse(n.test) and any(isinstance(x, ast.Raise) for x in ast.walk(n))]
        assert refusals

    def test_the_loss_takes_the_mask_only_under_the_flag(self):
        source = inspect.getsource(train_takheliped.train_calibration)
        assert "ignore_near_labels(" in source and "if args.ignore_unseen_m:" in source
