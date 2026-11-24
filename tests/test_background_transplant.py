"""`step2 --transplant`: a real enclosed background laid over a training scan (an alternative to the synthetic room).

`min(r, r_donor)`, where the donor is an annotated training scan with nothing labelled in it and an enclosed geometry,
gives real walls, doors and clutter in place of a synthetic rectangle. As with the room, the donor is pushed behind
every labelled object, so no label is hidden and the person-in-front-of-a-wall case is what gets trained.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train_takheliped import FrameSplit, build_parser, transplant, transplant_donors  # noqa: E402

ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 91)


def _split(medians, labelled):
    """One recording of len(medians) annotated frames, each a flat scan at its median, people where `labelled` says."""
    n = len(medians)
    scans = np.repeat(np.asarray(medians, np.float32)[:, None], len(ANGLES), axis=1)
    people = [np.array([[2.0, 0.0]]) if l else np.zeros((0, 2)) for l in labelled]
    return FrameSplit(scans, np.zeros((n, 3), np.float32), np.zeros(n, int), np.arange(n), people, people, [() for _ in range(n)],
                      time=np.arange(n, dtype=float))


class TestTheDonors:
    def test_an_empty_enclosed_scan_lends_and_an_open_or_occupied_one_does_not(self):
        split = _split([1.5, 1.6, 9.0, 9.5, 1.4, 9.2, 9.1, 9.3], [False, True, False, False, False, False, False, False])
        np.testing.assert_array_equal(transplant_donors(split, quantile=0.4), [0, 4])

    def test_a_labelled_object_also_disqualifies_a_donor(self):
        split = _split([1.5, 9.0, 9.0, 9.0], [False] * 4)
        split.other_by_class[0] = (np.array([[3.0, 0.2]]),)
        assert len(transplant_donors(split, quantile=0.5)) == 0


class TestTheTransplant:
    def test_each_beam_reads_the_nearer_of_its_own_return_and_the_donor_s(self):
        scan, donor = np.full(len(ANGLES), 8.0), np.full(len(ANGLES), 3.0)
        donor[:10] = 12.0
        out = transplant(scan, np.zeros((0, 2)), (), ANGLES, donor, np.random.default_rng(0))
        assert (out[:10] == 8.0).all() and (out[10:] == 3.0).all()

    def test_a_person_in_front_of_the_donor_s_wall_is_never_hidden(self):
        scan = np.full(len(ANGLES), 8.0)
        person = np.array([[4.0, 0.0]])
        near = np.abs(ANGLES) < 0.08
        scan[near] = 4.0
        out = transplant(scan, person, (), ANGLES, np.full(len(ANGLES), 2.5), np.random.default_rng(0))
        assert (out[near] == 4.0).all()                                # the person's own returns are untouched
        assert (out[~near] <= 2.5 + 1e-6).sum() > 0                    # the donor's wall still stands elsewhere

    def test_the_wall_behind_a_person_stands_at_a_drawn_margin_past_them(self):
        scan = np.full(len(ANGLES), 10.0)
        out = transplant(scan, np.array([[4.0, 0.0]]), (), ANGLES, np.full(len(ANGLES), 2.0), np.random.default_rng(1))
        ahead = out[np.argmin(np.abs(ANGLES))]
        assert 4.0 + 0.2 - 1e-6 <= ahead <= 4.0 + 1.0 + 1e-6

    def test_the_scan_it_was_given_is_left_alone(self):
        scan = np.full(len(ANGLES), 8.0)
        transplant(scan, np.zeros((0, 2)), (), ANGLES, np.full(len(ANGLES), 3.0), np.random.default_rng(0))
        assert (scan == 8.0).all()


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).transplant == 0.0

    def test_the_loop_transplants_only_under_the_flag_and_refuses_without_donors(self):
        source = inspect.getsource(train_takheliped.train_calibration)
        tree = ast.parse(source)
        guarded = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "args.transplant" in ast.unparse(n.test) and "transplant_background(" in ast.unparse(n)]
        assert guarded and "no training scan can lend" in source
