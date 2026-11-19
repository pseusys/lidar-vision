"""`step2 --roll-deg`: the sensor yawed a random number of beams, the scan and its labels together (item 78).

It attacks absolute-beam-position memorisation -- "beam 200 is the doorway in this room". A scan that is not a full
circle loses the beams it rolls past one edge and reads the beams it opens at the other as no return, like a turned
sensor; JRDB's full circle wraps. These tests pin that a return and the label on it move together, and that nothing
moves when the flag is off.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train_takheliped import build_parser, roll_scan  # noqa: E402

N = 20
ANGLES = np.linspace(-np.pi / 4, np.pi / 4, N)
MAX = 10.0


def _scan_with_a_return_at(beam, r=3.0):
    scan = np.full(N, MAX)
    scan[beam] = r
    return scan


class TestARolledScan:
    def test_the_return_moves_up_the_grid_by_the_shift(self):
        rolled, _, _ = roll_scan(_scan_with_a_return_at(5), np.zeros((0, 2)), (), ANGLES, 3, MAX, full_circle=False)
        assert np.argmin(rolled) == 8 and rolled[8] == 3.0

    def test_the_label_on_the_return_moves_with_it(self):
        person = np.array([[3.0, ANGLES[5]]])
        rolled, people, _ = roll_scan(_scan_with_a_return_at(5), person, (), ANGLES, 3, MAX, full_circle=False)
        assert people[0, 0] == 3.0 and people[0, 1] == pytest.approx(ANGLES[8])

    def test_the_other_classes_move_too(self):
        other = (np.array([[2.0, ANGLES[10]]]),)
        _, _, others = roll_scan(_scan_with_a_return_at(10), np.zeros((0, 2)), other, ANGLES, -4, MAX, full_circle=False)
        assert others[0][0, 1] == pytest.approx(ANGLES[6])

    def test_the_beams_it_opens_read_as_no_return(self):
        rolled, _, _ = roll_scan(np.full(N, 2.0), np.zeros((0, 2)), (), ANGLES, 3, MAX, full_circle=False)
        assert (rolled[:3] == MAX).all() and (rolled[3:] == 2.0).all()
        rolled, _, _ = roll_scan(np.full(N, 2.0), np.zeros((0, 2)), (), ANGLES, -3, MAX, full_circle=False)
        assert (rolled[-3:] == MAX).all() and (rolled[:-3] == 2.0).all()

    def test_a_label_rolled_past_the_edge_is_gone_with_its_return(self):
        person = np.array([[3.0, ANGLES[18]]])
        rolled, people, _ = roll_scan(_scan_with_a_return_at(18), person, (), ANGLES, 4, MAX, full_circle=False)
        assert len(people) == 0 and (rolled == MAX).all()

    def test_a_full_circle_wraps_the_return_and_the_label(self):
        angles = np.linspace(-np.pi, np.pi, N, endpoint=False)
        person = np.array([[3.0, angles[18]]])
        rolled, people, _ = roll_scan(_scan_with_a_return_at(18), person, (), angles, 4, MAX, full_circle=True)
        assert np.argmin(rolled) == 2
        assert people[0, 1] == pytest.approx(angles[2])

    def test_the_scan_it_was_given_is_left_alone(self):
        scan = _scan_with_a_return_at(5)
        roll_scan(scan, np.array([[3.0, ANGLES[5]]]), (), ANGLES, 3, MAX, full_circle=False)
        assert np.argmin(scan) == 5


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).roll_deg == 0.0

    def test_it_takes_a_yaw_in_degrees(self):
        assert build_parser().parse_args(["step2", "--roll-deg", "30"]).roll_deg == 30.0

    def test_the_training_loop_rolls_only_under_the_flag(self):
        tree = ast.parse(inspect.getsource(train_takheliped.train_calibration))
        guarded = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "roll_deg" in ast.unparse(n.test)
                   and "roll_scan" in ast.unparse(n)]
        assert guarded, "train_calibration never calls roll_scan under args.roll_deg"
