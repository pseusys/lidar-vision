"""`utils/cutout_range_split.py`: a cutout detector trained by `train.py`, scored band by band of range on any dataset.

What is pinned here is the one step of its own: rejoining `evaluate_auc`'s flat detections to their frames and people,
in the order `evaluate_auc` scored them, so that each band is read off the same detections that function's AP was.
"""
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from cutout_range_split import frames_from_detections  # noqa: E402


def test_each_frame_takes_its_own_detections_and_people():
    det = dict(scores=np.array([0.9, 0.2, 0.7], np.float32), x=np.array([0.0, 1.0, 2.0], np.float32),
               y=np.array([3.0, 4.0, 5.0], np.float32), frames=np.array([0, 2, 2]), pairs=[(0, 0), (0, 1), (1, 0)])
    people = {(0, 0): np.array([[0.0, 3.0]]), (0, 1): np.zeros((0, 2)), (1, 0): np.array([[2.0, 5.0], [9.0, 9.0]])}
    frames = frames_from_detections(det, lambda s, d: people[(s, d)])
    assert len(frames) == 3
    np.testing.assert_allclose(frames[0][0], [0.9]) and np.testing.assert_allclose(frames[0][1], [[0.0, 3.0]])
    assert len(frames[1][0]) == 0 and frames[1][1].shape == (0, 2) and frames[1][2].shape == (0, 2)
    np.testing.assert_allclose(frames[2][1], [[1.0, 4.0], [2.0, 5.0]])
    np.testing.assert_allclose(frames[2][2], people[(1, 0)])
