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

from cutout_range_split import authors_detections, frames_from_detections, parser  # noqa: E402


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


def _raw(frames: int = 2, beams: int = 40, seed: int = 0) -> dict:
    """A `return_raw` bundle as `evaluate_auc` hands it over: per frame a scan, beam-local votes and four-class confidences."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(-np.pi / 2, np.pi / 2, beams).astype(np.float32)
    confs = rng.uniform(0.0, 0.2, (frames, beams, 4)).astype(np.float32)
    confs[:, 10:14, 3] = 0.9
    confs[1, 25:28, 3] = 0.8
    return dict(scans=[rng.uniform(2.0, 6.0, beams).astype(np.float32) for _ in range(frames)],
                votes=[rng.normal(0.0, 0.05, (beams, 2)).astype(np.float32) for _ in range(frames)],
                confs=list(confs), angles=angles, pairs=[(0, 3), (1, 7)][:frames])


class TestTheAuthorsDecoder:
    """JRDB's cutout cells are read by their authors' suppression (decided 2026-12-23), so the band split has to read the
    same detections: `upstream_scoring.nms_detections` on each frame's person column, every frame keeping its pair."""

    def test_each_frame_is_their_suppression_on_its_own_scan(self):
        from upstream_scoring import WP_COLUMN, nms_detections
        raw = _raw()
        det = authors_detections(raw)
        for f in range(2):
            xy, scores = nms_detections(raw["scans"][f][None], raw["angles"], raw["confs"][f][:, WP_COLUMN], raw["votes"][f], min_dist=0.5)
            here = det["frames"] == f
            np.testing.assert_allclose(det["scores"][here], scores, rtol=1e-6)
            np.testing.assert_allclose(np.stack([det["x"][here], det["y"][here]], 1), xy, rtol=1e-5, atol=1e-6)

    def test_the_frames_keep_their_recording_and_annotation(self):
        det = authors_detections(_raw())
        assert det["pairs"] == [(0, 3), (1, 7)] and det["n_frames"] == 2

    def test_the_rejoined_frames_carry_the_authors_detections(self):
        det = authors_detections(_raw())
        frames = frames_from_detections(det, lambda s, d: np.zeros((0, 2)))
        assert sum(len(scores) for scores, _, _ in frames) == len(det["scores"]) > 0


class TestTheDecoderFlag:
    def test_the_vote_grid_stays_the_default(self):
        args = parser().parse_args(["--cutout", "c.pth", "--dataset", "jrdb", "--out", "o.json"])
        assert args.decoder == "vote-grid"

    def test_the_authors_suppression_is_asked_for_by_name(self):
        args = parser().parse_args(["--cutout", "c.pth", "--dataset", "jrdb", "--out", "o.json", "--decoder", "authors"])
        assert args.decoder == "authors"
