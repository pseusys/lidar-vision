"""Sixth-Sense's memory fed the full circle, its loss and its AP kept inside the camera's window (decided 2026-12-04).

Trained on the camera's crop, the memory loses on Sixth-Sense's test because the head pans: a person who left the
window starts a new slot when they come back, a fixed object finds its old one, and the memory reads an old slot as a
person. The same weights fed the full circle and scored inside the window lose a fraction of that. Here the memory is
also *trained* that way: it reads every candidate round the circle, as the robot's laser sees them, and the loss and
val's AP read only the candidates inside the window, the one place the labels exist. What must hold:

- a frame's window is its camera's axis in the sensor frame; a frame without one -- every other dataset -- holds every
  candidate, so nothing measured before moves;
- inside is within the crop's half-width of that axis, by bearing in this project's laser frame (x = -r sin(phi),
  y = r cos(phi)), round the seam;
- the candidates outside still reach the memory; neither the loss nor the AP reads them;
- `sixth-sense-window` is the full circle with the crop's labels, on every split.
"""
import ast
import inspect
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import train_takheliped  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import CROP_RAYS, circle_angles  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory, SlotRules  # noqa: E402
from train_takheliped import (DATASETS, WINDOW_HALF_RAD, FrameSplit, SequenceCandidates, build_candidates,  # noqa: E402
                              calibration_frames, drow_annotation_pattern, evaluate, evaluation_segments, first_recordings,
                              fold_recordings, frames_from_dataset, gather, in_window, pack, read_candidate_cache)

WINDOW = DATASETS["sixth-sense-window"]


def _xy(r, phi):
    return [-r * math.sin(phi), r * math.cos(phi)]


def recording(n, xy, window=None, gt=()):
    """`n` frames, each with the candidates at `xy` `[P, 2]` and the labels `gt` `[G, 2]`, and the window `window` `[n]`."""
    p, g = len(xy), max(1, len(gt))
    seq = SequenceCandidates(
        xy=np.tile(np.asarray(xy, np.float32), (n, 1, 1)), score=np.full((n, p), 0.6, np.float32), valid=np.ones((n, p), bool),
        target=np.zeros((n, p), bool), pose=np.zeros((n, 3), np.float32), time=np.arange(n) * 0.1, annotated=np.ones(n, bool),
        gt_xy=np.zeros((n, g, 2), np.float32), gt_valid=np.zeros((n, g), bool), gt_covered=np.zeros((n, g), bool),
        features=np.zeros((n, p, 0), np.float16), free_range=np.full((n, WINDOW.sectors), 10.0, np.float16),
        window=None if window is None else np.asarray(window, np.float32))
    if len(gt):
        seq.gt_xy[:, :len(gt)], seq.gt_valid[:, :len(gt)] = np.asarray(gt, np.float32), True
    return seq


class TestInWindow:
    def test_its_half_width_is_the_crop_s(self):
        assert WINDOW_HALF_RAD == pytest.approx(math.radians(CROP_RAYS / 2))

    def test_it_reads_the_laser_frame_s_bearing(self):
        xy = torch.tensor([[_xy(2.0, 0.3), _xy(2.0, 0.7), _xy(2.0, -0.3)]])
        assert in_window(xy, torch.tensor([0.0])).tolist() == [[True, False, True]]
        assert in_window(xy, torch.tensor([0.6])).tolist() == [[True, True, False]]

    def test_it_wraps_round_the_seam(self):
        xy = torch.tensor([[_xy(2.0, -math.pi + 0.05), _xy(2.0, 0.0)]])
        assert in_window(xy, torch.tensor([math.pi])).tolist() == [[True, False]]

    def test_a_frame_without_a_window_holds_every_point(self):
        xy = torch.tensor([[_xy(2.0, 2.0), _xy(2.0, -3.0)], [_xy(2.0, 2.0), _xy(2.0, -3.0)]])
        assert in_window(xy, torch.tensor([float("nan"), 2.0])).tolist() == [[True, True], [True, False]]


class TestTheFrameCarriesItsWindow:
    def test_a_recording_built_without_one_has_none(self):
        seq = recording(3, [_xy(2.0, 0.0)])
        assert seq.window.shape == (3,) and np.isnan(seq.window).all()

    def test_a_cache_written_before_it_reads_as_none(self, tmp_path):
        import pickle
        payload = train_takheliped.candidate_cache_payload([recording(2, [_xy(2.0, 0.0)])])
        del payload[0]["window"]
        path = tmp_path / "old.pkl"
        path.write_bytes(pickle.dumps(payload))
        assert np.isnan(read_candidate_cache(path)[0].window).all()

    @staticmethod
    def dataset(windows):
        odoms = np.zeros(2, dtype=[("eq", np.uint32), ("t", np.float64), ("xya", np.float32, 3)])
        return SimpleNamespace(scans=[np.full((2, 360), 4.0, np.float32)], odoms=[odoms], scan_time=[np.array([0.0, 0.1])],
                               det_id=[np.array([0, 1])], idet2iscan=[{0: 0, 1: 1}], det_wp=[[np.zeros((0, 2))] * 2],
                               windows=windows)

    @staticmethod
    def candidates_of(s):
        return [(np.array([[0.9, *_xy(2.0, 0.1)]]), np.zeros((1, 0)))] * 2

    def test_build_candidates_copies_the_dataset_s_windows(self):
        seq = build_candidates(self.dataset([np.array([0.1, -0.2])]), self.candidates_of, top_p=2, radius=0.5, spec=WINDOW)[0]
        np.testing.assert_allclose(seq.window, [0.1, -0.2], atol=1e-6)

    def test_a_dataset_without_windows_builds_none(self):
        seq = build_candidates(self.dataset(None), self.candidates_of, top_p=2, radius=0.5, spec=WINDOW)[0]
        assert np.isnan(seq.window).all()

    def test_pack_and_gather_carry_it(self):
        split = pack([recording(2, [_xy(2.0, 0.0)], window=[0.5, 0.6]), recording(3, [_xy(2.0, 0.0)])], WINDOW)
        batch = gather(split, np.array([[0, 0], [1, 1]]), np.array([[0, 1], [1, 2]]), torch.device("cpu"))
        np.testing.assert_allclose(batch["window"][0].numpy(), [0.5, 0.6], atol=1e-6)
        assert torch.isnan(batch["window"][1]).all()


class TestScoredInsideTheWindowAlone:
    INSIDE = [_xy(2.0, 0.1), _xy(3.0, -0.2)]
    # Just past the window's edge, about a metre from the two inside: the memory's slot exchange weighs neighbours by
    # distance, so it is near ones it must still read.
    OUTSIDE = [_xy(2.0, 0.62), _xy(3.0, -0.6)]

    @staticmethod
    def model():
        """A memory whose weights are all drawn at random: a fresh one's rescoring head starts at zero, so its scores
        would be stage 2's whatever it read."""
        torch.manual_seed(0)
        model = ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, feature_dim=0).eval()
        with torch.no_grad():
            for weight in model.parameters():
                weight.normal_(0.0, 0.5)
        return model

    def run(self, window, outside_valid=True):
        split = pack([recording(5, self.INSIDE + self.OUTSIDE, window=window, gt=[_xy(2.0, 0.1)])], WINDOW)
        split.data.valid[:, 2:] = outside_valid
        frames = {}
        evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=frames,
                 compute_metrics=False, spec=WINDOW)
        return frames

    def test_stage_2_and_the_memory_are_scored_on_the_candidates_inside(self):
        frames = self.run(np.zeros(5))
        for name in ("candidates", "memory"):
            for _, xy, _ in frames[name]:
                assert len(xy) and all(abs(math.atan2(-x, y)) <= WINDOW_HALF_RAD for x, y in xy)
        assert all(len(scores) == 2 for scores, _, _ in frames["candidates"])

    def test_without_a_window_every_candidate_is_scored(self):
        assert all(len(scores) == 4 for scores, _, _ in self.run(None)["candidates"])

    def test_the_memory_still_reads_the_candidates_outside(self):
        """Its rescoring of the ones inside depends on all four; switching the outside two off changes it."""
        fed, starved = self.run(np.zeros(5))["memory"], self.run(np.zeros(5), outside_valid=False)["memory"]
        assert any(not np.allclose(a[0], b[0]) for a, b in zip(fed, starved))


class TestStageTwoAloneIsScoredInsideTheWindowToo:
    """`score` without a memory reads stage 2 through `calibration_frames`, not `evaluate`; on the window view the labels
    exist inside the window alone, so a detection outside it is charged as a false positive it cannot be. Found by
    the first window screen: stage 2 alone read 6.43% inside the window, 15.5 false positives a frame, where the
    memory's scorer gave the same network 45.37%."""

    dataset = staticmethod(TestTheFrameCarriesItsWindow.dataset)

    @staticmethod
    def split():
        """Two recordings of two annotated frames each, on a 48-beam scan."""
        n = 4
        return FrameSplit(np.full((n, 48), 3.0, np.float32), np.zeros((n, 3), np.float32), np.array([0, 0, 2, 2]), np.arange(n),
                          [np.zeros((0, 2))] * n, [np.zeros((0, 2))] * n, [()] * n, np.arange(n) * 0.1)

    def test_frames_from_dataset_carries_each_annotated_frame_s_window(self):
        split = frames_from_dataset(self.dataset([np.array([0.1, -0.2])]), WINDOW)
        np.testing.assert_allclose(split.window, [0.1, -0.2], atol=1e-6)

    def test_a_dataset_without_windows_has_none(self):
        assert frames_from_dataset(self.dataset(None), WINDOW).window is None

    def test_every_subset_keeps_it_with_its_frames(self):
        split = self.split()
        split.window = split.time[split.annotated].astype(np.float32)     # each frame's window is its own time
        subsets = [first_recordings(split, 1), drow_annotation_pattern(split), fold_recordings(split, 0, 2), fold_recordings(split, 1, 2)]
        for sub in subsets:
            np.testing.assert_allclose(sub.window, sub.time[sub.annotated], atol=1e-6)
        assert len(first_recordings(split, 1).window) == 2
        assert all(sub.window is None for sub in (first_recordings(self.split(), 1), fold_recordings(self.split(), 0, 2)))

    def test_calibration_frames_keeps_the_detections_inside(self, monkeypatch):
        inside, outside = _xy(2.0, 0.1), _xy(2.0, 1.0)
        monkeypatch.setattr(train_takheliped, "person_detections", lambda *a, **k: np.array([[0.9, *inside], [0.8, *outside]]))
        angles = np.linspace(-np.pi / 2, np.pi / 2, 48, endpoint=False).astype(np.float32)
        net = CalibrationNetwork(torch.from_numpy(angles), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1)
        split = self.split()
        assert [len(s) for s, _, _ in calibration_frames(net, split, np.arange(4), "cpu", 4)] == [2, 2, 2, 2]
        split.window = np.array([0.0, np.nan, 0.0, 1.0], np.float32)
        frames = calibration_frames(net, split, np.arange(4), "cpu", 4)
        assert [len(s) for s, _, _ in frames] == [1, 2, 1, 1]
        np.testing.assert_allclose(frames[0][1], [inside], atol=1e-6)
        np.testing.assert_allclose(frames[3][1], [outside], atol=1e-6)


def _focal_masks(fn):
    """Each `focal_loss` mask in `fn`'s source, with every name assigned there written out as what it was assigned."""
    tree = ast.parse(inspect.getsource(fn))
    assigned = {t.id: ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    masks = [n.args[2] for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "focal_loss"]
    return [" ".join([ast.unparse(m), *(assigned.get(x.id, "") for x in ast.walk(m) if isinstance(x, ast.Name))]) for m in masks]


class TestTheLossReadsTheWindowAlone:
    def test_every_loss_term_of_stage_3_s_training_is_masked_to_the_window(self):
        masks = _focal_masks(train_takheliped.train_memory)
        assert masks and all("in_window" in m for m in masks)

    def test_the_memory_is_fed_every_valid_candidate(self):
        tree = ast.parse(inspect.getsource(train_takheliped.train_memory))
        steps = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "step"]
        assert steps and all("in_window" not in ast.unparse(n) for n in steps)


class TestTheDataset:
    def test_it_is_the_full_circle_on_sixth_sense_s_partitions(self):
        assert (WINDOW.beams, WINDOW.fov_deg, WINDOW.rate_hz, WINDOW.max_range_m) == (360, 360.0, 10.0, 10.0)
        np.testing.assert_array_equal(WINDOW.angles(), circle_angles())
        assert WINDOW.partitions == DATASETS["sixth-sense"].partitions

    @pytest.mark.parametrize("name, labels", [("sixth-sense-window", None), ("sixth-sense-window-tracker", "sensor")])
    def test_its_loader_reads_the_window_view(self, monkeypatch, name, labels):
        seen = {}
        monkeypatch.setattr(train_takheliped, "SixthSense_Dataset", lambda **kw: seen.update(kw) or "ds")
        assert DATASETS[name].load("train", None, "official") == "ds"
        assert seen["view"] == "window" and seen.get("labels") == labels and seen["split"] == "train"
