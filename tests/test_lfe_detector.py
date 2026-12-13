"""LFE's wrappers beyond FROG's released graphs: their DROW-trained graphs on their own grid, and any onnxruntime provider.

LFE was trained on DROW here by its authors' own code (450 beams over 225 deg, ranges to 15 m), and its speed on DROW is the
cost of that model, so the wrappers take the grid and the range limit a graph was trained on rather than assuming FROG's.
Its GPU speed comes from onnxruntime's DirectML provider in a venv of its own, so the provider is a parameter too. The
defaults stay FROG's released graphs on the CPU, which every published number here was measured with.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from takheliped.detectors import lfe_detector  # noqa: E402
from takheliped.detectors.lfe_detector import LFEPeaksDetector, LFEPPNDetector, _normalize_scan  # noqa: E402

DROW_GRID = np.linspace(-np.radians(225) / 2, np.radians(225) / 2, 450, endpoint=False)


def _identity_graph(path: Path) -> Path:
    """A graph that hands its input back: the per-beam 'probability' is the normalised scan itself."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None, 1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "identity", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))
    return path


def _ppn_graph(path: Path, sectors: int, anchors: int) -> Path:
    """A PPN-shaped graph: a constant output of `sectors` x `anchors` proposals, one of them confident."""
    out = np.zeros((1, sectors, anchors, 3), np.float32)
    out[0, 1, 2, 0] = 0.9
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, sectors, anchors, 3])
    const = helper.make_node("Constant", [], ["y"], value=helper.make_tensor("v", TensorProto.FLOAT, out.shape, out.ravel()))
    graph = helper.make_graph([const], "ppn", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))
    return path


class TestTheProvider:
    def test_the_default_is_the_cpu_every_published_number_used(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr("onnxruntime.InferenceSession", lambda path, providers: seen.update(p=providers) or object())

        lfe_detector._load_onnx(_identity_graph(tmp_path / "g.onnx"))

        assert seen["p"] == ["CPUExecutionProvider"]

    def test_a_named_provider_reaches_the_session(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr("onnxruntime.InferenceSession", lambda path, providers: seen.update(p=providers) or object())

        lfe_detector._load_onnx(_identity_graph(tmp_path / "g.onnx"), providers=["DmlExecutionProvider"])

        assert seen["p"] == ["DmlExecutionProvider"]

    def test_a_thread_count_reaches_the_session(self, tmp_path):
        """The CPU protocol is four threads; onnxruntime otherwise takes every core, as the FROG rows of 2026-10-11 did."""
        session = lfe_detector._load_onnx(_identity_graph(tmp_path / "g.onnx"), threads=4)

        assert session.get_session_options().intra_op_num_threads == 4


class TestTheirDrowGrid:
    def test_a_peak_lands_at_its_beam_on_the_trained_grid(self, tmp_path):
        scan = np.full(450, 14.0, np.float32)
        scan[299:302] = 2.0                                    # one near object, three beams wide: a peak at beam 300
        detector = LFEPeaksDetector(onnx_path=_identity_graph(tmp_path / "g.onnx"), trained_angles=DROW_GRID, scan_far=15.0)

        (score, x, y), = detector.detect(scan, DROW_GRID)

        phi = DROW_GRID[300]
        assert (x, y) == pytest.approx((2.0 * -np.sin(phi), 2.0 * np.cos(phi)))
        assert score == pytest.approx(1.0 - 2.0 / 15.0)

    def test_the_range_limit_is_the_trained_one(self):
        assert _normalize_scan(np.array([10.0], np.float32), far=15.0)[0] == pytest.approx(1.0 - 10.0 / 15.0)

    def test_frogs_limit_is_still_the_default(self):
        assert _normalize_scan(np.array([5.0], np.float32))[0] == pytest.approx(0.5)

    def test_the_proposal_network_reads_its_sectors_off_the_trained_grid(self, tmp_path):
        detector = LFEPPNDetector(onnx_path=_ppn_graph(tmp_path / "p.onnx", sectors=75, anchors=52),
                                  trained_angles=DROW_GRID, scan_far=15.0)

        (score, x, y), = detector.detect(np.full(450, 14.0, np.float32), DROW_GRID)

        depth = np.linspace(0.2, 15.0, 52)[2]
        phi = DROW_GRID[1 * 6 + 3]
        assert score == pytest.approx(0.9)
        assert (x, y) == pytest.approx((depth * -np.sin(phi), depth * np.cos(phi)), abs=1e-5)
