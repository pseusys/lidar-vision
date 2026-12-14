"""FROG's loader hands back raw readings; the baselines rewrite missing returns themselves (owner's call, 2026-12-14).

The three-horizon detector reads raw scans and sanitises them itself (`sanitize_ranges`). The baselines keep the rewrite every
one of their numbers was measured with -- each non-finite reading read as 10 m -- applied where their harness loads FROG
(`drow_utils.legacy_missing_returns`) instead of inside the loader, and before the training labels, which read the same
scans. LFE also fills its own non-finite readings, at the range limit its graph was trained with. FROG's train/val file
writes no return as a finite 61.0 m, which the rewrite never touched and still does not (`memory/noise-structure.md`).
"""
import ast
import inspect
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "library"))

from takheliped.datasets.frog_dataset import FROG_Dataset  # noqa: E402
from takheliped.utils.drow_utils import LEGACY_MISSING_RETURN_M, legacy_missing_returns  # noqa: E402
from test_frog_splits import frog_dir  # noqa: E402,F401  (the fixture, every published file written small)

RAW = np.array([np.inf, np.nan, -np.inf, 61.0, 3.0], dtype=np.float32)


def _dataset(*sequences: np.ndarray) -> SimpleNamespace:
    """A loaded dataset's shape: `scans` an object array of per-sequence `(frames, beams)` arrays."""
    scans = np.empty(len(sequences), dtype=object)
    for i, s in enumerate(sequences):
        scans[i] = s.copy()
    return SimpleNamespace(scans=scans)


class TestTheLoaderIsRaw:

    def test_the_loader_takes_no_missing_return_setting(self):
        assert "missing_return_m" not in inspect.signature(FROG_Dataset.__init__).parameters
        assert "missing_return_m" not in inspect.signature(FROG_Dataset._load_h5).parameters

    def test_a_loaded_scan_keeps_its_non_finite_and_61_metre_readings(self, frog_dir):  # noqa: F811
        with h5py.File(frog_dir / "frog_16-41_test.h5", "r+") as h5:
            h5["scans"][0, :5] = RAW

        ds = FROG_Dataset(datapath=frog_dir, split="test", auto_download=False, verbose=False)

        first = ds.scans[0][0, :5]
        assert np.isposinf(first[0]) and np.isnan(first[1]) and np.isneginf(first[2])
        assert first[3:].tolist() == [61.0, 3.0]


class TestTheBaselinesRewrite:

    def test_every_non_finite_reading_reads_the_legacy_ten_metres_and_61_m_stays(self):
        ds = _dataset(RAW[None], np.stack([RAW, RAW[::-1]]))

        out = legacy_missing_returns(ds)

        assert out is ds
        assert LEGACY_MISSING_RETURN_M == 10.0
        assert ds.scans[0].tolist() == [[10.0, 10.0, 10.0, 61.0, 3.0]]
        assert ds.scans[1].tolist() == [[10.0, 10.0, 10.0, 61.0, 3.0], [3.0, 61.0, 10.0, 10.0, 10.0]]
        assert all(s.dtype == np.float32 for s in ds.scans)

    def test_another_limit_can_be_asked_for(self):
        ds = legacy_missing_returns(_dataset(RAW[None]), 7.5)
        assert ds.scans[0].tolist() == [[7.5, 7.5, 7.5, 61.0, 3.0]]


onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

from takheliped.detectors import lfe_detector  # noqa: E402
from takheliped.detectors.lfe_detector import LFEPeaksDetector, LFEPPNDetector  # noqa: E402


def _identity_graph(path: Path) -> Path:
    """A graph that hands its input back: the per-beam 'probability' is the normalised scan itself."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None, 1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "identity", [x], [y])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))
    return path


def _frog_scan_with_missing_returns() -> np.ndarray:
    """FROG's 720 beams: two near objects, and no return written each of the three non-finite ways beside them."""
    scan = np.full(720, 8.0, np.float32)
    scan[100:103] = 2.0
    scan[400:403] = 3.0
    scan[[98, 250, 405]] = np.inf
    scan[[99, 260, 406]] = np.nan
    scan[[104, 270, 500]] = -np.inf
    return scan


class TestLFEFillsItsOwnMissingReturns:

    def test_a_raw_scan_detects_as_the_rewritten_one_does(self, tmp_path):
        detector = LFEPeaksDetector(onnx_path=_identity_graph(tmp_path / "g.onnx"))
        angles = lfe_detector._TRAINED_ANGLES
        raw = _frog_scan_with_missing_returns()
        rewritten = np.where(np.isfinite(raw), raw, 10.0).astype(np.float32)

        assert detector.detect(raw, angles) == detector.detect(rewritten, angles)
        assert all(np.isfinite(v) for d in detector.detect(raw, angles) for v in d)

    def test_the_proposal_network_is_fed_a_finite_scan(self, tmp_path):
        out = np.zeros((1, 120, 52, 3), np.float32)
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, list(out.shape))
        const = helper.make_node("Constant", [], ["y"], value=helper.make_tensor("v", TensorProto.FLOAT, out.shape, out.ravel()))
        path = tmp_path / "p.onnx"
        onnx.save(helper.make_model(helper.make_graph([const], "ppn", [x], [y]), opset_imports=[helper.make_opsetid("", 13)]),
                  str(path))
        detector = LFEPPNDetector(onnx_path=path)
        fed = []
        detector._session = SimpleNamespace(run=lambda names, feeds: fed.append(next(iter(feeds.values()))) or [out])

        detector.detect(_frog_scan_with_missing_returns(), lfe_detector._TRAINED_ANGLES)

        assert np.isfinite(fed[0]).all()
        assert fed[0][0, 104, 0] == pytest.approx(0.0)                # -inf read as the 10 m limit, not as 0.2 m


# Every place that loads FROG for a baseline rewrites what it loads; these read raw scans on purpose, keyed by
# (script, function) with how many loads each makes. Times, labels and lengths only: check_balanced_partition, heading_ab,
# horizon_sweep's rate, persistence_map's rate, slot_budget's lengths. The three-horizon detector, which sanitises its
# own: empty_scene, tracking_baselines' report, and train_takheliped's loader, which rewrites only when asked to, for
# LFE-Peaks' candidates.
RAW_ON_PURPOSE = Counter({
    ("check_balanced_partition.py", "main"): 3,
    ("heading_ab.py", "main"): 1,
    ("horizon_sweep.py", "dataset_rate"): 1,
    ("persistence_map.py", "main"): 1,
    ("slot_budget.py", "frog_sequences"): 1,
    ("empty_scene.py", "populated_frames"): 1,
    ("tracking_baselines.py", "run_report"): 1,
    ("train_takheliped.py", "_frog_loader"): 1,
})


def _name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _frog_loads():
    """Every `FROG_Dataset(...)` call in utils/: its script, enclosing function, keywords, and whether it is rewritten."""
    for path in sorted((REPO / "utils").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _name(node.func) == "FROG_Dataset":
                scope = node
                while scope in parents and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scope = parents[scope]
                wrapper = parents.get(node)
                rewritten = isinstance(wrapper, ast.Call) and _name(wrapper.func) == "legacy_missing_returns"
                yield path.name, getattr(scope, "name", "<module>"), [k.arg for k in node.keywords], rewritten


class TestEveryHarnessLoadSaysWhichScansItReads:

    def test_no_load_asks_the_loader_to_rewrite(self):
        assert [(s, f) for s, f, keywords, _ in _frog_loads() if "missing_return_m" in keywords] == []

    def test_every_load_is_rewritten_but_those_that_read_raw_scans_on_purpose(self):
        raw = Counter((s, f) for s, f, _, rewritten in _frog_loads() if not rewritten)
        assert raw == RAW_ON_PURPOSE

    def test_the_baselines_harness_is_among_the_rewritten(self):
        rewritten = {s for s, _, _, r in _frog_loads() if r}
        assert {"train.py", "evaluate.py", "render_video.py", "tracking_baselines.py"} <= rewritten
        assert sum(r for *_, r in _frog_loads()) >= 20


class TestTakhelipedRewritesOnlyForLFECandidates:

    def test_its_loader_rewrites_when_given_a_limit_and_reads_raw_otherwise(self, monkeypatch):
        sys.path.insert(0, str(REPO / "utils"))
        import train_takheliped

        monkeypatch.setattr(train_takheliped, "FROG_Dataset", lambda **kwargs: _dataset(RAW[None]))

        assert train_takheliped._frog_loader("test", 10.0, "official").scans[0].tolist() == [[10.0, 10.0, 10.0, 61.0, 3.0]]
        raw = train_takheliped._frog_loader("test", None, "official").scans[0][0]
        assert np.isposinf(raw[0]) and np.isnan(raw[1]) and np.isneginf(raw[2])
