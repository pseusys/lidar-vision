"""LFE's masked forms for Sixth-Sense's window, under TensorFlow and their code: the segmentation loss with every ray
kept is theirs, and it does not see outside the window; PPN's is their own `loc_model_loss_with_mask`; the generators
mark the window's rays and its whole sectors. Run by hand under `.venv-lfe`, where TensorFlow and their repository are
(`python -m pytest tests/test_lfe_window_tf.py`); skipped in the suite, which has neither. Only `lfe_upstream` is imported
from this project, since `.venv-lfe` has no torch.
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_upstream  # noqa: E402

WINDOW = (144, 66)


class TestTheMaskedForms:
    """Run under `.venv-lfe`, where TensorFlow and their code are; skipped elsewhere."""

    @pytest.fixture
    def window(self, monkeypatch):
        pytest.importorskip("tensorflow")
        if not (lfe_upstream.UPSTREAM / "utils" / "models.py").exists():
            pytest.skip("their repository is not cloned")
        lfe_upstream.install_window_module()
        monkeypatch.syspath_prepend(str(lfe_upstream.UPSTREAM))
        for name in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
            monkeypatch.delitem(sys.modules, name)
        return importlib.import_module("utils.lfe_window"), importlib.import_module("utils.models")

    def test_with_every_ray_kept_the_segmentation_loss_is_theirs(self, window):
        import tensorflow as tf
        lfe_window, models = window
        rng = np.random.default_rng(0)
        seg = (rng.random((4, 360, 1)) > 0.9).astype(np.float32)
        pred = rng.normal(size=(4, 360, 1)).astype(np.float32)
        _, _, masked, _, _ = lfe_window.windowed(0, 360)
        ours = masked(tf.constant(np.concatenate([seg, np.ones_like(seg)], -1)), tf.constant(pred))
        theirs = tf.reduce_mean(models.mixed_loss(tf.constant(seg), tf.constant(pred)))
        assert float(ours) == pytest.approx(float(theirs), rel=1e-5)

    def test_the_segmentation_loss_does_not_see_outside_the_window(self, window):
        import tensorflow as tf
        lfe_window, _ = window
        rng = np.random.default_rng(1)
        seg = (rng.random((2, 360, 1)) > 0.9).astype(np.float32)
        mask = np.zeros_like(seg)
        mask[:, 144:210] = 1.0
        pred = rng.normal(size=(2, 360, 1)).astype(np.float32)
        changed = pred.copy()
        changed[:, :144] += 5.0
        _, _, masked, _, _ = lfe_window.windowed(*WINDOW)
        y = tf.constant(np.concatenate([seg, mask], -1))
        assert float(masked(y, tf.constant(pred))) == pytest.approx(float(masked(y, tf.constant(changed))), rel=1e-6)

    def test_ppns_loss_is_their_masked_one(self, window):
        lfe_window, models = window
        assert lfe_window.windowed(*WINDOW)[3] is models.loc_model_loss_with_mask

    def test_the_generators_mark_the_window_and_its_sectors(self, window):
        lfe_window, _ = window
        loader = SimpleNamespace(SCAN_WIDTH=360, NUM_SECTORS=60, NUM_ANCHORS_PER_SECTOR=24)
        rays = lfe_window.ray_mask(loader, *WINDOW)
        anchors = lfe_window.anchor_mask(loader, *WINDOW)
        assert rays.shape == (360,) and np.flatnonzero(rays).tolist() == list(range(144, 210))
        assert anchors.shape == (60, 24) and np.flatnonzero(anchors[:, 0]).tolist() == list(range(24, 35))
        assert (anchors == anchors[:, :1]).all()

    def test_a_window_off_the_sector_grid_is_refused(self, window):
        lfe_window, _ = window
        with pytest.raises(ValueError):
            lfe_window.anchor_mask(SimpleNamespace(SCAN_WIDTH=360, NUM_SECTORS=60, NUM_ANCHORS_PER_SECTOR=24), 147, 66)
