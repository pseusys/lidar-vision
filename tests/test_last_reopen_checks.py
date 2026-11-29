"""The last three reopen checks (owner, 2026-11-29: "172-174 only"), each a measurement with no training.

- **Sixth-Sense's scan, one-sided** (the fine temporal convolution's and the median denoiser's reopen condition): its
  fused scan flickers frame to frame, 3-4 times FROG's and JRDB's. The file stores each row's newest scans already moved
  into the current pose (`scan_virtual_history`), so the rule the median denoiser's entry left untested needs no
  re-projection: a reading becomes the median of the newest three only where it is farther than that median, so a near
  return -- a leg -- is never erased, while a far spike or dropout is repaired.
- **Both decoders' floor coverage on Sixth-Sense** (the parallel decoders' condition): `stage2_probe.py` read FROG alone.
- **World-location persistence on JRDB** (the false-positive filter's condition): JRDB's robot stands still 56.5% of the
  test; the location-keyed filters are read on the whole detector's output, stationary and moving frames apart.
"""
import ast
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets.sixth_sense_dataset import SixthSense_Dataset, one_sided  # noqa: E402
from test_sixth_sense_dataset import recordings  # noqa: E402,F401


class TestOneSided:
    def test_a_far_spike_or_a_dropout_becomes_the_median(self):
        history = np.array([[[10.0, 9.0], [3.0, 4.0], [3.1, 4.2]]])        # [rows 1, newest 3 scans, rays 2]
        out = one_sided(history)
        assert out.shape == (1, 2) and out[0, 0] == pytest.approx(3.1) and out[0, 1] == pytest.approx(4.2)

    def test_a_near_return_is_never_erased(self):
        history = np.array([[[2.0, 5.0], [5.0, 5.0], [5.0, 5.1]]])           # a leg at 2 m appears on ray 0 this frame
        out = one_sided(history)
        assert out[0, 0] == 2.0 and out[0, 1] == 5.0

    def test_the_loader_applies_it_only_when_asked(self, recordings):  # noqa: F811
        raw = SixthSense_Dataset(recordings, split="test", view="circle", verbose=False)
        fixed = SixthSense_Dataset(recordings, split="test", view="circle", verbose=False, denoise="one-sided")
        assert np.all(fixed.scans[0] <= raw.scans[0])
        with pytest.raises(ValueError, match="denoise"):
            SixthSense_Dataset(recordings, split="test", view="circle", verbose=False, denoise="median")

    def test_the_denoised_circle_is_its_own_dataset_so_its_candidates_are_cached_apart(self):
        from train_takheliped import DATASETS
        spec = DATASETS["sixth-sense-circle-one-sided"]
        assert spec.source_beams == 360 and spec.name != DATASETS["sixth-sense-circle"].name


class TestTheProbeReadsAnyDataset:
    def test_the_dataset_is_a_flag_and_its_own_grid_and_frames_are_read(self):
        import stage2_probe
        source = inspect.getsource(stage2_probe.main)
        assert '"--dataset"' in source and "dataset_spec(args)" in source and "spec.angles()" in source
        loads = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "load_frames"]
        assert loads and all(len(n.args) == 3 for n in loads)

    def test_the_lfe_references_are_frog_s_alone(self):
        import stage2_probe
        assert 'spec.name != "frog"' in inspect.getsource(stage2_probe.main)


class TestPersistenceOnJrdb:
    def test_a_detection_is_judged_on_what_stood_there_before_it(self):
        from persistence_jrdb import frequency_pass
        # one world cell visited every frame by a phantom; a person passes once
        frames = [np.array([[0.0, 3.0], [float(f), 6.0]]) for f in range(6)]      # world xy per frame, in time order
        kept = frequency_pass(frames, cell=0.5, decay=1.0, tau=2.0)
        assert [k[0] for k in kept] == [True, True, True, False, False, False]          # the phantom, after 3 sightings
        assert all(k[1] for k in kept)                                                   # each passer-by once

    def test_the_exchange_rate_is_false_positives_removed_per_person_lost(self):
        from persistence_jrdb import exchange
        assert exchange(dict(tp=10, fp=10), dict(tp=9, fp=4)) == pytest.approx(6.0)
        assert math.isinf(exchange(dict(tp=10, fp=10), dict(tp=10, fp=4)))

    def test_stationary_and_moving_frames_are_read_apart(self):
        from persistence_jrdb import still_frames
        t = np.arange(40) * 0.1
        pose = np.stack([np.where(t < 2.0, 0.0, t - 2.0), np.zeros_like(t), np.zeros_like(t)], 1)
        still = still_frames(t, pose)
        assert still[5:19].all() and not still[30:].any()
