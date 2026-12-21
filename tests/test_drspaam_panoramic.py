"""DR-SPAAM on a full circle as its own JRDB configuration trains it (`base_dr_spaam_jrdb_cfg.yaml` in DR-SPAAM's
repository: `window_size: 17`, `panoramic_scan: True`): each beam's attention reaches round the scan's seam instead of
stopping at its ends, as their `_generate_neighbor_mask` takes the neighbours modulo the beam count; and the window and
the wrap are kept with the weights, so `evaluate.py` rebuilds the network `train.py` trained."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import evaluate as ev  # noqa: E402
import train as train_mod  # noqa: E402
from takheliped.detectors import DrSpaamDetector  # noqa: E402
from test_drow_training import _cfg, _published_recipe, _TinyDrow  # noqa: E402
from train import _arch_metadata, _build_model, _default_args, build_parser, train_model  # noqa: E402


def _neighbours(net: DrSpaamDetector, beams: int, beam: int) -> set:
    mask = net.gate._make_mask(beams, torch.device("cpu"))
    return set(torch.nonzero(mask[beam]).flatten().tolist())


def test_a_panoramic_window_wraps_round_the_scans_seam():
    net = DrSpaamDetector(window_size=17, panoramic=True)
    assert _neighbours(net, 100, 0) == {*range(0, 9), *range(92, 100)}
    assert _neighbours(net, 100, 99) == {*range(91, 100), *range(0, 8)}
    assert all(len(_neighbours(net, 100, beam)) == 17 for beam in (0, 50, 99))


def test_by_default_the_window_stops_at_the_scans_ends_as_on_drow():
    net = DrSpaamDetector()
    assert _neighbours(net, 100, 0) == set(range(0, 6))
    assert _neighbours(net, 100, 99) == set(range(94, 100))


def test_train_builds_the_window_and_the_wrap_it_is_given_and_the_checkpoint_says_so():
    net = _build_model(_default_args(detector="drspaam", dataset="jrdb", time_frame=10, drspaam_window=17, panoramic=True))
    assert net.gate._window_size == 17 and net.gate._panoramic
    assert _arch_metadata(net)["drspaam_window"] == 17 and _arch_metadata(net)["panoramic"] is True
    published = _build_model(_default_args(detector="drspaam", dataset="drow"))
    assert published.gate._window_size == 11 and not published.gate._panoramic


@pytest.mark.parametrize("flag", [dict(panoramic=True), dict(drspaam_window=17)])
def test_another_detector_refuses_dr_spaams_window_or_wrap(flag):
    with pytest.raises(ValueError):
        _build_model(_default_args(detector="drow", dataset="jrdb", **flag))


def test_the_command_line_takes_the_window_and_the_wrap():
    args = build_parser().parse_args(["--detector", "drspaam", "--drspaam-window", "17", "--panoramic"])
    assert args.drspaam_window == 17 and args.panoramic is True
    args = build_parser().parse_args(["--detector", "drspaam"])
    assert args.drspaam_window == 11 and args.panoramic is False


def test_save_weights_and_load_keep_the_window_and_the_wrap(tmp_path):
    DrSpaamDetector(window_size=17, panoramic=True).save_weights(tmp_path / "net.pth")
    net = DrSpaamDetector.load(tmp_path / "net.pth")
    assert net.gate._window_size == 17 and net.gate._panoramic


def test_evaluate_rebuilds_the_window_and_the_wrap_train_py_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(train_mod, "_setup_datasets", lambda a: (_TinyDrow(), _TinyDrow(), _cfg()))
    args = _published_recipe(tmp_path, detector="drspaam", time_frame=10, cutout_name="drow", epochs=1,
                             drspaam_window=17, panoramic=True)
    train_model(args)
    net, _ = ev.load_network("drspaam", args.out, "drow")
    assert net.gate._window_size == 17 and net.gate._panoramic
    saved = train_mod.torch.load(args.out, map_location="cpu", weights_only=False)["model"]
    assert all(torch.equal(value, saved[key]) for key, value in net.state_dict().items())
