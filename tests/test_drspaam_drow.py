"""DR-SPAAM retrained on DROW on its released recipe (`base_dr_spaam_drow_cfg.yaml`), one seed.

What must hold: `--person-only` builds DR-SPAAM's one-logit head, as their config trains it, and the checkpoint says so,
so `evaluate.py` rebuilds the same network; a run over its time budget stops after the epoch that shows it, keeps its
state so the same command continues it, and stops the queue instead of being retried; and `evaluate.py` can score the
trained weights streaming, the published algorithm, as well as windowed.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import evaluate as ev  # noqa: E402
import run_queue  # noqa: E402
import train as train_mod  # noqa: E402
from takheliped.detectors import DrSpaamDetector  # noqa: E402
from test_drow_training import _cfg, _published_recipe, _TinyDrow  # noqa: E402
from train import _arch_metadata, _build_model, _default_args, train_model  # noqa: E402


def test_person_only_builds_dr_spaams_one_logit_head_and_the_checkpoint_says_so():
    net = _build_model(_default_args(detector="drspaam", dataset="drow", person_only=True, time_frame=10))
    assert net.pedestrian_only and net.num_scans == 10 and net.conv_cls.out_channels == 1
    assert _arch_metadata(net)["person_only"] is True and _arch_metadata(net)["num_scans"] == 10
    assert _build_model(_default_args(detector="drspaam", dataset="drow")).conv_cls.out_channels == 4


def _budgeted(monkeypatch, tmp_path, **kw):
    monkeypatch.setattr(train_mod, "_setup_datasets", lambda a: (_TinyDrow(), _TinyDrow(), _cfg()))
    return _published_recipe(tmp_path, **{"epochs": 4, "resumable": True, **kw})


def test_a_run_over_its_time_budget_stops_after_the_epoch_and_keeps_its_state(monkeypatch, tmp_path, capsys):
    args = _budgeted(monkeypatch, tmp_path, time_budget_h=1e-9)
    with pytest.raises(SystemExit) as stopped:
        train_model(args)
    assert stopped.value.code != 0
    out = capsys.readouterr().out
    assert run_queue.guard_fired(out) is not None
    state = train_mod.torch.load(args.out.with_suffix(".resume.pth"), map_location="cpu", weights_only=False)
    assert state["epoch"] == 1 and not state["stopped"]


def test_a_run_inside_its_budget_finishes(monkeypatch, tmp_path):
    args = _budgeted(monkeypatch, tmp_path, epochs=2, time_budget_h=1e6)
    train_model(args)
    assert args.out.exists()


def test_a_budget_needs_a_run_that_can_be_continued(monkeypatch, tmp_path):
    monkeypatch.setattr(train_mod, "_setup_datasets", lambda a: (_TinyDrow(), _TinyDrow(), _cfg()))
    with pytest.raises(ValueError):
        train_model(_published_recipe(tmp_path, epochs=2, time_budget_h=1.0))


def test_evaluate_rebuilds_the_dr_spaam_train_py_saved(monkeypatch, tmp_path):
    """The queue's scoring reads `train.py`'s checkpoint, not the published one: the same network, ten scans, one logit."""
    monkeypatch.setattr(train_mod, "_setup_datasets", lambda a: (_TinyDrow(), _TinyDrow(), _cfg()))
    args = _published_recipe(tmp_path, detector="drspaam", time_frame=10, cutout_name="drow", epochs=1)
    train_model(args)
    seen = {}

    def fake_evaluate_auc(net, dataset, cfg, **kw):
        seen["net"] = net
        return dict(agnostic=0.5, wc=0.0, wa=0.0, wp=0.5)
    monkeypatch.setattr(ev, "evaluate_auc", fake_evaluate_auc)
    ev.eval_nn_model("drspaam", args.out, None, _cfg(), stream=True)
    net, saved = seen["net"], train_mod.torch.load(args.out, map_location="cpu", weights_only=False)["model"]
    assert isinstance(net, DrSpaamDetector) and net.pedestrian_only and net.num_scans == 10
    assert all(train_mod.torch.equal(value, saved[key]) for key, value in net.state_dict().items())


def test_evaluate_scores_a_dr_spaam_streaming_when_asked(monkeypatch):
    seen = {}

    def fake_evaluate_auc(net, dataset, cfg, **kw):
        seen.update(kw)
        return dict(agnostic=0.5, wc=0.0, wa=0.0, wp=0.5)
    monkeypatch.setattr(ev, "evaluate_auc", fake_evaluate_auc)
    monkeypatch.setattr(DrSpaamDetector, "load_published", classmethod(lambda cls: DrSpaamDetector(pedestrian_only=True)))
    ev.eval_nn_model("drspaam", DrSpaamDetector.DEFAULT_WEIGHTS, None, _cfg(), stream=True)
    assert seen["stream"] is True
    ev.eval_nn_model("drspaam", DrSpaamDetector.DEFAULT_WEIGHTS, None, _cfg())
    assert seen["stream"] is False
