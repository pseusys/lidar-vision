"""`utils/released_jrdb_weights.py`: the authors' own JRDB-trained DROW3 and DR-SPAAM -- the "ann" checkpoints of their
`2D_lidar_person_detection` release, trained on JRDB's 3D annotations, the networks behind Jia et al. 2021's Table II
rows -- written as this project's checkpoints, so `evaluate.py` scores them by the very commands the two retrains here
were scored with.

What must hold: DR-SPAAM's tensors keep their names, which are already this project's; DROW3's are renamed one to one
(their `conv_block_<b>.<i>.0` convolution and `.1` batch norm, `conv_cls`, `conv_reg`) and every tensor is kept; each
checkpoint carries the architecture its retrain was trained with, so `evaluate.load_network` builds the same network;
a tensor left over or missing is refused rather than loaded around.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import released_jrdb_weights as rjw  # noqa: E402
from evaluate import load_network  # noqa: E402
from queue_drspaam_jrdb import RECIPE as DRSPAAM_RECIPE  # noqa: E402
from queue_jrdb_cutout import JRDB_RECIPE  # noqa: E402
from train import _build_model, _default_args  # noqa: E402

#: Names read off both checkpoints on 2026-12-23, this project's against theirs, one of every kind of tensor.
PAIRS = [("conv1a.weight", "conv_block_1.0.0.weight"), ("bn1a.running_mean", "conv_block_1.0.1.running_mean"),
         ("conv1c.bias", "conv_block_1.2.0.bias"), ("bn2b.num_batches_tracked", "conv_block_2.1.1.num_batches_tracked"),
         ("conv3c.weight", "conv_block_3.2.0.weight"), ("bn4b.running_var", "conv_block_4.1.1.running_var"),
         ("conv4p.weight", "conv_cls.weight"), ("conv4v.bias", "conv_reg.bias")]


def _value(cli, flag):
    return cli[cli.index(flag) + 1]


def _theirs(ours: str) -> str:
    """Their DROW3's name for one of this project's, as their release lays it out: a block's convolution `.0` and its
    batch norm `.1`, layers a, b, c as 0, 1, 2, and the two heads by name."""
    module, leaf = ours.rsplit(".", 1)
    heads = {"conv4p": "conv_cls", "conv4v": "conv_reg"}
    if module in heads:
        return f"{heads[module]}.{leaf}"
    kind, block, layer = module[:-2], module[-2], module[-1]
    return f"conv_block_{block}.{'abc'.index(layer)}.{0 if kind == 'conv' else 1}.{leaf}"


def _ours(detector: str) -> torch.nn.Module:
    meta = rjw.METADATA[detector]
    overrides = {k: meta[k] for k in ("person_only", "cutout_name", "drspaam_window", "panoramic") if k in meta}
    return _build_model(_default_args(detector=meta["detector"], dataset="jrdb", time_frame=meta["num_scans"], **overrides))


def _distinct(state: dict) -> dict:
    """`state` with every floating tensor given values of its own, so a tensor landing in the wrong place shows."""
    return {k: (torch.full_like(v, float(i)) if v.is_floating_point() else v.clone()) for i, (k, v) in enumerate(state.items())}


@pytest.mark.parametrize("ours, theirs", PAIRS)
def test_drow3s_names_are_theirs_renamed_one_to_one(ours, theirs):
    assert rjw.drow3_name(theirs) == ours


def test_every_drow3_tensor_lands_where_this_projects_network_reads_it(tmp_path):
    ours = _ours("drow3").state_dict()
    theirs = _distinct({_theirs(k): v for k, v in ours.items()})
    checkpoint = rjw.as_checkpoint(theirs, "drow3", epoch=40)
    path = tmp_path / "drow3.pth"
    torch.save(checkpoint, path)
    net, dtime = load_network("drow", path, "jrdb")
    assert dtime == 1 and checkpoint["epoch"] == 40
    for name, tensor in net.state_dict().items():
        assert torch.equal(tensor, theirs[_theirs(name)]), name


def test_dr_spaams_tensors_keep_their_names_and_its_window(tmp_path):
    theirs = _distinct(_ours("dr-spaam").state_dict())
    checkpoint = rjw.as_checkpoint(theirs, "dr-spaam", epoch=20)
    path = tmp_path / "drspaam.pth"
    torch.save(checkpoint, path)
    net, _ = load_network("drspaam", path, "jrdb")
    assert (checkpoint["drspaam_window"], checkpoint["panoramic"], checkpoint["num_scans"]) == (17, True, 10)
    for name, tensor in net.state_dict().items():
        assert torch.equal(tensor, theirs[name]), name


def test_each_checkpoint_carries_the_architecture_its_retrain_was_trained_with():
    drow3, drspaam = rjw.METADATA["drow3"], rjw.METADATA["dr-spaam"]
    assert (drow3["detector"], drow3["num_scans"], drow3["cutout_name"]) == (
        _value(JRDB_RECIPE, "--detector"), int(_value(JRDB_RECIPE, "--time-frame")), _value(JRDB_RECIPE, "--drow-cutout"))
    assert (drspaam["detector"], drspaam["num_scans"], drspaam["drspaam_window"]) == (
        _value(DRSPAAM_RECIPE, "--detector"), int(_value(DRSPAAM_RECIPE, "--time-frame")),
        int(_value(DRSPAAM_RECIPE, "--drspaam-window")))
    assert drspaam["panoramic"] is True and "--panoramic" in DRSPAAM_RECIPE
    assert drow3["person_only"] and drspaam["person_only"]
    assert "--person-only" in JRDB_RECIPE and "--person-only" in DRSPAAM_RECIPE
    assert drow3["dataset"] == drspaam["dataset"] == "jrdb" and drow3["dtime"] == drspaam["dtime"] == 1


def test_a_tensor_left_over_or_missing_is_refused():
    theirs = {_theirs(k): v for k, v in _ours("drow3").state_dict().items()}
    with pytest.raises(ValueError):
        rjw.as_checkpoint({**theirs, "conv_block_5.0.0.weight": torch.zeros(1)}, "drow3", epoch=40)
    missing = dict(theirs)
    missing.pop("conv_cls.bias")
    with pytest.raises(ValueError):
        rjw.as_checkpoint(missing, "drow3", epoch=40)


def test_their_file_is_read_for_its_tensors_and_epoch_alone(tmp_path):
    state = _ours("dr-spaam").state_dict()
    path = tmp_path / "ckpt_jrdb_ann_dr_spaam_e20.pth"
    torch.save({"epoch": 20, "step": 87800, "model_state": state, "optimizer_state": {}}, path)
    read, epoch = rjw.read_released(path)
    assert epoch == 20 and read.keys() == state.keys()


def test_both_are_read_from_the_authors_ann_checkpoints():
    """"ann": trained on the annotations (their folder's readme), the networks of Table II's "3D annotation" rows."""
    assert rjw.FILES["drow3"][0] == "ckpt_jrdb_ann_drow3_e40.pth"
    assert rjw.FILES["dr-spaam"][0] == "ckpt_jrdb_ann_dr_spaam_e20.pth"
    assert set(rjw.OUT) == set(rjw.FILES) == set(rjw.METADATA)
