"""`utils/export_weights.py`: a trained pair as `safetensors` and a JSON config, loaded back with no pickle and no dataset.

The release format the owner approved (2026-11-25). What must hold: the loaded networks are the trained ones tensor for
tensor; everything a `.pth` checkpoint's `args` carry -- the shape keys, the stamped decode, the memory's calibration,
whether it reads features -- survives in the config; and the files the config names are the files written, by hash.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from export_weights import export_pair, load_pair  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory, SlotRules  # noqa: E402
from train_takheliped import DROW, DecodeSettings, decode_settings  # noqa: E402


def trained_pair(tmp_path):
    torch.manual_seed(0)
    angles = torch.from_numpy(DROW.angles())
    net = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, head="multiclass",
                             class_norm="softmax", classes=3, max_range_m=29.99)
    stage2_args = {"dataset": "drow", "frog_mode": "official", "beam_stride": "1", "channels": "(8, 16, 32)", "blocks": "(1, 1, 1)",
                   "bottleneck_blocks": "1", "head": "multiclass", "class_norm": "softmax", "classes": "3", "max_range_m": "29.99",
                   "merge_radii_m": "[0.5, 1.0, 1.2]", "cross_class_m": "0.0"}
    stage2 = tmp_path / "run" / "step2_calibration.val_chosen.pth"
    stage2.parent.mkdir()
    torch.save(dict(model=net.state_dict(), epoch=6.5, args=stage2_args, dataset="drow", frog_mode="official", beam_stride=1), stage2)
    memory = ObjectMemory(SlotRules(capacity=64), dim=16, heads=2, recurrence="mingru", exchange=False, learned_match=False)
    memory_args = {"dim": "16", "heads": "2", "recurrence": "mingru", "slots": "64", "coast": "False", "exchange": "False",
                   "learned_match": "False", "candidate_features": "False", "stage2": str(stage2)}
    stage3 = tmp_path / "memory" / "step3a_object_memory.best.pth"
    stage3.parent.mkdir()
    torch.save(dict(model=memory.state_dict(), epoch=8, args=memory_args, calibration=dict(temperature=0.8, bias=-0.1),
                    dataset="drow", frog_mode="official", beam_stride=1), stage3)
    return net, memory, stage2, stage3


def test_the_loaded_pair_is_the_trained_one_tensor_for_tensor(tmp_path):
    net, memory, stage2, stage3 = trained_pair(tmp_path)
    config = export_pair(stage2, stage3, "drow_s0", tmp_path / "release")
    loaded_net, loaded_memory, _ = load_pair(config)
    for mine, theirs in ((net.state_dict(), loaded_net.state_dict()), (memory.state_dict(), loaded_memory.state_dict())):
        assert mine.keys() == theirs.keys()
        for k in mine:
            torch.testing.assert_close(mine[k], theirs[k], rtol=0, atol=0)


def test_the_config_carries_the_decode_the_calibration_and_the_files_by_hash(tmp_path):
    _, _, stage2, stage3 = trained_pair(tmp_path)
    path = export_pair(stage2, stage3, "drow_s0", tmp_path / "release", recommended=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    assert decode_settings(config["stage2"]["args"]) == DecodeSettings((0.5, 1.0, 1.2), 0.0)
    assert config["stage3"]["calibration"] == {"temperature": 0.8, "bias": -0.1}
    assert config["dataset"] == "drow" and config["recommended"] is True
    for part in ("stage2", "stage3"):
        file = path.parent / config["files"][part]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == config["sha256"][part]
    _, loaded_memory, _ = load_pair(path)
    assert loaded_memory.feature_dim == 0 and loaded_memory.rules.capacity == 64


def test_the_release_needs_no_pickle(tmp_path):
    _, _, stage2, stage3 = trained_pair(tmp_path)
    path = export_pair(stage2, stage3, "drow_s0", tmp_path / "release")
    assert sorted(p.suffix for p in path.parent.iterdir()) == [".json", ".safetensors", ".safetensors"]
    np.testing.assert_array_equal(sorted(json.loads(path.read_text(encoding="utf-8"))["files"]), ["stage2", "stage3"])
