#!/usr/bin/env python3
"""A trained TAKHeLiPeD pair -- stage 2 and its stage-3 memory -- as `safetensors` plus a JSON config, and back.

The release format approved by the owner (2026-11-25). A `.pth` checkpoint is a pickle, and loading one runs code;
weights handed to other people are tensors and text instead:

    <name>.stage2.safetensors   the stage-2 network's tensors
    <name>.stage3.safetensors   the memory's tensors
    <name>.json                 everything the checkpoints' `args` carried -- the shape keys, the stamped decode
                                (`merge_radii_m`, `cross_class_m`), the memory's calibration and slot count, whether it
                                reads decoder features -- with the dataset, the epochs, the source paths and each file's
                                SHA-256

`load_pair(<name>.json)` rebuilds both networks the way `calibration_network` and `object_memory` rebuild a `.pth`,
so a release loads with neither pickle nor a dataset. Fold networks are not exported: they only train stage 3, and the
recipe regenerates them.

    python export_weights.py --stage2 <run>/step2_calibration.val_chosen.pth --memory <run>/step3a_object_memory.best.pth \\
        --name drow_s0 --out ../weights_archive/<release> [--recommended]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from safetensors.torch import load_file, save_file  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory  # noqa: E402
from train_takheliped import DATASETS, calibration_network, object_memory  # noqa: E402

FORMAT = "takheliped-release-1"


def _tensors(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """A state dict as `save_file` takes it: every tensor contiguous and owning its own storage."""
    return {k: v.detach().contiguous().clone() for k, v in state.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_pair(stage2: Path, memory: Path, name: str, out: Path, recommended: bool = False) -> Path:
    """Write `name`'s three files into `out` from the `.pth` checkpoints at `stage2` and `memory`; the config's path."""
    out.mkdir(parents=True, exist_ok=True)
    s2 = torch.load(stage2, map_location="cpu", weights_only=False)
    s3 = torch.load(memory, map_location="cpu", weights_only=False)
    files = {"stage2": f"{name}.stage2.safetensors", "stage3": f"{name}.stage3.safetensors"}
    save_file(_tensors(s2["model"]), str(out / files["stage2"]))
    save_file(_tensors(s3["model"]), str(out / files["stage3"]))
    config = dict(format=FORMAT, name=name, recommended=recommended,
                  dataset=s2.get("dataset", s2["args"].get("dataset")), partition=s2.get("frog_mode", s2["args"].get("frog_mode")),
                  beam_stride=int(s2.get("beam_stride", s2["args"].get("beam_stride", 1))),
                  stage2=dict(args=s2["args"], epoch=s2.get("epoch"), source=str(stage2)),
                  stage3=dict(args=s3["args"], epoch=s3.get("epoch"), calibration=s3.get("calibration"), source=str(memory)),
                  files=files, sha256={part: _sha256(out / file) for part, file in files.items()})
    path = out / f"{name}.json"
    path.write_text(json.dumps(config, indent=1, default=float), encoding="utf-8")
    return path


def load_pair(config_path: Path, device: str = "cpu") -> Tuple[CalibrationNetwork, ObjectMemory, Dict]:
    """The stage-2 network and memory a release config names, built and loaded as trained, with the config itself."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("format") != FORMAT:
        raise ValueError(f"{config_path} is not a {FORMAT} config")
    root = Path(config_path).parent
    for part, file in config["files"].items():
        if _sha256(root / file) != config["sha256"][part]:
            raise ValueError(f"{file} does not match the hash its config recorded")
    angles = DATASETS[config["dataset"]].decimated(config["beam_stride"]).angles()
    net = calibration_network(dict(model=load_file(str(root / config["files"]["stage2"])), args=config["stage2"]["args"]), angles)
    stage3 = dict(model=load_file(str(root / config["files"]["stage3"])), args=config["stage3"]["args"])
    if config["stage3"].get("calibration") is not None:
        stage3["calibration"] = config["stage3"]["calibration"]
    memory = object_memory(stage3, net.head.in_channels)
    return net.to(device).eval(), memory.to(device).eval(), config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True)
    ap.add_argument("--memory", type=Path, required=True)
    ap.add_argument("--name", required=True, help="the files' stem, e.g. drow_s0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recommended", action="store_true", help="mark this seed as the dataset's recommended model")
    args = ap.parse_args(argv)
    path = export_pair(args.stage2, args.memory, args.name, args.out, args.recommended)
    load_pair(path)                                         # the release must load before it is called one
    print(f"wrote {path} and its two safetensors files; it loads back", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
