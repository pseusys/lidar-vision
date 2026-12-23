#!/usr/bin/env python3
"""The authors' own JRDB-trained DROW3 and DR-SPAAM, written as this project's checkpoints so `evaluate.py` scores them
by the very commands the two retrains here were scored with.

DROW3 and DR-SPAAM retrained here on JRDB by DR-SPAAM's recipes read 71.71% and 70.91% person AP at 0.5 m on its 10 test
recordings, 11.2 and 14.0 pp under Jia et al. 2021's Table II (82.9% and 84.9%). Their release
(`github.com/VisualComputingInstitute/2D_lidar_person_detection`, its README's Google Drive folder, subfolder
`self_supervised_person_detection`) holds the networks behind those rows: `ckpt_jrdb_ann_drow3_e40.pth` and
`ckpt_jrdb_ann_dr_spaam_e20.pth`, "ann" for trained on the annotations (the folder's readme), each its last epoch.
Scored through this project's JRDB pipeline, near their figures says the gap is in the training; near the retrains'
says it is in how this project reads or scores JRDB, which TAKHeLiPeD's own JRDB row shares.

DR-SPAAM's tensors already carry this project's names. DROW3's are renamed one to one: their block `b`'s layer `i`
convolution `conv_block_<b>.<i>.0` and batch norm `.1` are this project's `conv<b><a|b|c>` and `bn<b><a|b|c>`, their
`conv_cls` and `conv_reg` its `conv4p` and `conv4v`. Each checkpoint carries the architecture its retrain was trained
with, and a tensor left over or missing is refused. Their files are read with `weights_only=True`.

    python released_jrdb_weights.py            # downloads what is missing, writes both into checkpoints_jrdb/
"""
import argparse
import re
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import torch

UTILS = Path(__file__).resolve().parent
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from queue_third_party_gaps import RELEASED as OUT  # noqa: E402
from train import _build_model, _default_args  # noqa: E402

REPO = UTILS.parent
RELEASED = REPO / "library" / "takheliped" / "include" / "drspaam_jrdb_released"
#: Each network's file in their release and its Google Drive id, read from the folder's listing on 2026-12-23.
FILES = {"drow3": ("ckpt_jrdb_ann_drow3_e40.pth", "1QuB9mwm8h46vIiynFsDKKxlEiUYC0quN"),
         "dr-spaam": ("ckpt_jrdb_ann_dr_spaam_e20.pth", "1gH_pdxUC8diIFUe3_Ky8QiVVCyiR3500")}
#: What each retrain's checkpoint carries (`queue_jrdb_cutout.JRDB_RECIPE`, `queue_drspaam_jrdb.RECIPE`), which is
#: what their JRDB configuration files set.
METADATA = {"drow3": dict(detector="drow", dataset="jrdb", dtime=1, num_scans=1, person_only=True, cutout_name="drspaam"),
            "dr-spaam": dict(detector="drspaam", dataset="jrdb", dtime=1, num_scans=10, person_only=True, drspaam_window=17,
                             panoramic=True)}
_DROW3_BLOCK = re.compile(r"^conv_block_(\d)\.(\d)\.([01])\.(\w+)$")
_DROW3_HEADS = {"conv_cls": "conv4p", "conv_reg": "conv4v"}


def drow3_name(theirs: str) -> str:
    """This project's name for one of their DROW3 tensors."""
    block = _DROW3_BLOCK.match(theirs)
    if block:
        b, i, kind, leaf = block.groups()
        return f"{'conv' if kind == '0' else 'bn'}{b}{'abc'[int(i)]}.{leaf}"
    module, leaf = theirs.rsplit(".", 1)
    if module not in _DROW3_HEADS:
        raise ValueError(f"{theirs} is not a DROW3 tensor of their release")
    return f"{_DROW3_HEADS[module]}.{leaf}"


def _network(detector: str) -> torch.nn.Module:
    meta = METADATA[detector]
    overrides = {k: meta[k] for k in ("person_only", "cutout_name", "drspaam_window", "panoramic") if k in meta}
    return _build_model(_default_args(detector=meta["detector"], dataset=meta["dataset"], time_frame=meta["num_scans"], **overrides))


def as_checkpoint(theirs: Dict[str, torch.Tensor], detector: str, epoch: int) -> dict:
    """`theirs`, one of their `model_state`s, as a checkpoint of this project's that `evaluate.load_network` builds."""
    try:
        state = {drow3_name(k) if detector == "drow3" else k: v for k, v in theirs.items()}
    except ValueError as error:
        raise ValueError(f"{detector}: {error}") from None
    net = _network(detector)
    expected = net.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"{detector}: left over {sorted(state.keys() - expected.keys())}, "
                         f"missing {sorted(expected.keys() - state.keys())}")
    net.load_state_dict(state)                      # strict, so a shape that differs is refused here too
    return dict(METADATA[detector], model=state, epoch=int(epoch))


def read_released(path: Path) -> Tuple[Dict[str, torch.Tensor], int]:
    """One of their files' tensors and the epoch it was saved at."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["model_state"], int(checkpoint["epoch"])


def _fetch(name: str, drive_id: str) -> Path:
    path = RELEASED / name
    if not path.exists():
        RELEASED.mkdir(parents=True, exist_ok=True)
        url = f"https://drive.usercontent.google.com/download?id={drive_id}&export=download&confirm=t"
        urllib.request.urlretrieve(url, path)
        print(f"downloaded {path}", flush=True)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    for detector, (name, drive_id) in FILES.items():
        state, epoch = read_released(_fetch(name, drive_id))
        OUT[detector].parent.mkdir(parents=True, exist_ok=True)
        torch.save(as_checkpoint(state, detector, epoch), OUT[detector])
        print(f"{name} (epoch {epoch}) -> {OUT[detector]}", flush=True)
    print(f"wrote {len(OUT)} checkpoints", flush=True)          # the job's last line (`run_queue.FINISH_MARKERS`)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
