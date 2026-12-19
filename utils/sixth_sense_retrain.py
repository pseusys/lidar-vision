#!/usr/bin/env python3
"""Sixth-Sense's network trained on FROG, DROW and JRDB by its authors' own `train.py`, one seed each, and scored here.

Their network (Arreghini et al., ARSO 2026) is a seven-layer 1D FCN over a 360-ray "virtual" scan: the robot's lasers
binned onto one ray a degree round its base, the last 30 scans each moved into the current pose as its channels, newest
first. Nothing in it is tied to their robot, so each dataset is written in their HDF5 layout and their `core/train.py`
trains on it as released:

- **the virtual scan** is each dataset's own laser, its 30 latest scans moved into the current pose by the dataset's
  odometry (`relative_poses`, never back past the recording's first scan, as theirs stops at the file's) and binned by
  their own functions: the nearest return per ray, one-ray gaps filled from their neighbours, 10 m wherever nothing is
  nearer -- their virtual scan's range, and the most their distance head can say;
- **the labels** are their per-ray presence and distance, built by their own binning and one-ray dilation from each
  annotated person's (range, bearing); there is no orientation label, so its loss is off (`as_trained_here`), the one
  stated departure in what is learnt;
- **the mask** they train inside, their camera's view, is the laser's: the rays its beams cover.

Their script runs in this process with two changes that touch neither the network nor the recipe: its data loader
reads in the main process (Windows cannot hand their open HDF5 file to worker processes), and its TensorBoard log is
not written (the package is not installed here). Their 10 epochs, batch 64, Adam at 1e-3, augmentation and the weights
with the lowest validation loss (`best.pth`, as their released model ships) are theirs.

Scoring: their network on each test scan, their peak suppression at its lowest threshold (0.1) giving each peak's
bearing and distance, as `sixth_sense_baseline.py` reads their released model, matched at 0.5 m against the dataset's
own test labels -- JRDB's DR-SPAAM's way, the labels the laser sees. A person past 10 m is beyond what their network
can place, and stays a miss.

    python sixth_sense_retrain.py export --dataset drow
    python sixth_sense_retrain.py train --dataset drow
    python sixth_sense_retrain.py score --dataset drow --out ../results/sixth_sense_model_drow_test.json
    python sixth_sense_retrain.py latency --dataset drow --device cpu --threads 4 --frames 2000 --out latency.json

`latency` times a run as `sixth_sense_baseline.py --latency` times the released model: one row of the dataset's test,
written in their layout, at a time after a warm-up, their network and their peak suppression apart. The history is read
from the file, where a robot would move its 29 past scans into the current pose, so the figure is a floor, as theirs is.
"""
import argparse
import contextlib
import json
import runpy
import shutil
import sys
import types
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import h5py
import numpy as np
import torch
import yaml

from sixth_sense_baseline import LATENCY_WARMUP, UPSTREAM, peaks, predict
from sixth_sense_baseline import latency as timed_rows
from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES
from takheliped.utils.drow_utils import project_cartesian_from_polar
from train_takheliped import DATASETS, load_frames, past_frames, relative_poses, score_detections

PACKAGE = UPSTREAM / "lidar_human_pose_estimation"
CONFIG = PACKAGE / "config" / "train_config.yaml"
#: Their `history_parameters`: the 30 latest scans, one apart.
HISTORY = 30
#: Their virtual scan's range, and `_d_max`, the most their distance head can output.
RANGE_MAX_M = 10.0
DATA = UPSTREAM / "hdf5"
RUNS = Path(__file__).resolve().parents[1] / "checkpoints_sixth_sense"
SPLITS = ("train", "val", "test")
#: Written into a run once their script has finished it: theirs saves `best.pth` after every epoch, so only this says
#: all of them ran.
DONE = "trained.json"
#: The datasets written; each is read through `train_takheliped`'s loader, official partition.
SOURCES = ("frog", "drow", "jrdb")
_RAYS = torch.from_numpy(np.asarray(RAY_ANGLES, np.float64))


def _theirs() -> None:
    """Their package on the path. It is downloaded by `library/setup.py`, not vendored, so it is imported where used."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def _binned(rng: torch.Tensor, bearing: torch.Tensor) -> torch.Tensor:
    """Points `[..., P]` as (range, bearing in their base frame) onto their 360 rays, as their virtual scan is built."""
    _theirs()
    from lidar_human_pose_estimation.core.config import _eps
    from lidar_human_pose_estimation.utils import geom_utils, sensor_utils
    rays = geom_utils.aggregate_scan_history(rng, bearing, _RAYS, wrap=True, reduce="amin", default=1 / _eps)
    rays[rays >= 1 / _eps] = torch.nan
    sensor_utils.impute_nan(rays)
    rays[rays.isnan()] = RANGE_MAX_M
    return rays.clamp(max=RANGE_MAX_M)


def virtual_history(split, angles: np.ndarray, length: int = HISTORY, frames=None, batch: int = 256) -> np.ndarray:
    """Each of `frames`' virtual scan history `[F, length, 360]` (the split's annotated scans by default), newest first:
    the scan `k` back, never past its recording's first, moved into the current pose and binned onto their rays."""
    frames = np.asarray(split.annotated if frames is None else frames)
    angles = np.asarray(angles, np.float64)
    out = np.empty((len(frames), length, len(_RAYS)), np.float32)
    for lo in range(0, len(frames), batch):
        now = frames[lo:lo + batch]
        back = past_frames(split, now, np.arange(length))
        rel = relative_poses(split.poses, now, back)
        r = split.scans[back].astype(np.float64)
        fwd, left = r * np.cos(angles), r * np.sin(angles)
        c, s = np.cos(rel[..., 2:3]), np.sin(rel[..., 2:3])
        x, y = rel[..., 0:1] + c * fwd - s * left, rel[..., 1:2] + s * fwd + c * left
        out[lo:lo + len(now)] = _binned(torch.from_numpy(np.hypot(x, y)), torch.from_numpy(np.arctan2(y, x))).numpy()
    return out


def ray_labels(people_polar: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One scan's people as their per-ray labels `[360]` each: presence, distance and relative bearing. A person is the ray
    of its bearing and one either side, the nearest person where two share a ray, as their `gt_from_gt_frame_detections`
    builds them; the bearing, their orientation label, is not annotated here and stays 0."""
    _theirs()
    from lidar_human_pose_estimation.core.config import _eps
    from lidar_human_pose_estimation.utils import geom_utils, gt_utils
    people = torch.from_numpy(np.asarray(people_polar, np.float64).reshape(1, -1, 2))
    distance = geom_utils.aggregate_scan(people[..., 0], people[..., 1], _RAYS, wrap=True, reduce="amin", default=1 / _eps)
    distance = gt_utils.circular_dilation(distance, 1)
    distance = torch.where(distance == 1 / _eps, 0, distance)[0].numpy().astype(np.float32)
    return (distance > 0).astype(np.float32), distance, np.zeros_like(distance)


def view_mask(angles: np.ndarray) -> np.ndarray:
    """The rays `[360]` the laser's beams fall on: where their loss reads labels, as it reads their camera's view."""
    _theirs()
    from lidar_human_pose_estimation.core.config import _eps
    from lidar_human_pose_estimation.utils import geom_utils
    beams = torch.from_numpy(np.asarray(angles, np.float64))[None]
    hit = geom_utils.aggregate_scan(torch.ones_like(beams), beams, _RAYS, wrap=True, reduce="amin", default=1 / _eps)
    return (hit[0] < 1 / _eps).numpy()


def write_split(path: Path, split, angles: np.ndarray, chunk: int = 4096) -> None:
    """One split in their layout, a row per annotated scan in the split's own order, its history written `chunk` rows
    at a time: FROG's train split alone is 4.7 GB of it. It is written beside `path` and moved there once whole, since
    the queue's runner counts an export done once its files exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [ray_labels(p) for p in split.people_polar]
    mask = view_mask(angles).astype(np.float32)
    annotated = np.asarray(split.annotated)
    partial = path.with_name(path.name + ".partial")
    with h5py.File(partial, "w") as f:
        history = f.create_dataset("scan_virtual_history", shape=(len(annotated), HISTORY, len(_RAYS)), dtype=np.float32,
                                   chunks=(1, HISTORY, len(_RAYS)) if len(annotated) else None)
        for lo in range(0, len(annotated), chunk):
            history[lo:lo + chunk] = virtual_history(split, angles, frames=annotated[lo:lo + chunk])
        f["camera_fov_mask"] = np.tile(mask, (len(labels), 1))
        for key, column in (("humans_presence_sensor", 0), ("humans_distance_sensor", 1), ("humans_relative_bearing_sensor", 2)):
            f[key] = np.stack([label[column] for label in labels]) if labels else np.zeros((0, len(_RAYS)), np.float32)
    partial.replace(path)


def their_dataset(paths: Sequence[Path]):
    """Their training dataset over `paths`, as their `train.py` builds its validation set (no augmentation)."""
    _theirs()
    from lidar_human_pose_estimation.core.dataset import get_dataset
    return get_dataset(datasets_filenames=list(paths), augment=False, history_parameters=dict(length=HISTORY, stride=1))


def their_config(train_files: Sequence[Path], val_files: Sequence[Path], **train_configs) -> dict:
    """Their released `train_config.yaml` with this dataset's files; `train_configs` overrides are for the tests alone."""
    with open(CONFIG, "r") as f:
        config = yaml.safe_load(f)
    config.update(model_nickname=False, training_files=[str(p) for p in train_files], validation_files=[str(p) for p in val_files])
    config["train_configs"].update(train_configs)
    return config


class _NoLog:
    """TensorBoard's `SummaryWriter`, writing nothing: their script logs to it and the package is not installed here."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@contextlib.contextmanager
def as_trained_here(orientation: bool) -> Iterator[None]:
    """Their package as `train` runs it: the data loader in this process, no TensorBoard log, and without orientation
    labels, their loss without its orientation term -- the network keeps its orientation outputs, which their epoch loop
    reads, untrained."""
    _theirs()
    from lidar_human_pose_estimation.core import model

    class InProcess(torch.utils.data.DataLoader):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "num_workers": 0})

    class Loss(model.LHPELossFunction):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.orientation = self.orientation and orientation

    board = types.ModuleType("torch.utils.tensorboard")
    board.SummaryWriter = _NoLog
    saved = (torch.utils.data.DataLoader, model.LHPELossFunction, sys.modules.get("torch.utils.tensorboard"))
    torch.utils.data.DataLoader, model.LHPELossFunction = InProcess, Loss
    sys.modules["torch.utils.tensorboard"] = board
    try:
        yield
    finally:
        torch.utils.data.DataLoader, model.LHPELossFunction = saved[0], saved[1]
        if saved[2] is None:
            sys.modules.pop("torch.utils.tensorboard", None)
        else:
            sys.modules["torch.utils.tensorboard"] = saved[2]


def train(config: dict, out: Path, device: str, orientation: bool = False) -> None:
    """Their `core/train.py` as released on `config`, its run written to `out` (which must not exist, as theirs refuses)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    config_path = out.parent / f"{out.name}.train_config.yaml"
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)
    argv = sys.argv
    sys.argv = ["train.py", "--input", str(config_path), "--model", str(out), "--device", device, "--quiet"]
    try:
        with as_trained_here(orientation):
            runpy.run_path(str(PACKAGE / "core" / "train.py"), run_name="__main__")
    finally:
        sys.argv = argv


def set_aside_unfinished(run: Path) -> None:
    """A run their script did not finish, moved aside as `<run>.unfinished` (replacing the last), since theirs refuses a
    folder that exists."""
    if run.exists() and not (run / DONE).exists():
        aside = run.with_name(f"{run.name}.unfinished")
        if aside.exists():
            shutil.rmtree(aside)
        run.rename(aside)


def their_trained_model(run: Path, device: str) -> Tuple[torch.nn.Module, dict]:
    """A run's network with its lowest-validation-loss weights, built as their `core/test.py` builds it."""
    _theirs()
    from lidar_human_pose_estimation.core.model import FCN
    with open(run / "train_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    net = FCN(input_channels=config["history_parameters"]["length"], use_skip_connection=config["fcn_configs"]["use_skip_connection"],
              layer_configs=config["fcn_configs"]["layer_configs"], loss_activation=config["train_configs"]["loss_function"]).to(device)
    net.load_state_dict(torch.load(run / "best.pth", map_location=device))
    return net.eval(), config


def detections(pred: Dict[str, torch.Tensor]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Their peaks per scan as (scores `[P]`, xy `[P, 2]` in this project's frame)."""
    out = []
    for row in peaks(pred):
        rng, bearing = np.hypot(row[:, 1], row[:, 2]), np.arctan2(row[:, 2], row[:, 1])
        out.append((row[:, 0], np.stack(project_cartesian_from_polar(rng, bearing), 1).reshape(-1, 2)))
    return out


def score(run: Path, test_file: Path, people_xy: Sequence[np.ndarray], device: str) -> Dict[str, float]:
    """A run's best weights on every scan of `test_file`, scored at 0.5 m against `people_xy`, one array per scan."""
    net, config = their_trained_model(run, device)
    with h5py.File(test_file, "r") as f:
        pred = predict(net, f["scan_virtual_history"], config["history_parameters"]["length"], device)
    found = detections(pred)
    if len(found) != len(people_xy):
        raise ValueError(f"{test_file} holds {len(found)} scans and the split {len(people_xy)}")
    frames = [(scores, xy, np.asarray(gt, np.float64).reshape(-1, 2)) for (scores, xy), gt in zip(found, people_xy)]
    return {k: float(v) for k, v in score_detections(frames).items() if np.isscalar(v)}


def latency(run: Path, test_file: Path, frames: int, device: str, threads: int) -> Dict[str, object]:
    """A run's best weights timed on `frames` rows of `test_file` after the device's warm-up -- every row it holds past
    the warm-up, if fewer -- as the released model is timed."""
    torch.set_num_threads(threads)
    net, config = their_trained_model(run, device)
    warmup = LATENCY_WARMUP["cuda" if device.startswith("cuda") else "cpu"]
    with h5py.File(test_file, "r") as f:
        history = f["scan_virtual_history"]
        result = timed_rows(net, history, config["history_parameters"]["length"], min(frames, len(history) - warmup), device, warmup)
    result.update(device=device, threads=torch.get_num_threads(), test_file=test_file.name, history_read_from_file=True)
    return result


def files(dataset: str) -> Dict[str, Path]:
    return {split: DATA / dataset / f"{dataset}_{split}.h5" for split in SPLITS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("export", "write a dataset's official splits in their layout"),
                       ("train", "train their network on them with their train.py"),
                       ("score", "score a run's best weights on the dataset's test split"),
                       ("latency", "time a run's best weights on the dataset's test split, one row at a time")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--dataset", choices=SOURCES, required=True)
        if name != "export":
            command.add_argument("--run", type=Path, default=None, help="default: checkpoints_sixth_sense/sixth_sense_model_<dataset>")
            command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name in ("score", "latency"):
            command.add_argument("--out", type=Path, required=True)
        if name == "latency":
            command.add_argument("--frames", type=int, default=2000, help="rows timed after the warm-up")
            command.add_argument("--threads", type=int, default=4, help="CPU threads, as this project's protocol")
    args = parser.parse_args()
    spec, paths = DATASETS[args.dataset], files(args.dataset)
    run = getattr(args, "run", None) or RUNS / f"sixth_sense_model_{args.dataset}"
    if args.command == "export":
        written = []
        for split in SPLITS:
            frames = load_frames(split, "official", spec)
            write_split(paths[split], frames, spec.angles())
            written.append(f"{paths[split]}: {len(frames.annotated)} scans, {sum(len(p) for p in frames.people_polar)} people")
            print(f"{split} done", flush=True)
            del frames
        print("wrote " + "\n      ".join(written), flush=True)     # the queue's runner reads `wrote` as a job's last line
    elif args.command == "train":
        set_aside_unfinished(run)
        config = their_config([paths["train"]], [paths["val"]])
        train(config, run, args.device)
        (run / DONE).write_text(json.dumps(dict(dataset=args.dataset, epochs=config["train_configs"]["num_epochs"]), indent=1) + "\n",
                                encoding="utf-8")
    elif args.command == "latency":
        result = dict(latency(run, paths["test"], args.frames, args.device, args.threads), dataset=args.dataset, run=str(run))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"{run.name} on {args.device}, {result['threads']} threads, {result['frames']} rows: "
              + "  ".join(f"{k} {v['median']:.2f} ms (p99 {v['p99']:.2f})" for k, v in result.items() if isinstance(v, dict)), flush=True)
    else:
        result = dict(score(run, paths["test"], load_frames("test", "official", spec).people_xy, args.device),
                      dataset=args.dataset, split="test", run=str(run))
        print(f"{run.name} on {args.dataset} test: AP {result['ap']:.2%} over {result['frames']:.0f} frames, {result['people']:.0f} people")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
