#!/usr/bin/env python3
"""A trained TAKHeLiPeD pair -- stage 2 and its stage-3 memory -- as `safetensors` plus a JSON config, and back.

The release format approved 2026-11-25. A `.pth` checkpoint is a pickle, and loading one runs code;
weights handed to other people are tensors and text instead:

    <name>.stage2.safetensors   the stage-2 network's tensors
    <name>.stage3.safetensors   the memory's tensors
    <name>.json                 everything the checkpoints' `args` carried -- the shape keys, the stamped decode
                                (`merge_radii_m`, `cross_class_m`), the memory's calibration and slot count, whether it
                                reads decoder features -- with the dataset, the epochs, the source paths and each file's
                                SHA-256

`load_pair(<name>.json)` rebuilds both networks the way `calibration_network` and `object_memory` rebuild a `.pth`,
so a release loads with neither pickle nor a dataset. Fold networks are not exported: they only train stage 3, and the
recipe regenerates them. Every path a checkpoint stored is written relative to the repository, so no config names the
machine it was trained on.

`--all` exports the release itself (decided 2026-11-25): every seed phase 4 reported, on every dataset, and every
sub-row's three seeds, one directory per dataset and partition. DROW's seeds, `official` and `balanced`, are the ones
trained with the range paste, its drop-in since 2026-12-10, each the pair its score read. The seed whose memory reads
the median val AP of its group is marked recommended, never the best one. `index.json` lists each group's seeds, val
APs, recommended seed, the flags its test was read with and its dataset's licence. `--zip` packs the directory beside
it. Neither is published until every dataset's licence allows it.

`--restore` goes the other way (2026-12-24): every pair of an unpacked release saved back as the two `.pth` checkpoints
it was exported from, at the paths its config records, under this repository, since every script that trains or scores
reads a checkpoint by path. A file already there is kept: a release carries no optimiser and no validation readings.

    python export_weights.py --stage2 <run>/step2_calibration.val_chosen.pth --memory <run>/step3a_object_memory.best.pth \\
        --name drow_s0 --out ../weights_archive/<release> [--recommended]
    python export_weights.py --all --out ../weights_archive/<release> --zip
    python export_weights.py --restore ../weights_archive/<release>
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from safetensors.torch import load_file, save_file  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory  # noqa: E402
from train_takheliped import DATASETS, calibration_network, object_memory  # noqa: E402

FORMAT = "takheliped-release-1"
REPO = _HERE.parent.resolve()
#: Each dataset's licence as read on 2026-12-04 (`docs/ARCHITECTURE.md` section 7.3); the weights trained on it inherit it.
LICENCES = {"drow": "CC BY-NC-SA 3.0 (the DROW authors' README)",
            "jrdb": "CC BY-NC-SA 3.0 (a secondary source; Monash's own terms still to read)",
            "sixth-sense": "CC BY 4.0 (the Zenodo record's Rights field)",
            "frog": "none stated on its dataset page: not to be published without the FROG authors' word"}
#: The stored arguments naming a file or directory, which `portable` writes relative to the repository.
_PATH_ARGS = ("stage2", "out_dir")


@dataclass(frozen=True)
class Release:
    """One released seed: its stage 2, its memory, and the flags its test was read with."""
    dataset: str
    partition: str
    seed: int
    stage2: Path
    memory: Path
    flags: Tuple[str, ...]


def _releases() -> List[Release]:
    """Every seed phase 4 reported on FROG and JRDB, DROW's same five seeds trained with the range paste in place of
    phase 4's, Sixth-Sense's memory trained on the full circle (its adopted memory, 2026-12-07) read on the wrapped
    circle, and every sub-row's three seeds, each the pair its score read with that score's flags: FROG `balanced`
    (seed 0 phase 4's), DROW `balanced` with the range paste, and Sixth-Sense `balanced` and `geometry-balanced`."""
    import queue_drow_paste_whole as drow_paste
    import queue_paste_drow_jrdb as drow_paste_s0
    import queue_phase4 as phase4
    import queue_sub_row_seeds as sub_rows
    from queue_sixth_sense_window_memory import window_memory
    pasted = {}
    for job in (drow_paste_s0.SCORED, *(j for j in drow_paste.JOBS if j.name.endswith("_scored"))):
        memory = Path(job.cli[job.cli.index("--memory") + 1])
        pasted[int(memory.parent.name.rsplit("_s", 1)[1])] = (Path(job.cli[job.cli.index("--stage2") + 1]), memory)
    releases = []
    for name, stage2, flags in phase4.FINALS:
        dataset = flags[flags.index("--dataset") + 1] if "--dataset" in flags else "frog"
        seed, memory = int(name.rsplit("_s", 1)[1]), phase4.memory_of(name)
        if dataset == "drow":
            stage2, memory = pasted[seed]
        releases.append(Release(dataset, "official", seed, stage2, memory, tuple(flags)))
    for seed in (0, *phase4.SEEDS["sixth-sense"]):
        window = window_memory(seed)
        releases.append(Release("sixth-sense", "official", seed, window.stage2, window.memory,
                                ("--dataset", "sixth-sense-circle", "--frog-mode", "official-stall-unscored")))
    name, stage2, flags = phase4.SECOND[0]
    releases.append(Release("frog", "balanced", 0, stage2, phase4.memory_of(name), tuple(flags)))
    markers = {("frog", "balanced"): "frog_balanced", ("drow", "balanced"): sub_rows.DROW_NAME,
               **{("sixth-sense", partition): run for partition, (run, _, _) in sub_rows.SIXTH_SENSE_PARTITIONS.items()}}
    for job in sub_rows.JOBS:
        if job.cli[:2] != ("train_takheliped.py", "score") or "--memory" not in job.cli:
            continue
        cut, memory = job.cli.index("--stage2"), Path(job.cli[job.cli.index("--memory") + 1])
        (dataset, partition), = (group for group, marker in markers.items() if marker in memory.parent.name)
        releases.append(Release(dataset, partition, int(memory.parent.name.rsplit("_s", 1)[1]), Path(job.cli[cut + 1]), memory,
                                tuple(job.cli[2:cut])))
    return releases


RELEASES = _releases()
_ROOTS = tuple(f"{root}{sep}" for root, sep in ((str(REPO), "\\"), (str(REPO).replace("\\", "\\\\"), "\\\\"), (REPO.as_posix(), "/")))


def portable(value):
    """`value` with every string that names this repository made relative to it, separators as `/`."""
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, str) and any(root in value for root in _ROOTS):
        for root in _ROOTS:
            value = value.replace(root, "")
        return value.replace("\\\\", "/").replace("\\", "/")
    return value


def median_seed(aps: Dict[int, float]) -> int:
    """The seed whose val AP is its group's median, the lower middle one when the count is even."""
    ranked = sorted(aps, key=aps.get)
    return ranked[(len(ranked) - 1) // 2]


def _json_value(value):
    raise TypeError(f"{type(value).__name__} has no place in a release config: {value!r}")


def _tensors(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """A state dict as `save_file` takes it: every tensor contiguous and owning its own storage."""
    return {k: v.detach().contiguous().clone() for k, v in state.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_pair(stage2: Path, memory: Path, name: str, out: Path, recommended: bool = False, read_with: Sequence[str] = (),
                dataset: str = "frog", partition: str = "official") -> Path:
    """Write `name`'s three files into `out` from the `.pth` checkpoints at `stage2` and `memory`; the config's path.
    `read_with` is the flags its test was read with; `dataset` and `partition` stand where a checkpoint written before
    `--dataset` existed names neither, as FROG's own defaults."""
    out.mkdir(parents=True, exist_ok=True)
    s2 = torch.load(stage2, map_location="cpu", weights_only=False)
    s3 = torch.load(memory, map_location="cpu", weights_only=False)
    files = {"stage2": f"{name}.stage2.safetensors", "stage3": f"{name}.stage3.safetensors"}
    save_file(_tensors(s2["model"]), str(out / files["stage2"]))
    save_file(_tensors(s3["model"]), str(out / files["stage3"]))
    config = dict(format=FORMAT, name=name, recommended=recommended,
                  dataset=s2.get("dataset", s2["args"].get("dataset")) or dataset,
                  partition=s2.get("frog_mode", s2["args"].get("frog_mode")) or partition,
                  beam_stride=int(s2.get("beam_stride", s2["args"].get("beam_stride", 1))),
                  read_with=list(read_with),
                  stage2=dict(args=s2["args"], epoch=s2.get("epoch"), source=str(Path(stage2).resolve())),
                  stage3=dict(args=s3["args"], epoch=s3.get("epoch"), calibration=s3.get("calibration"), source=str(Path(memory).resolve())),
                  files=files, sha256={part: _sha256(out / file) for part, file in files.items()})
    config["licence"] = LICENCES.get(config["dataset"])
    path = out / f"{name}.json"
    path.write_text(json.dumps(portable(config), indent=1, default=_json_value), encoding="utf-8")
    return path


def export_all(releases: Sequence[Release], out: Path) -> Path:
    """Every release into `out/<dataset>_<partition>/`, each group's median-val seed recommended and each pair loaded back
    before it counts; the index's path."""
    groups: Dict[Tuple[str, str], List[Release]] = {}
    for release in releases:
        groups.setdefault((release.dataset, release.partition), []).append(release)
    index = dict(format=FORMAT, groups=[])
    for (dataset, partition), members in groups.items():
        aps = {r.seed: float(torch.load(r.memory, map_location="cpu", weights_only=False)["val"]["memory"]["ap"]) for r in members}
        recommended = median_seed(aps)
        for r in sorted(members, key=lambda r: r.seed):
            config = export_pair(r.stage2, r.memory, f"{dataset}_{partition}_s{r.seed}", out / f"{dataset}_{partition}",
                                 r.seed == recommended, r.flags, dataset, partition)
            load_pair(config)
            print(f"wrote {config.name}; it loads back", flush=True)
        index["groups"].append(dict(dataset=dataset, partition=partition, licence=LICENCES[dataset], read_with=list(members[0].flags),
                                    seeds=sorted(aps), val_ap=aps, recommended=f"{dataset}_{partition}_s{recommended}"))
    path = out / "index.json"
    path.write_text(json.dumps(index, indent=1), encoding="utf-8")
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


def _rooted(args: Dict, repo: Path) -> Dict:
    """`args` as a checkpoint trained in `repo` stores them: every path `portable` made relative made absolute again,
    the fold networks' inside their list's repr."""
    args = dict(args)
    for key in _PATH_ARGS:
        if isinstance(args.get(key), str):
            args[key] = str(repo / args[key])
    if isinstance(args.get("fold_stage2"), str):
        args["fold_stage2"] = re.sub(r"Path\('([^']*)'\)", lambda m: f"Path('{(repo / m.group(1)).as_posix()}')", args["fold_stage2"])
    return args


def restore_pair(config_path: Path, repo: Path = REPO) -> List[Path]:
    """The pair a release config names, saved under `repo` as the `.pth` checkpoints it was exported from; the files
    written, stage 2 first.

    Each holds what a script reading it by path reads: the tensors, the epoch, the stored arguments with their paths
    under `repo`, the half's own dataset, partition and stride, and the memory's calibration. A file already at its
    path is kept. The hashes are checked and the pair loaded before anything is written."""
    net, memory, config = load_pair(config_path)
    written = []
    for part, network in (("stage2", net), ("stage3", memory)):
        half = config[part]
        path = repo / half["source"]
        if path.exists():
            continue
        args = _rooted(half["args"], repo)
        checkpoint = dict(model=network.state_dict(), epoch=half["epoch"], args=args,
                          dataset=args.get("dataset") or config["dataset"], frog_mode=args.get("frog_mode") or config["partition"],
                          beam_stride=int(args.get("beam_stride", config["beam_stride"])))
        if half.get("calibration") is not None:
            checkpoint["calibration"] = half["calibration"]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path)
    ap.add_argument("--memory", type=Path)
    ap.add_argument("--name", help="the files' stem, e.g. drow_s0")
    ap.add_argument("--out", type=Path, help="the release directory to write; required unless --restore")
    ap.add_argument("--recommended", action="store_true", help="mark this seed as the dataset's recommended model")
    ap.add_argument("--all", action="store_true", help="export every released seed (RELEASES) instead of one pair")
    ap.add_argument("--zip", action="store_true", help="with --all: pack the directory into <out>.zip beside it")
    ap.add_argument("--restore", type=Path, metavar="RELEASE",
                    help="save every pair of an unpacked release back as the .pth checkpoints it was exported from, under "
                         "this repository, keeping any already there")
    args = ap.parse_args(argv)
    if args.restore:
        for config in sorted(p for p in args.restore.rglob("*.json") if p.name != "index.json"):
            written = restore_pair(config, REPO)
            kept = f"; kept {2 - len(written)} already there" if len(written) < 2 else ""
            print(f"{config.name}: wrote {', '.join(p.relative_to(REPO).as_posix() for p in written) or 'nothing'}{kept}", flush=True)
        return 0
    if args.out is None:
        ap.error("--out is required without --restore")
    if args.all:
        path = export_all(RELEASES, args.out)
        print(f"wrote {path}", flush=True)
        if args.zip:
            print(f"packed {shutil.make_archive(str(args.out), 'zip', args.out.parent, args.out.name)}", flush=True)
        return 0
    if not (args.stage2 and args.memory and args.name):
        ap.error("--stage2, --memory and --name are required without --all")
    path = export_pair(args.stage2, args.memory, args.name, args.out, args.recommended)
    load_pair(path)                                         # the release must load before it is called one
    print(f"wrote {path} and its two safetensors files; it loads back", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
