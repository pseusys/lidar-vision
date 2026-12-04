#!/usr/bin/env python3
"""Where one class's labels go and where its detections land: a stage 2's detection confusion table, both ways
(owner, 2026-12-04).

On DROW's `balanced` partition the walker scored 7.64% AP at one seed, against 47.46% for the same recipe on `official`,
and the two other classes stayed in line. A walker can be lost two ways, and the two need different fixes: missed
outright, or found and called a pedestrian or a wheelchair. Per-class AP cannot tell them apart, so this reads them.

The network runs once over a split's annotated frames; every class is decoded as the per-class AP decodes it
(`joint_decode` at the given radii); and on test, three readings:

1. **The confusion table.** Detections are kept at a threshold per class. Each label is paired with a kept detection
   **of its own class first**, one to one within the 0.5 m match radius, as the per-class AP pairs them. Only what is
   left is then paired across classes. So a walker user, whom DROW's protocol labels twice (person and walker), keeps
   their pedestrian detection on their person label and does not lend it to the walker. Rows are label classes plus
   "no label" (a detection on no one); columns are detection classes plus "nothing" (a missed label). Read along a row,
   it says where that class's labels go; down a column, where that class's detections land. It is read at two
   thresholds: the scorer's 0.3, where the reported precision and recall sit, and each class's peak-F1 threshold
   chosen on val.
2. **The beams with no threshold.** On the beams whose endpoint lies within a labelled object's own label radius, the
   mean probability the softmax head gives background and each class. Background is what the softmax leaves, so a walker
   the network does not see shows as background, and one it misreads shows as another class.
3. **Double labels.** The share of walker labels with a person label within each radius. The protocol's double label
   was only ever measured at 0.3 m, where it is 5-8% (`memory/dataset-properties.md`).

The walker's outcomes are also read band by band of range, and every class's AP inside each `--within-m` range (labels
and detections past it removed), so a gap that is really a range shift shows as one.

    python class_confusion.py --stage2 ../checkpoints_three_horizon/<run>/step2_calibration.val_chosen.pth --dataset drow \\
        --frog-mode balanced --decode 0.5 1.0 1.2 --out ../results/class_confusion_<run>.json

Val is read as a second held-out set as well, since a partition that moves a recording between val and test lets two
models read the same labels without either having trained on them. And with no network, `--places` reads where one
class's labels lie on each split of a DROW partition -- how many places hold them, and at what range:

    python class_confusion.py --dataset drow --frog-mode balanced --places --out ../results/walker_places_balanced.json

Score DROW on the annotations (`balanced` or `official`), never on a densified partition, whose labels are interpolated.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from drow_geometry_partition import place  # noqa: E402
from merge_radius_sweep import decoded_inputs, object_labels  # noqa: E402
from takheliped.datasets.drow_partitions import DROW_PARTITIONS  # noqa: E402
from train_takheliped import (DATASETS, DEFAULT_DATASET, EVAL_BATCH, MATCH_RADIUS_M, OPERATING_THRESHOLD, PARTITIONS, SPLITS,  # noqa: E402
                              DecodeSettings, _gated_assignment, calibration_network, dataset_spec, detect_device,
                              joint_decode, load_frames, peak_f1_threshold, restrict_to_range, score_classes,
                              score_detections)

DROW_CLASSES = ("pedestrian", "wheelchair", "walker")
BESIDE_RADII = (0.3, 0.5, 0.8, 1.0)
RANGE_EDGES = (2.0, 4.0, 7.0)

#: One pairing: `(label class, detection class, detection score, label xy)`; a class of `None` is "no label" or "nothing".
Pair = Tuple[Optional[int], Optional[int], float, Optional[np.ndarray]]


def _kept(rows: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """Detections `(class, score, x, y)` at or above their own class's threshold, compared in float32 as the
    precision-recall curve that chose the threshold compares them (`peak_f1_threshold`)."""
    rows = np.asarray(rows, np.float64).reshape(-1, 4)
    if not len(rows):
        return rows
    return rows[rows[:, 1].astype(np.float32) >= np.asarray(thresholds, np.float32)[rows[:, 0].astype(int)]]


def _pairs(rows: np.ndarray, labs: Sequence[np.ndarray], thresholds: Sequence[float], radius: float) -> List[Pair]:
    """One frame's pairings: every label and every kept detection exactly once -- own class first, then across classes."""
    dets = _kept(rows, thresholds)
    labs = [np.asarray(lab, np.float64).reshape(-1, 2) for lab in labs]
    det_used = np.zeros(len(dets), dtype=bool)
    lab_used = [np.zeros(len(lab), dtype=bool) for lab in labs]
    out: List[Pair] = []
    for c, lab in enumerate(labs):
        idx = np.nonzero(dets[:, 0] == c)[0]
        for i, j in _gated_assignment(dets[idx, 2:], np.ones(len(idx), bool), lab, radius):
            out.append((c, c, float(dets[idx[i], 1]), lab[j]))
            det_used[idx[i]] = lab_used[c][j] = True
    rest_d = np.nonzero(~det_used)[0]
    rest_l = [(c, j) for c, used in enumerate(lab_used) for j in np.nonzero(~used)[0]]
    rest_xy = np.asarray([labs[c][j] for c, j in rest_l], np.float64).reshape(-1, 2)
    for i, k in _gated_assignment(dets[rest_d, 2:], np.ones(len(rest_d), bool), rest_xy, radius):
        c, j = rest_l[k]
        out.append((c, int(dets[rest_d[i], 0]), float(dets[rest_d[i], 1]), labs[c][j]))
        det_used[rest_d[i]] = lab_used[c][j] = True
    out += [(c, None, math.nan, labs[c][j]) for c, used in enumerate(lab_used) for j in np.nonzero(~used)[0]]
    out += [(None, int(dets[i, 0]), float(dets[i, 1]), None) for i in np.nonzero(~det_used)[0]]
    return out


def confusion(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]], thresholds: Sequence[float],
              radius: float = MATCH_RADIUS_M) -> Tuple[np.ndarray, Dict[Tuple[int, int], List[float]]]:
    """The confusion counts `[C + 1, C + 1]` -- rows the label classes then "no label", columns the detection classes then
    "nothing" -- over frames of detections `(class, score, x, y)` and labels per class, and each cell's detection scores."""
    classes = len(thresholds)
    counts = np.zeros((classes + 1, classes + 1), dtype=np.int64)
    scores: Dict[Tuple[int, int], List[float]] = {}
    for rows, labs in zip(frames, labels, strict=True):
        for c, d, s, _ in _pairs(rows, labs, thresholds, radius):
            cell = (classes if c is None else c, classes if d is None else d)
            counts[cell] += 1
            if d is not None:
                scores.setdefault(cell, []).append(s)
    return counts, scores


def _band_names(edges: Sequence[float]) -> List[str]:
    return [f"<{edges[0]:g}", *[f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])], f">={edges[-1]:g}"]


def outcomes_by_range(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]], thresholds: Sequence[float],
                      of_class: int, edges: Sequence[float] = RANGE_EDGES, names: Sequence[str] = DROW_CLASSES,
                      radius: float = MATCH_RADIUS_M) -> Dict[str, Dict[str, int]]:
    """Where `of_class`'s labels go, band by band of their range from the sensor: per band, how many each detection
    class took and how many nothing did."""
    columns = [*names[:len(thresholds)], "nothing"]
    bands = _band_names(edges)
    out = {band: {name: 0 for name in columns} for band in bands}
    for rows, labs in zip(frames, labels, strict=True):
        for c, d, _, xy in _pairs(rows, labs, thresholds, radius):
            if c == of_class:
                out[bands[int(np.searchsorted(edges, np.hypot(*xy), side="right"))]][columns[-1] if d is None else columns[d]] += 1
    return out


def class_places(recordings: Sequence[Tuple[str, np.ndarray]], split_of: Mapping[str, str],
                 edges: Sequence[float] = RANGE_EDGES) -> Dict[str, Dict[str, object]]:
    """Per split, how many labels of one class it holds, in which places -- a recording and its segments,
    `drow_geometry_partition.place` -- and at what range, from each recording's `(stem, label ranges)` and the split
    each stem belongs to. A recording the partition leaves out is skipped. Places are listed largest first."""
    bands = _band_names(edges)
    out = {s: dict(labels=0, places={}, by_range=dict.fromkeys(bands, 0)) for s in SPLITS}
    for stem, ranges in recordings:
        split = split_of.get(stem)
        if split is None or not len(ranges):
            continue
        cell = out[split]
        cell["labels"] += len(ranges)
        cell["places"][place(stem)] = cell["places"].get(place(stem), 0) + len(ranges)
        for r in ranges:
            cell["by_range"][bands[int(np.searchsorted(edges, r, side="right"))]] += 1
    for cell in out.values():
        cell["places"] = dict(sorted(cell["places"].items(), key=lambda kv: -kv[1]))
    return out


def within_range_ap(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]], radius_m: float,
                    names: Sequence[str] = DROW_CLASSES) -> Dict[str, Dict[str, float]]:
    """Each class's `score_detections` with its labels **and** its detections past `radius_m` of the sensor removed
    (`restrict_to_range`'s second reading): how the class reads where it is seen at all, whatever share of a split's
    labels lies further out. A class with no label inside the range has no AP."""
    out: Dict[str, Dict[str, float]] = {}
    for c in range(len(labels[0])):
        per = restrict_to_range([(f[f[:, 0] == c][:, 1], f[f[:, 0] == c][:, 2:], np.asarray(lab[c], np.float64).reshape(-1, 2))
                                 for f, lab in zip(frames, labels, strict=True)], radius_m, detections=True)
        people = sum(len(g) for _, _, g in per)
        out[names[c]] = {k: float(v) for k, v in score_detections(per).items()} if people else dict(ap=math.nan, people=0)
    return out


def beam_mass(frames: Sequence[Tuple[np.ndarray, np.ndarray]], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray,
              radii: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Per label class, the mean over its objects of the mean per-beam probability `[background, class 0, ...]` on the
    beams whose endpoint lies within the class's label radius of the object, from frames `(ranges [N], probs [N, C])` of
    a softmax head; and how many objects had a beam to read. Background is what the class columns leave."""
    classes = len(radii)
    sums, objects = np.zeros((classes, classes + 1)), np.zeros(classes, dtype=np.int64)
    for (scan, probs), labs in zip(frames, labels, strict=True):
        ends = np.column_stack([scan * -np.sin(angles), scan * np.cos(angles)])
        mass = np.column_stack([np.clip(1.0 - probs.sum(axis=1), 0.0, 1.0), probs])
        for c, lab in enumerate(labs):
            for xy in np.asarray(lab, np.float64).reshape(-1, 2):
                on = np.linalg.norm(ends - xy, axis=1) < radii[c]
                if on.any():
                    sums[c] += mass[on].mean(axis=0)
                    objects[c] += 1
    with np.errstate(invalid="ignore"):
        return sums / objects[:, None], objects


def share_beside(labels: Sequence[Sequence[np.ndarray]], of_class: int, to_class: int, radii: Sequence[float]) -> Dict[float, float]:
    """The share of `of_class`'s labels with a label of `to_class` in the same frame within each radius; NaN if none."""
    nearest = []
    for labs in labels:
        a, b = (np.asarray(labs[k], np.float64).reshape(-1, 2) for k in (of_class, to_class))
        if len(a):
            nearest.append(np.linalg.norm(a[:, None] - b[None], axis=-1).min(axis=1) if len(b) else np.full(len(a), np.inf))
    nearest = np.concatenate(nearest) if nearest else np.zeros(0)
    return {r: float((nearest < r).mean()) if len(nearest) else math.nan for r in radii}


def val_thresholds(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]], radius: float = MATCH_RADIUS_M) -> List[float]:
    """Each class's peak-F1 threshold over frames of detections `(class, score, x, y)`; the scorer's operating threshold
    for a class with nothing detected or nothing labelled, which has no curve to read."""
    out = []
    for c in range(len(labels[0])):
        per = [(f[f[:, 0] == c][:, 1], f[f[:, 0] == c][:, 2:], np.asarray(lab[c], np.float64).reshape(-1, 2))
               for f, lab in zip(frames, labels, strict=True)]
        detected, labelled = sum(len(s) for s, _, _ in per), sum(len(g) for _, _, g in per)
        out.append(peak_f1_threshold(per, radius) if detected and labelled else OPERATING_THRESHOLD)
    return out


def table_text(counts: np.ndarray, names: Sequence[str]) -> str:
    """The confusion counts as an ASCII table, each label row with its shares of that class's labels."""
    corner = "label \\ detection"
    lines = [f"{corner:<18}" + "".join(f"{c:>14}" for c in [*names, "nothing"])]
    for i, name in enumerate([*names, "no label"]):
        row = counts[i]
        if i < len(names):
            cells = [f"{int(v)} ({v / row.sum():.0%})" if row.sum() else str(int(v)) for v in row]
        else:
            cells = [str(int(v)) for v in row[:-1]] + ["--"]
        lines.append(f"{name:<18}" + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


def write_places(spec, args) -> int:
    """`--places`: every DROW recording's `--of-class` labels, read from the official files, grouped by the split
    `--frog-mode` gives each recording."""
    if spec.name != "drow":
        raise SystemExit("--places reads DROW's recordings and partitions")
    field = ("det_wp", *spec.other_detections)[list(spec.classes).index(args.of_class)]
    recordings, official = [], {}
    for split in SPLITS:
        ds = spec.load(split, None, "official")
        for r, f in enumerate(ds.filenames):
            stem = Path(f).name
            official[stem] = split
            recordings.append((stem, np.array([float(obj[0]) for frame in getattr(ds, field)[r] for obj in frame], np.float64)))
        del ds
    split_of = official if args.frog_mode == "official" else {s: k for k, stems in DROW_PARTITIONS[args.frog_mode].items() for s in stems}
    out = class_places(recordings, split_of, args.range_edges)
    for split, cell in out.items():
        shares = ", ".join(f"{b} {n / max(cell['labels'], 1):.1%}" for b, n in cell["by_range"].items())
        print(f"{args.frog_mode} {split}: {cell['labels']} {args.of_class} labels in {len(cell['places'])} places ({shares}): "
              + ", ".join(f"{p} {n}" for p, n in cell["places"].items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(partition=args.frog_mode, of_class=args.of_class, splits=out), indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, help="a multi-class softmax stage 2")
    ap.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--frog-mode", choices=PARTITIONS, default="official", help="the partition read -- the annotations, not a densified one")
    ap.add_argument("--beam-stride", type=int, default=1)
    ap.add_argument("--decode", type=float, nargs="+", metavar="R",
                    help="each class's merge radius, as the per-class AP was read (DROW: 0.5 1.0 1.2)")
    ap.add_argument("--places", action="store_true",
                    help="no network: where --of-class's labels lie on each split of DROW's --frog-mode -- in which places "
                         "and at what range")
    ap.add_argument("--of-class", default="walker", help="the class read by range and for double labels")
    ap.add_argument("--range-edges", type=float, nargs="+", default=list(RANGE_EDGES))
    ap.add_argument("--within-m", type=float, nargs="*", default=[4.0, 7.0],
                    help="also read each class's AP with labels and detections past each range removed")
    ap.add_argument("--batch", type=int, default=EVAL_BATCH)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    spec = dataset_spec(args)
    if args.places:
        return write_places(spec, args)
    if args.stage2 is None or args.decode is None:
        raise SystemExit("--stage2 and --decode are needed unless --places")
    device, _ = detect_device()
    angles = spec.angles()
    net = calibration_network(torch.load(args.stage2, map_location="cpu", weights_only=False), angles).to(device).eval()
    if net.head_kind != "multiclass" or net.class_norm != "softmax":
        raise SystemExit("class_confusion.py reads a multi-class softmax stage 2: background is what its class columns leave")
    names = list(spec.classes)[:net.classes]
    of_class = names.index(args.of_class)
    person = 0
    settings = DecodeSettings(tuple(args.decode), 0.0)

    def read(name: str):
        split = load_frames(name, args.frog_mode, spec)
        positions = np.arange(len(split.annotated))
        inputs = decoded_inputs(net, split, positions, device, args.batch)
        labels = [object_labels(split, a)[:len(names)] for a in positions]
        rows = [joint_decode(scan, angles, probs, votes, settings) for scan, probs, votes in inputs]
        print(f"{name}: {len(rows)} annotated frames, {sum(len(lab[of_class]) for lab in labels)} {args.of_class} labels", flush=True)
        return inputs, labels, rows

    _, val_labels, val_rows = read("val")
    thresholds = {"operating": [OPERATING_THRESHOLD] * len(names), "val_peak_f1": val_thresholds(val_rows, val_labels)}
    beside_val = share_beside(val_labels, of_class, person, BESIDE_RADII)
    # Val is read as a second held-out set too: a partition that moves a recording from test to val lets the same
    # walkers be read by a model that never trained on them, from the other side.
    val_ap = {names[c]: float(r["ap"]) for c, r in score_classes(val_rows, val_labels).items()}
    val_within = {f"{r:g}": within_range_ap(val_rows, val_labels, r, names) for r in args.within_m}
    print("val AP: " + ", ".join(f"{n} {ap:.2%}" for n, ap in val_ap.items()), flush=True)
    for r, per in val_within.items():
        print(f"val AP within {r} m (labels and detections): " + ", ".join(f"{n} {v['ap']:.2%} on {int(v['people'])}" for n, v in per.items()), flush=True)
    del val_labels, val_rows
    inputs, labels, rows = read("test")

    check = {names[c]: float(r["ap"]) for c, r in score_classes(rows, labels).items()}
    print("test AP, recomputed: " + ", ".join(f"{n} {ap:.2%}" for n, ap in check.items()), flush=True)
    results: Dict[str, object] = dict(stage2=str(args.stage2), dataset=spec.name, partition=args.frog_mode, classes=names,
                                      settings=settings.tag, match_radius_m=MATCH_RADIUS_M, test_ap=check, thresholds=thresholds,
                                      val_ap=val_ap, val_within_m=val_within)
    results["within_m"] = {f"{r:g}": within_range_ap(rows, labels, r, names) for r in args.within_m}
    for r, per in results["within_m"].items():
        print(f"test AP within {r} m (labels and detections): " + ", ".join(f"{n} {v['ap']:.2%} on {int(v['people'])}" for n, v in per.items()), flush=True)
    tables = {}
    for key, t in thresholds.items():
        counts, scores = confusion(rows, labels, t)
        tables[key] = dict(counts=counts.tolist(),
                           median_score={f"{'no label' if i == len(names) else names[i]} -> {names[j]}": float(np.median(s))
                                         for (i, j), s in sorted(scores.items())},
                           by_range=outcomes_by_range(rows, labels, t, of_class, args.range_edges, names))
        print(f"\ntest at {key} thresholds (" + ", ".join(f"{n} {v:.2f}" for n, v in zip(names, t, strict=True)) + ")", flush=True)
        print(table_text(counts, names), flush=True)
        print(f"{args.of_class} labels by range: " + "; ".join(f"{band} {dict(v)}" for band, v in tables[key]["by_range"].items()), flush=True)
    results["tables"] = tables

    mass, objects = beam_mass([(scan, probs) for scan, probs, _ in inputs], labels, angles, spec.label_radii_m[:len(names)])
    results["beam_mass"] = {names[c]: dict(objects=int(objects[c]), **{col: float(v) for col, v in zip(["background", *names], mass[c], strict=True)})
                            for c in range(len(names))}
    print("\nmean probability on a labelled object's beams (background is what the softmax leaves)", flush=True)
    for c, name in enumerate(names):
        print(f"  {name:<11} ({objects[c]} objects): " + ", ".join(f"{col} {v:.3f}" for col, v in zip(["background", *names], mass[c], strict=True)), flush=True)

    beside_test = share_beside(labels, of_class, person, BESIDE_RADII)
    results["beside_person"] = dict(val={f"{r:g}": v for r, v in beside_val.items()}, test={f"{r:g}": v for r, v in beside_test.items()})
    print(f"\n{args.of_class} labels with a person label within r: val " + ", ".join(f"{r:g} m {v:.1%}" for r, v in beside_val.items())
          + "; test " + ", ".join(f"{r:g} m {v:.1%}" for r, v in beside_test.items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
