#!/usr/bin/env python3
"""Where one class's labels go and where its detections land: a stage 2's detection confusion table, both ways
(decided 2026-12-04).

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
and detections past it removed), so a gap that is really a range shift shows as one. The default cuts are 2, 4 and 7 m:
the walker is read within 2 m on every split and fades past it (2026-12-07), so a 4 m cut alone mixes the two.

And by the view each walker gives of its user (`view_of`), recording by recording, on val and test, at all ranges and
inside each cut: an aid is pushed ahead of its user, so where its label lies against its user's along the sensor's ray
says whether the sensor sees the user from behind, from the side or from the front. A view that decided the class
would show as one view found and the others missed in every recording; a recording that decided it, as every view
of one recording found and every view of another missed.

    python class_confusion.py --stage2 ../checkpoints_three_horizon/<run>/step2_calibration.val_chosen.pth --dataset drow \\
        --frog-mode balanced --decode 0.5 1.0 1.2 --out ../results/class_confusion_<run>.json

Each class's objects are also read band by band of range (`objects_by_range`): how many beams its label radius takes
in on each -- the beams its targets train -- the share with two or fewer, and what the softmax puts on them. With
`--train` the training split is read the same way, with its AP within each cut and where its labels go by range, so a
class that fades with range on test shows whether stage 2 fit it there in training at all (2026-12-07).

Val is read as a second held-out set as well, since a partition that moves a recording between val and test lets two
models read the same labels without either having trained on them. And with no network, `--places` reads where one
class's labels lie on each split of a DROW partition -- how many places hold them, at what range, and, for a class
other than the person, the views they give of their users:

    python class_confusion.py --dataset drow --frog-mode balanced --places --out ../results/walker_places_balanced.json

And with no network on any dataset, `--ranges` counts every class's labels on each split band by band of range -- the
condition the range paste (`step2 --paste`) is keyed to, a class with few training labels at range (2026-12-10):

    python class_confusion.py --dataset jrdb --ranges --range-edges 2 4 7 10 --out ../results/label_ranges_jrdb.json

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
from takheliped.utils.drow_utils import project_cartesian_from_polar  # noqa: E402
from train_takheliped import (DATASETS, DEFAULT_DATASET, EVAL_BATCH, MATCH_RADIUS_M, OPERATING_THRESHOLD, PARTITIONS, SPLITS,  # noqa: E402
                              DecodeSettings, _gated_assignment, calibration_network, dataset_spec, detect_device,
                              frames_from_dataset, joint_decode, peak_f1_threshold, restrict_to_range, score_classes,
                              score_detections)

DROW_CLASSES = ("pedestrian", "wheelchair", "walker")
BESIDE_RADII = (0.3, 0.5, 0.8, 1.0)
RANGE_EDGES = (2.0, 4.0, 7.0)
#: Which side of its user a walking aid shows the sensor (`view_of`); "alone" is an aid with no person label near.
VIEWS = ("from behind", "from the side", "from the front", "alone")
#: A person label this close to an aid is its user: DROW's double label holds at 0.8 m (`memory/dataset-properties.md`).
USER_M = 0.8
#: Along the ray through the user, an aid farther than this beyond or before them is ahead of them seen from behind or
#: from the front; anything between is beside them.
SIDE_M = 0.2
#: An object whose label radius takes in this many beams or fewer is one the network barely sees.
FEW_BEAMS = 2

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


def view_of(aid: np.ndarray, people: np.ndarray, user_m: float = USER_M, side_m: float = SIDE_M) -> str:
    """Which side of its user the sensor sees, for a walking aid at `aid` among one frame's person labels, all xy with
    the sensor at the origin. An aid is pushed ahead of its user, so one lying more than `side_m` beyond its user along
    the ray through the user shows the user from behind, one as far before them from the front, and one between from
    the side. The user is the nearest person label; with none within `user_m` the aid is "alone"."""
    people = np.asarray(people, np.float64).reshape(-1, 2)
    gap = np.linalg.norm(people - aid, axis=1)
    if not len(people) or gap.min() >= user_m:
        return VIEWS[3]
    user = people[int(np.argmin(gap))]
    along = float((aid - user) @ user / np.linalg.norm(user))
    return VIEWS[0] if along > side_m else VIEWS[2] if along < -side_m else VIEWS[1]


def outcomes_by_view(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]], thresholds: Sequence[float],
                     of_class: int, recordings: Sequence[str], person: int = 0, within_m: float = math.inf,
                     names: Sequence[str] = DROW_CLASSES, radius: float = MATCH_RADIUS_M) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Where `of_class`'s labels go by the view each gives of its user (`view_of`), recording by recording -- one name
    per frame in `recordings` -- and over all of them ("all"): per view, how many each detection class took and how many
    nothing did. Labels past `within_m` from the sensor are left out, so a view is not read through its range."""
    columns = [*names[:len(thresholds)], "nothing"]
    out: Dict[str, Dict[str, Dict[str, int]]] = {}
    for rows, labs, recording in zip(frames, labels, recordings, strict=True):
        for c, d, _, xy in _pairs(rows, labs, thresholds, radius):
            if c != of_class or np.hypot(*xy) > within_m:
                continue
            view, column = view_of(xy, labs[person]), columns[-1] if d is None else columns[d]
            for key in ("all", recording):
                out.setdefault(key, {v: dict.fromkeys(columns, 0) for v in VIEWS})[view][column] += 1
    return out


def frame_recordings(split, names: Sequence[str]) -> List[str]:
    """Each annotated frame's recording, named from `names` in the split's order through the first frame of its
    recording (`FrameSplit.start`)."""
    firsts = np.unique(split.start)
    return [names[int(np.searchsorted(firsts, split.start[a]))] for a in split.annotated]


def class_places(recordings: Sequence[Tuple[str, np.ndarray]], split_of: Mapping[str, str],
                 edges: Sequence[float] = RANGE_EDGES, views: Optional[Mapping[str, Sequence[str]]] = None) -> Dict[str, Dict[str, object]]:
    """Per split, how many labels of one class it holds, in which places -- a recording and its segments,
    `drow_geometry_partition.place` -- and at what range, from each recording's `(stem, label ranges)` and the split
    each stem belongs to. A recording the partition leaves out is skipped. Places are listed largest first. With
    `views`, each stem's labels' views (`view_of`) in the same order, the split's and each place's views are counted."""
    bands = _band_names(edges)
    out = {s: dict(labels=0, places={}, by_range=dict.fromkeys(bands, 0)) for s in SPLITS}
    if views is not None:
        for cell in out.values():
            cell.update(by_view=dict.fromkeys(VIEWS, 0), views_by_place={})
    for stem, ranges in recordings:
        split = split_of.get(stem)
        if split is None or not len(ranges):
            continue
        cell = out[split]
        cell["labels"] += len(ranges)
        cell["places"][place(stem)] = cell["places"].get(place(stem), 0) + len(ranges)
        for r in ranges:
            cell["by_range"][bands[int(np.searchsorted(edges, r, side="right"))]] += 1
        if views is not None:
            here = cell["views_by_place"].setdefault(place(stem), dict.fromkeys(VIEWS, 0))
            for v in views.get(stem, ()):
                cell["by_view"][v] += 1
                here[v] += 1
    for cell in out.values():
        cell["places"] = dict(sorted(cell["places"].items(), key=lambda kv: -kv[1]))
    return out


def labels_by_range(frames: Sequence[Sequence[np.ndarray]], names: Sequence[str],
                    edges: Sequence[float] = RANGE_EDGES) -> Dict[str, Dict[str, int]]:
    """Each class's labels band by band of range, from each annotated frame's labels as (range, bearing), one array per
    class in `names` order. A label on an edge counts in the band above, as `class_places` counts."""
    bands = _band_names(edges)
    out = {name: dict.fromkeys(bands, 0) for name in names}
    for frame in frames:
        for name, polar in zip(names, frame):
            for r in np.asarray(polar, np.float64).reshape(-1, 2)[:, 0]:
                out[name][bands[int(np.searchsorted(edges, r, side="right"))]] += 1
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


def objects_by_range(frames: Sequence[Tuple[np.ndarray, np.ndarray]], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray,
                     radii: Sequence[float], edges: Sequence[float] = RANGE_EDGES,
                     names: Sequence[str] = DROW_CLASSES) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Per label class and range band, from frames `(ranges [N], probs [N, C])` of a softmax head: how many objects,
    how many beams end within the class's label radius of each -- the beams its targets train, none counted for an
    object no beam reaches -- the share with `FEW_BEAMS` or fewer, and `beam_mass` band by band over the objects with a
    beam. A class that fades with range then shows whether it runs short of beams or is misread on the beams it has."""
    bands, columns = _band_names(edges), ["background", *names[:len(radii)]]
    beams = {(c, b): [] for c in range(len(radii)) for b in bands}
    masses = {(c, b): [] for c in range(len(radii)) for b in bands}
    for (scan, probs), labs in zip(frames, labels, strict=True):
        ends = np.column_stack([scan * -np.sin(angles), scan * np.cos(angles)])
        mass = np.column_stack([np.clip(1.0 - probs.sum(axis=1), 0.0, 1.0), probs])
        for c, lab in enumerate(labs[:len(radii)]):
            for xy in np.asarray(lab, np.float64).reshape(-1, 2):
                band = bands[int(np.searchsorted(edges, np.hypot(*xy), side="right"))]
                on = np.linalg.norm(ends - xy, axis=1) < radii[c]
                beams[(c, band)].append(int(on.sum()))
                if on.any():
                    masses[(c, band)].append(mass[on].mean(axis=0))
    out: Dict[str, Dict[str, Dict[str, object]]] = {}
    for c in range(len(radii)):
        out[names[c]] = {}
        for band in bands:
            n, m = np.asarray(beams[(c, band)], np.float64), np.asarray(masses[(c, band)], np.float64).reshape(-1, len(columns))
            out[names[c]][band] = dict(objects=len(n), beams=float(n.mean()) if len(n) else math.nan,
                                       few_beams=float((n <= FEW_BEAMS).mean()) if len(n) else math.nan,
                                       mass={col: float(v) for col, v in zip(columns, m.mean(axis=0))} if len(m) else dict.fromkeys(columns, math.nan))
    return out


def objects_text(by_range: Mapping[str, Mapping[str, Mapping[str, object]]]) -> str:
    """Each class's objects band by band: beams on each, the share with few, and the softmax on those beams."""
    lines = []
    for name, bands in by_range.items():
        for band, v in bands.items():
            if v["objects"]:
                lines.append(f"  {name:<11} {band:<5} {v['objects']:>5} objects, {v['beams']:5.1f} beams each, {v['few_beams']:4.0%} with <= {FEW_BEAMS}; "
                             + ", ".join(f"{col} {p:.3f}" for col, p in v["mass"].items()))
    return "\n".join(lines)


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


def _xy(polar) -> np.ndarray:
    """Labels as (range, bearing) to the detection frame's xy, as `frames_from_dataset` places them."""
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack(project_cartesian_from_polar(polar[:, 0], polar[:, 1]), axis=1)


def _view_shares(counts: Mapping[str, int]) -> str:
    total = max(sum(counts.values()), 1)
    return ", ".join(f"{v} {counts[v]} ({counts[v] / total:.0%})" for v in VIEWS)


def view_text(by_view: Mapping[str, Mapping[str, Mapping[str, int]]], of_class: str) -> str:
    """Per recording ("all" first) and view: how many labels, and the share each detection class and nothing took."""
    lines = []
    for recording in sorted(by_view, key=lambda k: (k != "all", k)):
        for view, cols in by_view[recording].items():
            n = sum(cols.values())
            if n:
                lines.append(f"  {recording:<32} {view:<15} {n:>4}: " + ", ".join(f"{c} {v / n:.0%}" for c, v in cols.items()))
    return f"{of_class} labels by the view they give of their user\n" + "\n".join(lines)


def write_places(spec, args) -> int:
    """`--places`: every DROW recording's `--of-class` labels, read from the official files, grouped by the split
    `--frog-mode` gives each recording."""
    if spec.name != "drow":
        raise SystemExit("--places reads DROW's recordings and partitions")
    field = ("det_wp", *spec.other_detections)[list(spec.classes).index(args.of_class)]
    # A person's view of their own user would be themselves: views are read for the other classes alone.
    recordings, official, views = [], {}, None if field == "det_wp" else {}
    for split in SPLITS:
        ds = spec.load(split, None, "official")
        for r, f in enumerate(ds.filenames):
            stem = Path(f).name
            official[stem] = split
            recordings.append((stem, np.array([float(obj[0]) for frame in getattr(ds, field)[r] for obj in frame], np.float64)))
            if views is not None:
                views[stem] = [view_of(_xy(obj)[0], _xy(ds.det_wp[r][d])) for d, frame in enumerate(getattr(ds, field)[r]) for obj in frame]
        del ds
    split_of = official if args.frog_mode == "official" else {s: k for k, stems in DROW_PARTITIONS[args.frog_mode].items() for s in stems}
    out = class_places(recordings, split_of, args.range_edges, views)
    for split, cell in out.items():
        shares = ", ".join(f"{b} {n / max(cell['labels'], 1):.1%}" for b, n in cell["by_range"].items())
        print(f"{args.frog_mode} {split}: {cell['labels']} {args.of_class} labels in {len(cell['places'])} places ({shares}): "
              + ", ".join(f"{p} {n}" for p, n in cell["places"].items()), flush=True)
        if views is not None:
            print(f"  views: {_view_shares(cell['by_view'])}; by place: "
                  + "; ".join(f"{p} {_view_shares(v)}" for p, v in cell["views_by_place"].items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(partition=args.frog_mode, of_class=args.of_class, splits=out), indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


def write_ranges(spec, args) -> int:
    """`--ranges`: every class's labels on each split of `--frog-mode`, band by band of range, with no network."""
    out = {}
    for name in SPLITS:
        split = frames_from_dataset(spec.load(name, None, args.frog_mode), spec)
        out[name] = labels_by_range([(people, *others) for people, others in zip(split.people_polar, split.other_by_class)],
                                    spec.classes, args.range_edges)
        del split
        for cls, bands in out[name].items():
            total = sum(bands.values())
            print(f"{spec.name} {args.frog_mode} {name} {cls}: {total} labels; "
                  + ", ".join(f"{b} m {n} ({n / max(total, 1):.1%})" for b, n in bands.items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(dataset=spec.name, partition=args.frog_mode, range_edges=list(args.range_edges), splits=out),
                                   indent=1), encoding="utf-8")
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
    ap.add_argument("--train", action="store_true",
                    help="also read the training split: where its labels go by range, its AP within each cut, and each "
                         "class's beams and softmax by range -- whether stage 2 fits a class where it fades on test")
    ap.add_argument("--places", action="store_true",
                    help="no network: where --of-class's labels lie on each split of DROW's --frog-mode -- in which places "
                         "and at what range")
    ap.add_argument("--ranges", action="store_true",
                    help="no network: every class's labels on each split of any dataset, band by band of --range-edges")
    ap.add_argument("--of-class", default="walker", help="the class read by range and for double labels")
    ap.add_argument("--range-edges", type=float, nargs="+", default=list(RANGE_EDGES))
    ap.add_argument("--within-m", type=float, nargs="*", default=[2.0, 4.0, 7.0],
                    help="also read each class's AP with labels and detections past each range removed")
    ap.add_argument("--batch", type=int, default=EVAL_BATCH)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    spec = dataset_spec(args)
    if args.places:
        return write_places(spec, args)
    if args.ranges:
        return write_ranges(spec, args)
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
        ds = spec.load(name, None, args.frog_mode)
        recordings = [Path(f).name for f in ds.filenames] if hasattr(ds, "filenames") else [f"recording {r}" for r in range(len(ds.scans))]
        split = frames_from_dataset(ds, spec)
        del ds
        positions = np.arange(len(split.annotated))
        inputs = decoded_inputs(net, split, positions, device, args.batch)
        labels = [object_labels(split, a)[:len(names)] for a in positions]
        rows = [joint_decode(scan, angles, probs, votes, settings) for scan, probs, votes in inputs]
        print(f"{name}: {len(rows)} annotated frames, {sum(len(lab[of_class]) for lab in labels)} {args.of_class} labels", flush=True)
        return inputs, labels, rows, frame_recordings(split, recordings)

    def by_view(rows, labels, recordings, t) -> Dict[str, object]:
        return {"all ranges": outcomes_by_view(rows, labels, t, of_class, recordings, person, names=names),
                **{f"within {r:g} m": outcomes_by_view(rows, labels, t, of_class, recordings, person, r, names) for r in args.within_m}}

    _, val_labels, val_rows, val_recordings = read("val")
    thresholds = {"operating": [OPERATING_THRESHOLD] * len(names), "val_peak_f1": val_thresholds(val_rows, val_labels)}
    # Which side of its user a walker shows the sensor, read on val as on test: the two hold different recordings.
    val_views = by_view(val_rows, val_labels, val_recordings, thresholds["operating"])
    for key, v in val_views.items():
        print(f"\nval at operating thresholds, {key}: {view_text(v, args.of_class)}", flush=True)
    beside_val = share_beside(val_labels, of_class, person, BESIDE_RADII)
    # Val is read as a second held-out set too: a partition that moves a recording from test to val lets the same
    # walkers be read by a model that never trained on them, from the other side.
    val_ap = {names[c]: float(r["ap"]) for c, r in score_classes(val_rows, val_labels).items()}
    val_within = {f"{r:g}": within_range_ap(val_rows, val_labels, r, names) for r in args.within_m}
    print("val AP: " + ", ".join(f"{n} {ap:.2%}" for n, ap in val_ap.items()), flush=True)
    for r, per in val_within.items():
        print(f"val AP within {r} m (labels and detections): " + ", ".join(f"{n} {v['ap']:.2%} on {int(v['people'])}" for n, v in per.items()), flush=True)
    del val_labels, val_rows
    inputs, labels, rows, recordings = read("test")

    check = {names[c]: float(r["ap"]) for c, r in score_classes(rows, labels).items()}
    print("test AP, recomputed: " + ", ".join(f"{n} {ap:.2%}" for n, ap in check.items()), flush=True)
    results: Dict[str, object] = dict(stage2=str(args.stage2), dataset=spec.name, partition=args.frog_mode, classes=names,
                                      settings=settings.tag, match_radius_m=MATCH_RADIUS_M, test_ap=check, thresholds=thresholds,
                                      val_ap=val_ap, val_within_m=val_within, val_by_view=val_views)
    results["within_m"] = {f"{r:g}": within_range_ap(rows, labels, r, names) for r in args.within_m}
    for r, per in results["within_m"].items():
        print(f"test AP within {r} m (labels and detections): " + ", ".join(f"{n} {v['ap']:.2%} on {int(v['people'])}" for n, v in per.items()), flush=True)
    tables = {}
    for key, t in thresholds.items():
        counts, scores = confusion(rows, labels, t)
        tables[key] = dict(counts=counts.tolist(),
                           median_score={f"{'no label' if i == len(names) else names[i]} -> {names[j]}": float(np.median(s))
                                         for (i, j), s in sorted(scores.items())},
                           by_range=outcomes_by_range(rows, labels, t, of_class, args.range_edges, names),
                           by_view=by_view(rows, labels, recordings, t))
        print(f"\ntest at {key} thresholds (" + ", ".join(f"{n} {v:.2f}" for n, v in zip(names, t, strict=True)) + ")", flush=True)
        print(table_text(counts, names), flush=True)
        print(f"{args.of_class} labels by range: " + "; ".join(f"{band} {dict(v)}" for band, v in tables[key]["by_range"].items()), flush=True)
        for span, v in tables[key]["by_view"].items():
            print(f"{span}: {view_text(v, args.of_class)}", flush=True)
    results["tables"] = tables

    results["objects_by_range"] = objects_by_range([(scan, probs) for scan, probs, _ in inputs], labels, angles,
                                                   spec.label_radii_m[:len(names)], args.range_edges, names)
    print("\ntest objects by range: beams within each class's label radius, and the softmax on them\n"
          + objects_text(results["objects_by_range"]), flush=True)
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
    if args.train:
        # The training split, read last so test's frames are gone first: does stage 2 fit what it loses on test?
        del inputs, labels, rows
        inputs, labels, rows, _ = read("train")
        operating = thresholds["operating"]
        results["train"] = dict(ap={names[c]: float(r["ap"]) for c, r in score_classes(rows, labels).items()},
                                within_m={f"{r:g}": within_range_ap(rows, labels, r, names) for r in args.within_m},
                                by_range=outcomes_by_range(rows, labels, operating, of_class, args.range_edges, names),
                                objects_by_range=objects_by_range([(scan, probs) for scan, probs, _ in inputs], labels, angles,
                                                                  spec.label_radii_m[:len(names)], args.range_edges, names))
        print("\ntrain AP: " + ", ".join(f"{n} {ap:.2%}" for n, ap in results["train"]["ap"].items()), flush=True)
        for r, per in results["train"]["within_m"].items():
            print(f"train AP within {r} m: " + ", ".join(f"{n} {v['ap']:.2%} on {int(v['people'])}" for n, v in per.items()), flush=True)
        print(f"train {args.of_class} labels by range at operating thresholds: "
              + "; ".join(f"{band} {dict(v)}" for band, v in results["train"]["by_range"].items()), flush=True)
        print("train objects by range\n" + objects_text(results["train"]["objects_by_range"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
