#!/usr/bin/env python3
"""How much of a JRDB false-positive count is people the visibility rule drops.

DR-SPAAM's JRDB protocol, which every JRDB number here follows, keeps a label as ground truth only if the laser sees it
-- more than five returns within 0.4 m of its centre -- and drops the rest before matching, so a detection on a dropped
label is a false positive. On the test recordings the laser sees 7.53 labels per frame of the 20.8 labelled within 25 m.
This scores the same detections three ways at each association radius:

  drspaam         the published protocol: the seen labels are the ground truth, everything else is a false positive
  hidden_ignored  a detection the assignment gives to an unseen label counts neither way
  every_label     every label within 25 m is ground truth, seen or not

and sorts the false positives at an operating point by what they sit on: an unseen label with one to five returns
("glimpsed"), an unseen label with none ("empty"), within `--beside-m` of a person without being their match, or no one.
The assignment is the scorer's own -- Hungarian, inside the radius -- with the seen labels covered first. Last, DR-SPAAM's
AP is split at `--near-m` of the sensor, labels and detections both cut, which prices the detections near the robot.

    python utils/jrdb_visibility.py --stage2 checkpoints_three_horizon/jrdb_stage2_s0/step2_calibration.best.pth \
        --memory checkpoints_three_horizon/jrdb_stage3_s0/step3a_object_memory.best.pth
    python utils/jrdb_visibility.py --cutout checkpoints_jrdb/drow_t1_drspaam_jrdb.pth

Each side is merged into `--out`, so a detector scored later joins the ones already there.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

UTILS = Path(__file__).resolve().parent
REPO = UTILS.parent
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from train import _safe_auc  # noqa: E402

from takheliped.datasets.jrdb_dataset import returns_near  # noqa: E402
from takheliped.utils.drow_utils import _prec_rec_2d, project_cartesian_from_polar  # noqa: E402

RADII_M = (0.5, 0.3)
OPERATING_THRESHOLD = 0.3       # the scorer's own fixed operating point, the one the 22.8 per frame was read at
BESIDE_M = 1.0                  # an unmatched detection this near a label is a duplicate or a displaced vote
NO_ONE_BANDS_M = (5.0, 10.0)    # where the detections on no one are: under 5 m, 5-10 m, past 10 m
NEAR_M = 1.5                    # the range split: static structure beside a parked robot draws false positives under it

Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _xy(a) -> np.ndarray:
    return np.asarray(a, np.float64).reshape(-1, 2)


def assign(det_xy, seen_xy, hidden_xy, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per detection: whether a seen label takes it, and which unseen label does (-1 for none).

    One Hungarian assignment over both label sets, inside `radius` as `_prec_rec_2d` reads it (`d <= radius`), weighted so
    it covers as many seen labels as possible first and then as many unseen ones: a seen label is worth more than every
    unseen label together."""
    det_xy, seen_xy, hidden_xy = _xy(det_xy), _xy(seen_xy), _xy(hidden_xy)
    to_seen, to_hidden = np.zeros(len(det_xy), bool), np.full(len(det_xy), -1)
    labels = np.concatenate([seen_xy, hidden_xy])
    if not len(det_xy) or not len(labels):
        return to_seen, to_hidden
    reach = cdist(labels, det_xy) <= radius
    worth = np.where(np.arange(len(labels)) < len(seen_xy), len(hidden_xy) + 1, 1)[:, None]
    rows, cols = linear_sum_assignment(-(reach * worth))
    hit = reach[rows, cols]
    rows, cols = rows[hit], cols[hit]
    seen = rows < len(seen_xy)
    to_seen[cols[seen]] = True
    to_hidden[cols[~seen]] = rows[~seen] - len(seen_xy)
    return to_seen, to_hidden


def _flat(frames: Sequence[Frame]):
    scores = np.concatenate([np.asarray(s, np.float64).reshape(-1) for s, _, _ in frames])
    xy = np.concatenate([_xy(d) for _, d, _ in frames])
    index = np.concatenate([np.full(len(np.asarray(s).reshape(-1)), f) for f, (s, _, _) in enumerate(frames)])
    return scores, xy, index


def _ap(frames: Sequence[Frame], labels: Sequence[np.ndarray], radius: float) -> float:
    """`score_detections`' AP: `_prec_rec_2d`, then the trapezoid."""
    scores, xy, index = _flat(frames)
    gt = [_xy(g) for g in labels]
    gt_f = np.concatenate([np.full(len(g), f) for f, g in enumerate(gt)])
    recs, precs, _ = _prec_rec_2d(scores.astype(np.float32), xy.astype(np.float32), index, np.concatenate(gt).astype(np.float32),
                                  gt_f, np.full(len(gt_f), radius, np.float32))
    return _safe_auc(np.asarray(recs), np.asarray(precs))


def _ap_ignoring(frames: Sequence[Frame], hidden: Sequence[np.ndarray], radius: float) -> float:
    """`_prec_rec_2d`'s incremental curve, with every frame's unseen labels free to absorb a detection uncounted."""
    scores, xy, index = _flat(frames)
    seen = [_xy(g) for _, _, g in frames]
    n_seen = sum(len(g) for g in seen)
    tp, fp = np.zeros(len(frames), np.int64), np.zeros(len(frames), np.int64)
    accepted: Dict[int, List[int]] = defaultdict(list)
    recs, precs = np.full(len(scores), np.nan), np.full(len(scores), np.nan)
    for i, idx in enumerate(reversed(np.argsort(scores, kind="mergesort"))):
        f = int(index[idx])
        accepted[f].append(idx)
        to_seen, to_hidden = assign(xy[accepted[f]], seen[f], hidden[f], radius)
        tp[f] = int(to_seen.sum())
        fp[f] = len(accepted[f]) - tp[f] - int((to_hidden >= 0).sum())
        t, p = tp.sum(), fp.sum()
        precs[i] = t / (t + p) if t + p else np.nan
        recs[i] = t / n_seen if n_seen else np.nan
    return _safe_auc(recs, precs)


def regimes(frames: Sequence[Frame], hidden: Sequence[np.ndarray], radius: float) -> Dict[str, float]:
    """AP at `radius` three ways: DR-SPAAM's, with the unseen labels ignored, and with every label as ground truth."""
    return dict(drspaam=_ap(frames, [g for _, _, g in frames], radius),
                hidden_ignored=_ap_ignoring(frames, hidden, radius),
                every_label=_ap(frames, [np.concatenate([_xy(g), _xy(h)]) for (_, _, g), h in zip(frames, hidden)], radius))


def peak_f1_threshold(frames: Sequence[Frame], radius: float) -> float:
    """The score threshold at DR-SPAAM's peak F1, on its own protocol."""
    scores, xy, index = _flat(frames)
    gt = [_xy(g) for _, _, g in frames]
    gt_f = np.concatenate([np.full(len(g), f) for f, g in enumerate(gt)])
    recs, precs, threshs = (np.asarray(a, np.float64) for a in _prec_rec_2d(
        scores.astype(np.float32), xy.astype(np.float32), index, np.concatenate(gt).astype(np.float32), gt_f,
        np.full(len(gt_f), radius, np.float32)))
    f1 = np.where(recs + precs > 0, 2 * recs * precs / np.where(recs + precs > 0, recs + precs, 1.0), 0.0)
    return float(threshs[int(np.nanargmax(f1))])


def false_positive_sources(frames: Sequence[Frame], hidden: Sequence[np.ndarray], hidden_returns: Sequence[np.ndarray],
                           radius: float, threshold: float, beside_m: float = BESIDE_M) -> Dict[str, float]:
    """Per frame, at detections scoring `threshold` or more: true positives, and each false positive in one place --
    on a glimpsed unseen label, on an empty one, beside a person, or on no one -- plus how many unseen labels there are
    and the share a detection lands on. Every false positive here is one under DR-SPAAM's protocol, because the seen
    labels are covered first and so the true-positive count is that protocol's."""
    count: Dict[str, float] = defaultdict(float)
    for (scores, det, seen), unseen, returns in zip(frames, hidden, hidden_returns):
        det, seen, unseen = _xy(det)[np.asarray(scores).reshape(-1) >= threshold], _xy(seen), _xy(unseen)
        returns = np.asarray(returns).reshape(-1)
        to_seen, to_hidden = assign(det, seen, unseen, radius)
        on_hidden = to_hidden >= 0
        glimpsed = on_hidden & (returns[np.maximum(to_hidden, 0)] > 0 if len(returns) else np.zeros(len(det), bool))
        rest = ~to_seen & ~on_hidden
        labels = np.concatenate([seen, unseen])
        near = cdist(det[rest], labels).min(1) <= beside_m if len(labels) and rest.any() else np.zeros(int(rest.sum()), bool)
        far = np.linalg.norm(det[rest][~near], axis=1)
        found = np.unique(to_hidden[on_hidden])
        count["true_positive"] += to_seen.sum()
        count["false_positive"] += (~to_seen).sum()
        count["on_a_glimpsed_label"] += glimpsed.sum()
        count["on_an_empty_label"] += (on_hidden & ~glimpsed).sum()
        count["beside_a_person"] += near.sum()
        count["on_no_one"] += (~near).sum()
        for name, lo, hi in zip(("under", "between", "past"), (0.0, *NO_ONE_BANDS_M), (*NO_ONE_BANDS_M, np.inf)):
            count[f"on_no_one_{name}"] += ((far >= lo) & (far < hi)).sum()
        count["glimpsed_labels"] += (returns > 0).sum()
        count["empty_labels"] += (returns == 0).sum()
        count["glimpsed_found"] += (returns[found] > 0).sum() if len(found) else 0
        count["empty_found"] += (returns[found] == 0).sum() if len(found) else 0
    n = len(frames)
    out = {f"{key}_per_frame": float(count[key]) / n for key in (
        "true_positive", "false_positive", "on_a_glimpsed_label", "on_an_empty_label", "beside_a_person", "on_no_one",
        "glimpsed_labels", "empty_labels")}
    out.update({f"on_no_one_{name}_per_frame": float(count[f"on_no_one_{name}"]) / n for name in ("under", "between", "past")})
    out.update(glimpsed_labels_found=float(count["glimpsed_found"] / count["glimpsed_labels"]) if count["glimpsed_labels"] else float("nan"),
               empty_labels_found=float(count["empty_found"] / count["empty_labels"]) if count["empty_labels"] else float("nan"),
               threshold=float(threshold), frames=n)
    return out


def range_bands(frames: Sequence[Frame], near_m: float, radius: float, threshold: float) -> Dict[str, dict]:
    """DR-SPAAM's AP with the seen labels and the detections both cut to under `near_m` of the sensor, and to `near_m` or
    more, beside each band's people and its detections at `threshold` a frame. The far band against the whole is what
    the near detections cost; a detection and its person on opposite sides of the cut fall apart, which at a 0.5 m
    radius touches only the people within 0.5 m of it."""
    out: Dict[str, dict] = {}
    for name, lo, hi in (("near", 0.0, near_m), ("far", near_m, np.inf)):
        cut = []
        for scores, det, seen in frames:
            scores, det, seen = np.asarray(scores, np.float64).reshape(-1), _xy(det), _xy(seen)
            keep = (np.linalg.norm(det, axis=1) >= lo) & (np.linalg.norm(det, axis=1) < hi)
            people = (np.linalg.norm(seen, axis=1) >= lo) & (np.linalg.norm(seen, axis=1) < hi)
            cut.append((scores[keep], det[keep], seen[people]))
        people = sum(len(g) for _, _, g in cut)
        detections = sum(len(s) for s, _, _ in cut)
        out[name] = dict(ap=_ap(cut, [g for _, _, g in cut], radius) if people and detections else float("nan"), people=people,
                         detections_per_frame=sum(int((s >= threshold).sum()) for s, _, _ in cut) / len(cut))
    return out


def report(frames: Sequence[Frame], hidden: Sequence[np.ndarray], hidden_returns: Sequence[np.ndarray],
           near_m: float = NEAR_M) -> dict:
    """One detector's whole reading: the three APs at both radii, the false positives at the fixed operating point and
    at the detector's own peak F1, and DR-SPAAM's AP split at `near_m` of the sensor."""
    out = {f"ap_{radius:g}m": regimes(frames, hidden, radius) for radius in RADII_M}
    peak = peak_f1_threshold(frames, RADII_M[0])
    out["at_0.3"] = false_positive_sources(frames, hidden, hidden_returns, RADII_M[0], OPERATING_THRESHOLD)
    out["at_peak_f1"] = false_positive_sources(frames, hidden, hidden_returns, RADII_M[0], peak)
    out["by_range"] = dict(range_bands(frames, near_m, RADII_M[0], peak), near_m=near_m, threshold=float(peak))
    return out


def hidden_labels(ds) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Every annotated frame's unseen labels within the laser's 25 m in the project's Cartesian frame, and their return
    counts, in the order every scorer here plays the annotated frames: recording by recording, annotation by annotation.

    The extractor keeps every label of the frame, 2.3 per test frame past 25 m, which no detector here can reach; the
    seen labels stop at 25 m too, by the loader's rule and the TAKHeLiPeD trainer's rated-range filter alike."""
    from takheliped.datasets.jrdb_dataset import JRDB_RANGE_LIMIT_M, jrdb_laser_angles
    angles = jrdb_laser_angles()
    xy, returns = [], []
    for s in range(len(ds.det_id)):
        for d in range(len(ds.det_id[s])):
            people = _xy(ds.det_hidden[s][d])
            people = people[people[:, 0] <= JRDB_RANGE_LIMIT_M]
            xy.append(np.array([project_cartesian_from_polar(r, phi) for r, phi in people], np.float64).reshape(-1, 2))
            returns.append(returns_near(ds.scans[s][ds.idet2iscan[s][d]], angles, people))
    return xy, returns


def takheliped_sides(stage2: Path, memory: Path, split_name: str, device, streams: int, batch: int,
                     order_out: Optional[Dict[str, List[int]]] = None) -> Dict[str, Tuple[list, list, list]]:
    """Stage 2 alone, and the whole detector, on every annotated frame of `split_name`, as the training script's test
    passes play them; each frame matched back to its annotation by its packed index. `order_out`, when given, receives
    each side's frames as positions in the annotation order `hidden_labels` walks."""
    import torch
    import train_takheliped as tak
    spec = tak.JRDB
    ds = spec.load(split_name, None, "official")
    split = tak.frames_from_dataset(ds, spec)
    hidden, returns = hidden_labels(ds)
    net = tak.calibration_network(torch.load(stage2, map_location="cpu"), spec.angles()).to(device)
    sides = {"stage2": tak.calibration_frames(net, split, np.arange(len(split.annotated)), device, batch)}
    print(f"stage 2 on {len(sides['stage2'])} annotated frames", flush=True)
    cached = tak.load_split(split_name, 0, stage2, device, "official", spec)
    model = tak.object_memory(torch.load(memory, map_location=device, weights_only=False), cached.data.features.shape[-1]).to(device)
    played: dict = {}
    tak.evaluate(model, cached, device, 1, streams, tak.evaluation_segments(cached, 0, 0, 0), frames_out=played,
                 compute_metrics=False, spec=spec)
    position = {int(p): a for a, p in enumerate(split.annotated)}
    order = [position[int(i)] for i in played["index"]]
    for a, (_, _, gt) in zip(order, played["memory"]):
        if not np.allclose(_xy(gt), split.people_xy[a], atol=1e-4):
            raise RuntimeError(f"the replay's frame {a} does not carry that annotation's people: the packing differs")
    sides["candidates"] = played["candidates"]
    sides["whole_detector"] = played["memory"]
    if order_out is not None:
        order_out.update(stage2=list(range(len(sides["stage2"]))), candidates=list(order), whole_detector=list(order))
    print(f"whole detector on {len(order)} annotated frames", flush=True)
    return {"stage2": (sides["stage2"], hidden, returns),
            "candidates": (sides["candidates"], [hidden[a] for a in order], [returns[a] for a in order]),
            "whole_detector": (sides["whole_detector"], [hidden[a] for a in order], [returns[a] for a in order])}


def cutout_side(weights: Path, split_name: str, device, pairs_out: Optional[list] = None) -> Tuple[list, list, list]:
    """A cutout detector trained by `train.py`, through `evaluate_auc`, the pass `evaluate.py` scores it with.
    `pairs_out`, when given, receives each frame's (recording, annotation) pair."""
    from types import SimpleNamespace

    import torch
    import train as tr
    from takheliped.datasets.jrdb_dataset import JRDB_Dataset, jrdb_laser_angles
    raw = torch.load(weights, map_location="cpu")
    overrides = {k: raw[k] for k in ("person_only", "cutout_name") if k in raw}
    if "num_scans" in raw:
        overrides["time_frame"] = raw["num_scans"]
    net = tr._build_model(tr._default_args(detector="drow", dataset="jrdb", **overrides))
    net.load_state_dict(raw["model"])
    ds = JRDB_Dataset(split=split_name, verbose=False, time_frame_size=overrides.get("time_frame", 1))
    cfg = SimpleNamespace(name="jrdb", angles_fn=jrdb_laser_angles, fov_min=JRDB_Dataset.LASER_MIN_ANGLE,
                          fov_max=JRDB_Dataset.LASER_MAX_ANGLE, laser_inc=JRDB_Dataset.LASER_INCREMENT)
    result = tr.evaluate_auc(net.to(device), ds, cfg, eval_r=RADII_M[0], device=device, batch_size=16, dtime=int(raw.get("dtime", 1)),
                             return_detections=True)
    det = result["detections"]
    xy = np.stack([det["x"], det["y"]], 1).astype(np.float64)
    frames = []
    for f, (s, d) in enumerate(det["pairs"]):
        here = det["frames"] == f
        seen = _xy(ds.det_wp[s][d])
        frames.append((det["scores"][here].astype(np.float64), xy[here],
                       np.array([project_cartesian_from_polar(r, phi) for r, phi in seen], np.float64).reshape(-1, 2)))
    if pairs_out is not None:
        pairs_out.extend((int(s), int(d)) for s, d in det["pairs"])
    print(f"cutout on {len(frames)} annotated frames: person AP {result['wp']:.2%} by evaluate_auc", flush=True)
    hidden, returns = hidden_labels(ds)
    return frames, hidden, returns


def _line(name: str, r: dict) -> str:
    a5, a3, o, b = r["ap_0.5m"], r["ap_0.3m"], r["at_0.3"], r["by_range"]
    return (f"{name:<15} AP 0.5 m: {a5['drspaam']:.2%} / unseen ignored {a5['hidden_ignored']:.2%} / every label {a5['every_label']:.2%}"
            f"  |  0.3 m: {a3['drspaam']:.2%} / {a3['hidden_ignored']:.2%} / {a3['every_label']:.2%}\n"
            f"{'':<15} FP per frame at 0.3: {o['false_positive_per_frame']:.2f} = glimpsed {o['on_a_glimpsed_label_per_frame']:.2f}"
            f" + empty {o['on_an_empty_label_per_frame']:.2f} + beside a person {o['beside_a_person_per_frame']:.2f}"
            f" + no one {o['on_no_one_per_frame']:.2f}; TP {o['true_positive_per_frame']:.2f}\n"
            f"{'':<15} under {b['near_m']:g} m: AP {b['near']['ap']:.2%} over {b['near']['people']} people, "
            f"{b['near']['detections_per_frame']:.2f} detections a frame at peak F1  |  past it: AP {b['far']['ap']:.2%} over "
            f"{b['far']['people']} people, {b['far']['detections_per_frame']:.2f} a frame")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, help="TAKHeLiPeD's stage-2 checkpoint, scored alone and as the memory's candidates")
    ap.add_argument("--memory", type=Path, help="TAKHeLiPeD's stage-3 checkpoint; needs --stage2")
    ap.add_argument("--cutout", type=Path, help="a cutout detector's train.py checkpoint")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--streams", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--near-m", type=float, default=NEAR_M, help="the range split: AP under this distance and at or past it")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "jrdb_visibility.json")
    args = ap.parse_args(argv)
    if bool(args.memory) != bool(args.stage2):
        ap.error("--stage2 and --memory go together: the memory is scored on that stage 2's cached candidates")
    from train import detect_device
    device, _ = detect_device()
    sides: Dict[str, Tuple[list, list, list]] = {}
    if args.stage2:
        sides.update(takheliped_sides(args.stage2, args.memory, args.split, device, args.streams, args.batch))
    if args.cutout:
        sides["cutout"] = cutout_side(args.cutout, args.split, "cpu")
    if not sides:
        ap.error("name a detector: --stage2 with --memory, or --cutout")
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for name, (frames, hidden, returns) in sides.items():
        results[name] = report(frames, hidden, returns, args.near_m)
        results[name].update(split=args.split, source=str(args.cutout if name == "cutout" else args.memory if name == "whole_detector" else args.stage2))
        print(_line(name, results[name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
