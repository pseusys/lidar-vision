#!/usr/bin/env python3
"""Stage 2's merge radius, chosen on val per dataset and per class, before freezing (decided 2026-11-25).

`nms-mean` suppresses every vote within 0.5 m of a kept one. That radius was swept on FROG alone, where 0.4 and 0.6 m only
traded close pairs against far range; its reopen condition, a crowded dataset, fires for JRDB, and DROW's wheelchairs
are larger objects than its people. So here the network runs once over a split's annotated frames, its per-beam class
probabilities and votes are kept, and `joint_decode` re-decodes them at every grid point:

1. **per class**, each class at every radius with nothing suppressed across classes, chosen on that class's own AP;
2. **across classes**, with those radii, the radius within which a detection removes weaker ones of other classes,
   chosen on person AP, the number every comparison here is made on.

The default wins every tie, so a flat curve leaves the decoder alone. The choice is made on **val**; test is then read
once, at the chosen settings and at the default for reference. Where val moves off the default, `--stamp` writes a copy
of each named stage-2 checkpoint that decodes at the chosen settings (`stamp_decode`) -- the full network and its fold
networks alike, so out-of-fold candidates are decoded the same way -- and stage 3 is retrained on those.

    python merge_radius_sweep.py --stage2 ../checkpoints_three_horizon/<run>/step2_calibration.val_chosen.pth --dataset drow \\
        --stamp ../checkpoints_three_horizon/<fold 0>/step2_calibration.val_chosen.pth <fold 1> --out ../results/merge_radius_drow.json

DROW is scored on its `official` partition whatever the network trained on: densified labels are interpolated, and the
choice has to rest on the annotations.

Once chosen, the settings are part of the recipe: further seeds are stamped with them, not re-swept, and read at them --

    python merge_radius_sweep.py --stage2 <seed 1's stage 2> --stamp <its folds> --apply 0.5 1.0 1.2 --out <json>
    python merge_radius_sweep.py --stage2 <seed 1's stage 2> --dataset drow --score-at 0.5 1.0 1.2 --out <json>

`--score-at` reads test alone: every class's metrics, and DROW's "any object" ones -- each beam's summed class
probability decoded at 0.5 m and scored against every label, as DROW's own papers report their agnostic curve. It
sits beside person AP, never in its place.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from takheliped.utils.drow_utils import project_cartesian_from_polar  # noqa: E402
from train_takheliped import (DATASETS, DEFAULT_DATASET, EVAL_BATCH, NMS_DIST_M, PARTITIONS, DecodeSettings,  # noqa: E402
                              FrameSplit, agnostic_decode, band_columns, beam_frame_votes, calibration_network, class_probabilities,
                              dataset_spec, detect_device, joint_decode, load_frames, network_inputs, score_agnostic,
                              score_classes, stamp_decode, voting_beams)

RADII = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
CROSS = (0.0, 0.3, 0.5)

Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]


def choose_best(ap: Dict[float, float], default: float) -> float:
    """The grid value with the highest AP; the default on a tie, or where nothing could be scored."""
    best, best_ap = default, ap.get(default, -math.inf)
    best_ap = -math.inf if math.isnan(best_ap) else best_ap
    for value, score in ap.items():
        if not math.isnan(score) and score > best_ap:
            best, best_ap = value, score
    return best


def sweep(frames: Sequence[Frame], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray,
          radii: Sequence[float] = RADII, cross: Sequence[float] = CROSS) -> Tuple[DecodeSettings, Dict[int, Dict[float, float]], Dict[float, float]]:
    """The chosen settings, each class's AP at every radius, and person AP at every radius across classes, from frames
    `(ranges, class probabilities [N, C], votes)` already silenced at the range limit and each frame's labels per class."""
    classes = frames[0][1].shape[1]

    def scored(settings: DecodeSettings) -> Dict[int, Dict[str, float]]:
        return score_classes([joint_decode(scan, angles, probs, votes, settings) for scan, probs, votes in frames], labels)

    per_radius: Dict[int, Dict[float, float]] = {c: {} for c in range(classes)}
    for r in radii:
        for c, result in scored(DecodeSettings((r,), 0.0)).items():
            per_radius[c][r] = result["ap"]
    chosen = tuple(choose_best(per_radius[c], NMS_DIST_M) for c in range(classes))
    per_cross = {x: scored(DecodeSettings(chosen, x))[0]["ap"] for x in cross} if classes > 1 else {}
    return DecodeSettings(chosen, choose_best(per_cross, 0.0) if per_cross else 0.0), per_radius, per_cross


def sweep_near(frames: Sequence[Frame], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray, base: DecodeSettings,
               near_m: Sequence[float], radii: Sequence[float]) -> Tuple[DecodeSettings, Dict[Tuple[float, float], float]]:
    """`base` with the person's near-range merge chosen on person AP over every `(near_m, radius)`, and that AP at each,
    `(0, 0)` being `base` itself, which wins a tie. Run after the per-class and cross-class choices, so it is one more
    knob on the decode already chosen rather than a re-choice of it."""
    def person_ap(settings: DecodeSettings) -> float:
        return score_classes([joint_decode(scan, angles, probs, votes, settings) for scan, probs, votes in frames], labels)[0]["ap"]

    table = {(0.0, 0.0): person_ap(base)}
    for m in near_m:
        for r in radii:
            table[(m, r)] = person_ap(DecodeSettings(base.radii_m, base.cross_class_m, m, r))
    m, r = choose_best(table, (0.0, 0.0))
    return DecodeSettings(base.radii_m, base.cross_class_m, m, r), table


def person_frames(frames: Sequence[Frame], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray,
                  settings: DecodeSettings) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The person's `(scores, xy, people)` per frame at `settings`, as `range_bands` reads them."""
    out = []
    for (scan, probs, votes), lab in zip(frames, labels, strict=True):
        rows = joint_decode(scan, angles, probs, votes, settings)
        person = rows[rows[:, 0] == 0]
        out.append((person[:, 1], person[:, 2:], lab[0]))
    return out


def score_at(frames: Sequence[Frame], labels: Sequence[Sequence[np.ndarray]], angles: np.ndarray,
             settings: DecodeSettings) -> Tuple[Dict[int, Dict[str, float]], Dict[str, float]]:
    """Each class's metrics at fixed `settings`, and DROW's "any object" metrics, on decoded frames and their labels."""
    per = score_classes([joint_decode(scan, angles, probs, votes, settings) for scan, probs, votes in frames], labels)
    return per, score_agnostic([agnostic_decode(scan, angles, probs, votes) for scan, probs, votes in frames], labels)


def object_labels(split: FrameSplit, a: int) -> List[np.ndarray]:
    """Annotated frame `a`'s labels per class `[M, 2]`, the person first, then `other_by_class` in `DatasetSpec.classes` order."""
    others = [np.array([project_cartesian_from_polar(r, phi) for r, phi in objects], dtype=np.float64).reshape(-1, 2)
              for objects in split.other_by_class[a]]
    return [np.asarray(split.people_xy[a], np.float64).reshape(-1, 2), *others]


@torch.no_grad()
def decoded_inputs(net, split: FrameSplit, positions: np.ndarray, device, batch: int) -> List[Frame]:
    """Each annotated frame at `positions`: its ranges as read, every class's probabilities silenced at the range limit as
    `voting_beams` silences the person's, and its votes in the beam frame."""
    angles = net.angles.cpu().numpy()
    out = []
    for chunk in np.array_split(positions, max(1, math.ceil(len(positions) / batch))):
        logit, votes, _ = net(*network_inputs(net, split, split.annotated[chunk], device))
        probs = class_probabilities(net.head_kind, net.class_norm, logit).cpu().numpy()
        votes = beam_frame_votes(votes.cpu().numpy(), angles, net.vote_frame)
        for j, a in enumerate(chunk):
            clean, _ = voting_beams(split.scans[split.annotated[a]], probs[j, :, 0], net.max_range_m)
            out.append((clean, np.where(clean[:, None] < net.max_range_m, probs[j], 0.0).astype(np.float32), votes[j]))
    return out


def per_class(result: Dict[int, Dict[str, float]], names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    return {names[c]: {k: float(v) for k, v in r.items()} for c, r in result.items()}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True, help="the stage-2 checkpoint whose decode is chosen")
    ap.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--frog-mode", choices=PARTITIONS, default="official", help="the partition scored -- official for DROW too")
    ap.add_argument("--beam-stride", type=int, default=1)
    ap.add_argument("--radii", type=float, nargs="+", default=list(RADII))
    ap.add_argument("--cross", type=float, nargs="+", default=list(CROSS))
    ap.add_argument("--val-stride", type=int, default=1, help="every Nth annotated val frame; FROG's val holds 122,405")
    ap.add_argument("--test-stride", type=int, default=1)
    ap.add_argument("--batch", type=int, default=EVAL_BATCH)
    ap.add_argument("--stamp", type=Path, nargs="*", default=[],
                    help="further stage-2 checkpoints (the fold networks) to stamp with the chosen settings beside --stage2")
    ap.add_argument("--apply", type=float, nargs="+", default=None, metavar="R",
                    help="skip the sweep and stamp these radii (one, or one per class) -- settings chosen on seed 0's val, "
                         "applied to another seed of the same recipe")
    ap.add_argument("--apply-cross", type=float, default=0.0, help="with --apply or --score-at: the radius across classes")
    ap.add_argument("--score-at", type=float, nargs="+", default=None, metavar="R",
                    help="skip the sweep and read test alone at these radii: every class's metrics and DROW's 'any object' "
                         "ones, nothing stamped -- the per-class numbers of a seed whose radii seed 0's val already chose")
    ap.add_argument("--near-m", type=float, nargs="*", default=[],
                    help="after the per-class choice, also choose the person's near-range merge over these ranges (none: off)")
    ap.add_argument("--near-radii", type=float, nargs="+", default=[0.6, 0.8, 1.0],
                    help="with --near-m: the radii a person vote nearer than that range suppresses within")
    ap.add_argument("--apply-near", type=float, nargs=2, default=(0.0, 0.0), metavar=("NEAR_M", "RADIUS"),
                    help="with --apply or --score-at: the person's near-range merge")
    ap.add_argument("--apply-decoder", choices=("nms-mean", "vote-grid"), default="nms-mean",
                    help="with --apply or --score-at: the person's decoder")
    ap.add_argument("--range-edges", type=float, nargs="*", default=[],
                    help="also read the person's test detections band by band of range at these edges, default and chosen")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.apply is not None:
        settings = DecodeSettings(tuple(args.apply), args.apply_cross, *args.apply_near, args.apply_decoder)
        stamped = [] if settings.is_default else [str(stamp_decode(p, settings)) for p in [args.stage2, *args.stamp]]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(applied=settings.tag, stamped=stamped), indent=1), encoding="utf-8")
        print(f"applied {settings.tag}: {len(stamped)} stamped", flush=True)
        return 0
    device, _ = detect_device()
    spec = dataset_spec(args)
    angles = spec.angles()
    net = calibration_network(torch.load(args.stage2, map_location="cpu", weights_only=False), angles).to(device).eval()
    names = list(spec.classes)[:net.classes] if net.head_kind == "multiclass" else list(spec.classes)[:1]
    results: Dict[str, object] = dict(stage2=str(args.stage2), dataset=spec.name, partition=args.frog_mode, classes=names,
                                      radii=args.radii, cross=args.cross)

    def inputs_of(name: str, stride: int) -> Tuple[List[Frame], List[List[np.ndarray]]]:
        split = load_frames(name, args.frog_mode, spec)
        positions = np.arange(0, len(split.annotated), stride)
        frames = decoded_inputs(net, split, positions, device, args.batch)
        labels = [object_labels(split, a)[:len(names)] for a in positions]
        print(f"{name}: {len(frames)} annotated frames, every {stride}", flush=True)
        return frames, labels

    if args.score_at is not None:
        settings = DecodeSettings(tuple(args.score_at), args.apply_cross, *args.apply_near)
        frames, labels = inputs_of("test", args.test_stride)
        per, agnostic = score_at(frames, labels, angles, settings)
        results.update(settings=settings.tag, test=per_class(per, names), any_object={k: float(v) for k, v in agnostic.items()})
        for name in names:
            print(f"test {name}: AP {results['test'][name]['ap']:.2%}", flush=True)
        print(f"test any object: AP {agnostic['ap']:.2%} -- beside person AP, never in its place", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
        return 0

    frames, labels = inputs_of("val", args.val_stride)
    chosen, per_radius, per_cross = sweep(frames, labels, angles, args.radii, args.cross)
    results["val"] = dict(per_radius={names[c]: {f"{r:g}": float(ap) for r, ap in table.items()} for c, table in per_radius.items()},
                          person_ap_across_classes={f"{x:g}": float(ap) for x, ap in per_cross.items()})
    if args.near_m:
        chosen, near_table = sweep_near(frames, labels, angles, chosen, args.near_m, args.near_radii)
        results["val"]["person_ap_near"] = {f"{m:g}-{r:g}": float(ap) for (m, r), ap in near_table.items()}
    results["chosen"] = dict(radii_m=list(chosen.radii_m), cross_class_m=chosen.cross_class_m, near_m=chosen.near_m,
                             near_radius_m=chosen.near_radius_m, tag=chosen.tag, default=chosen.is_default)
    print(f"chosen on val: {chosen.tag}{' (the default)' if chosen.is_default else ''}", flush=True)
    del frames, labels

    frames, labels = inputs_of("test", args.test_stride)
    results["test"] = {"default": per_class(score_classes([joint_decode(s, angles, p, v, DecodeSettings()) for s, p, v in frames], labels), names),
                       "chosen": per_class(score_classes([joint_decode(s, angles, p, v, chosen) for s, p, v in frames], labels), names)}
    for name in names:
        print(f"test {name}: AP {results['test']['default'][name]['ap']:.2%} at the default, "
              f"{results['test']['chosen'][name]['ap']:.2%} as chosen", flush=True)
    if args.range_edges:
        results["test"]["by_range"] = band_columns({"default": person_frames(frames, labels, angles, DecodeSettings()),
                                                    "chosen": person_frames(frames, labels, angles, chosen)}, args.range_edges)
    results["stamped"] = [] if chosen.is_default else [str(stamp_decode(p, chosen)) for p in [args.stage2, *args.stamp]]
    for path in results["stamped"]:
        print(f"stamped {path}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
