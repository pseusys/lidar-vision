#!/usr/bin/env python3
"""Where the memory's ranking goes wrong: first on Sixth-Sense's camera crop (decided 2026-12-04), then on any dataset.

On the crop the memory halves stage 2's false positives at 0.3, keeps peak F1 within 0-5 pp of stage 2's and never
coasts, yet loses 6-17 pp of AP on every seed, partition and label source, while on the same recording's full circle
it gains. A curve that keeps its peak and loses its area has gone wrong in its order: the memory's most confident
detections hold wrong ones, or the people it should rank first sink. This replays one stage 2 + memory pair over a
split, keeps both scores of every candidate -- the memory only rescores stage 2's candidates here, so each has two --
and reads:

1. **The head of each ranking**: precision among the top k candidates by score, k a share of the split's labels. A
   candidate is on a person by one pairing within the 0.5 m match radius that ignores scores, so both rankings are
   judged against the same truth.
2. **What moves at the head**, at each share of the labels (the console prints a tenth and the whole label count, the
   JSON every share): the false positives the memory lifts into its top k that stage 2's top k did not hold, the people
   it drops out of it, and each head's own false positives and people, each set read against its kind's base rate
   (every false positive, every person found) by
   - window: the angle off the crop's axis (the crop spans +-31.5 deg, and the head pans);
   - range from the sensor;
   - the age of the memory slot backing the candidate ("none" where no slot matched);
   - for a false positive, where it sits -- beside a person (an unmatched label within 1 m) or on no one -- whether it
     sits in a **gap of its own label source** (someone labelled within the motion gate of its room position both
     within 1 s before and within 1 s after, in the same recording), and with `--other-labels` whether **the other
     source** labels a person there (test only: the head camera's tracker under OptiTrack, or the reverse);
   - and where in the room the false positives stand, counted by 0.5 m cell of their recording: a few objects that
     stay put fill a few cells.
3. **Each ranking's scores by category** (slot age, range, both, window): the share on a person and the mean score of
   the people and of the false positives, under stage 2 and under the memory -- whether the memory scores one
   category's false positives above another's people.

4. **The gap split**, on AP over one fixed pairing (`ranked_ap`, within about 1 pp of `score`'s, which re-pairs at every
   threshold): the mean over labels of each person's precision at its rank, so the memory's gap is exactly the sum of
   what each person loses, read by category; and the gap left once each category of false positives -- or those in
   the room cells holding the memory's top false positives -- is taken out of both rankings.

5. **Recording by recording** (decided 2026-12-05): the candidates at 1-3 m on slots of 5 s or more -- where the
   memory's loss sits -- their share on a person, the false positives on no one that stage 2 scores as a person
   (`PERSON_LIKE`) per 1,000 frames, both rankings' scores of them, and the memory's ranked-AP gap. `--split train`
   reads the training recordings as the memory trained on them -- out of fold, from its own fold networks, when it
   trained that way -- so whether training ever shows it a person-like fixed object on an old slot can be read
   against the test recording.

**Any dataset reads the same** (decided 2026-12-04; widened 2026-12-06): whether DROW's, FROG's and JRDB's memories
also read an old slot as a person, and how much of their gain rests on old slots. Their lasers do not pan, so a
candidate has no camera window to sit in (the window column is the crop's alone), there is no second label source
(`--other-labels` is Sixth-Sense's), and their recordings are named by their place in the split.

A replay writes its candidate table beside `--out` as `.npz`; `--from-table` reads one back instead of replaying.

    python memory_ranking.py --stage2 ../checkpoints_three_horizon/sixth_sense_field_k5_enclose_s0/step2_calibration.best.pth \\
        --memory ../checkpoints_three_horizon/sixth_sense_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0/step3a_object_memory.best.pth \\
        --dataset sixth-sense --split test --other-labels sensor --out ../results/sixth_sense_ranking_test_s0.json
    python memory_ranking.py --stage2 <run>/step2_calibration.val_chosen.pth --memory <step3a best> --dataset drow \\
        --frog-mode official-densified --split test --out ../results/memory_ranking_drow_test_s0.json

The replay is `train_takheliped.evaluate`'s, so its AP is checked against `score`'s before anything is read; the other
source's labels are placed by recording and row, which is checked by placing this source's own labels the same way.
"""
import argparse
from collections import Counter
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from motion_analysis import to_world  # noqa: E402
from train_takheliped import MATCH_RADIUS_M, _gated_assignment  # noqa: E402

BESIDE_M = 1.0
HEAD_SHARES = (0.1, 0.25, 0.5, 1.0)
WINDOW_EDGES_DEG = (16.0, 24.0)
RANGE_EDGES_M = (1.0, 3.0)
AGE_EDGES_S = (1.0, 5.0)
GAP_WINDOW_S = 1.0
GAP_SPEED_M_S = 1.5
ROOM_CELL_M = 0.5
#: A false positive stage 2 scores at least this high, it takes for a person.
PERSON_LIKE = 0.5
#: The full circle against OptiTrack, test only: the control, the same room and objects with nothing leaving view.
CIRCLE = "sixth-sense-circle"
#: The full circle read inside the camera's window (`evaluate` keeps the candidates there): the sensor's frame, not the crop's.
WINDOW_VIEWS = ("sixth-sense-window", "sixth-sense-window-tracker")
#: The camera's crop as input: the only views whose candidates have a bearing off the crop's axis.
CROPS = ("sixth-sense", "sixth-sense-tracker")


def recording_names(dataset: str, partition: str, split: str, count: int) -> List[str]:
    """The names of a split's `count` recordings: Sixth-Sense's files, checked against the replay's count, or elsewhere
    each recording's place in the split."""
    if not dataset.startswith("sixth-sense"):
        return [f"recording {r}" for r in range(count)]
    from takheliped.datasets.sixth_sense_dataset import recordings_of
    names = list(recordings_of(partition, split))
    if len(names) != count:
        raise SystemExit(f"the {split} split holds {count} recordings and the partition names {len(names)}")
    return names


def match_candidates(xy: np.ndarray, gt: np.ndarray, radius: float = MATCH_RADIUS_M,
                     beside_m: float = BESIDE_M) -> Tuple[np.ndarray, np.ndarray]:
    """Which candidates `[P, 2]` are on a person -- one to one with the labels `[M, 2]` within `radius`, scores ignored --
    and which of the rest have a label within `beside_m`."""
    xy, gt = np.asarray(xy, np.float64).reshape(-1, 2), np.asarray(gt, np.float64).reshape(-1, 2)
    matched = np.zeros(len(xy), dtype=bool)
    for i, _ in _gated_assignment(xy, np.ones(len(xy), bool), gt, radius):
        matched[i] = True
    near = (np.linalg.norm(xy[:, None] - gt[None], axis=-1).min(axis=1) < beside_m) if len(gt) and len(xy) else np.zeros(len(xy), bool)
    return matched, near & ~matched


def share_k(share: float, n_labels: int) -> int:
    """How many candidates the top `share` of the labels is."""
    return int(round(share * n_labels))


def head(scores: np.ndarray, k: int) -> np.ndarray:
    """The top `k` candidates by score, ties kept in candidate order."""
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-np.asarray(scores), kind="stable")[:max(k, 0)]] = True
    return mask


def head_precision(scores: np.ndarray, matched: np.ndarray, n_labels: int, shares: Sequence[float] = HEAD_SHARES) -> Dict[float, float]:
    """Precision among the top `share x n_labels` candidates by score, for each share."""
    out = {}
    for share in shares:
        k = share_k(share, n_labels)
        out[share] = float(matched[head(scores, k)].mean()) if k else math.nan
    return out


def moved(before: np.ndarray, after: np.ndarray, matched: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """The false positives `after`'s top `k` holds and `before`'s does not, and the people `before`'s top `k` holds and
    `after`'s does not."""
    a, b = head(before, k), head(after, k)
    return b & ~a & ~matched, a & ~b & matched


def label_gap(xy_world: np.ndarray, frame: np.ndarray, recording: np.ndarray, label_world: np.ndarray, label_frame: np.ndarray,
              label_recording: np.ndarray, window: int, period_s: float, radius: float = MATCH_RADIUS_M,
              speed_m_s: float = GAP_SPEED_M_S) -> np.ndarray:
    """For each point `[P, 2]` in the room frame at its frame, whether its own label source labelled someone near it
    both before and after, within `window` frames in the same recording: within `radius` plus `speed_m_s` over the time
    between, the distance a walker covers."""
    out = np.zeros(len(xy_world), dtype=bool)
    order = np.lexsort((label_frame, label_recording))
    label_world, label_frame, label_recording = label_world[order], label_frame[order], label_recording[order]
    keys = label_recording.astype(np.int64) * (1 << 40) + label_frame.astype(np.int64)
    for p, (xy, f, r) in enumerate(zip(np.asarray(xy_world, np.float64).reshape(-1, 2), frame, recording)):
        lo = np.searchsorted(keys, int(r) * (1 << 40) + int(f) - window, side="left")
        hi = np.searchsorted(keys, int(r) * (1 << 40) + int(f) + window, side="right")
        df = label_frame[lo:hi] - int(f)
        near = np.linalg.norm(label_world[lo:hi] - xy, axis=1) < radius + speed_m_s * np.abs(df) * period_s
        out[p] = bool((near & (df < 0)).any() and (near & (df > 0)).any())
    return out


def band(value: float, edges: Sequence[float]) -> str:
    """The name of the band `value` falls in: `<a`, `a-b`, ..., `>=z`."""
    names = [f"<{edges[0]:g}", *[f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])], f">={edges[-1]:g}"]
    return names[int(np.searchsorted(edges, value, side="right"))]


def window_bearing_deg(xy: np.ndarray) -> np.ndarray:
    """How far each point `[P, 2]` lies off the crop's axis, in degrees, in this project's laser frame."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.abs(np.degrees(np.arctan2(-xy[:, 0], xy[:, 1])))


def profile(table: Dict[str, np.ndarray], chosen: np.ndarray, base: np.ndarray) -> Dict[str, object]:
    """For every categorical column of `table`, each category's share of the `chosen` candidates beside its share of the
    `base` ones: where a set is over-represented against its kind."""
    out: Dict[str, object] = dict(n=int(chosen.sum()), base_n=int(base.sum()))
    for name, values in table.items():
        out[name] = {str(c): dict(share=float((values[chosen] == c).mean()) if chosen.any() else math.nan,
                                  base=float((values[base] == c).mean()) if base.any() else math.nan)
                     for c in sorted(set(values[base].tolist()) | set(values[chosen].tolist()))}
    return out


def by_category(values: np.ndarray, matched: np.ndarray, scores: Dict[str, np.ndarray]) -> Dict[str, object]:
    """For each category of `values`: how many candidates, the share on a person, and each ranking's mean score of its
    people and of its false positives -- whether a ranking puts one category's false positives above another's people."""
    def mean(x: np.ndarray) -> float:
        return float(x.mean()) if len(x) else math.nan
    out: Dict[str, object] = {}
    for c in sorted(set(values.tolist())):
        here = values == c
        out[str(c)] = dict(n=int(here.sum()), precision=float(matched[here].mean()),
                           **{name: dict(person=mean(s[here & matched]), false_positive=mean(s[here & ~matched]))
                              for name, s in scores.items()})
    return out


def person_precision(scores: np.ndarray, matched: np.ndarray) -> np.ndarray:
    """Each candidate's precision at its own rank, ties broken in candidate order."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    prec = np.zeros(len(order))
    prec[order] = np.cumsum(matched[order]) / np.arange(1, len(order) + 1)
    return prec


def ranked_ap(scores: np.ndarray, matched: np.ndarray, n_labels: int) -> float:
    """AP over one fixed pairing: the mean, over every label, of the precision at its candidate's rank (0 for a label no
    candidate is paired with). `score`'s AP re-pairs at every threshold; this one does not, so it can be split exactly."""
    return float(person_precision(scores, matched)[matched].sum() / n_labels)


def gap_split(s2: np.ndarray, sm: np.ndarray, matched: np.ndarray, n_labels: int, table: Dict[str, np.ndarray]) -> Dict[str, object]:
    """The memory's ranked-AP gap over stage 2's, split two ways: by the people who lose precision (the parts add up to
    the gap), and by the false positives that cost it -- the gap left once each category's are taken out of both
    rankings."""
    loss = (person_precision(sm, matched) - person_precision(s2, matched)) / n_labels
    out: Dict[str, object] = dict(gap=float(loss[matched].sum()), people={}, without_false_positives={})
    for name, values in table.items():
        out["people"][name] = {str(c): dict(n=int((matched & (values == c)).sum()), gap=float(loss[matched & (values == c)].sum()))
                               for c in sorted(set(values[matched].tolist()))}
        parts = {}
        for c in sorted(set(values[~matched].tolist())):
            keep = ~(~matched & (values == c))
            parts[str(c)] = dict(n=int((~keep).sum()), gap=ranked_ap(sm[keep], matched[keep], n_labels) - ranked_ap(s2[keep], matched[keep], n_labels))
        out["without_false_positives"][name] = parts
    return out


def by_recording(cand: Dict[str, np.ndarray], meta: Dict[str, object]) -> Optional[List[Dict[str, object]]]:
    """Each recording's, then the whole split's: the memory's ranked-AP gap, and the candidates at 1-3 m on slots of 5 s
    or more -- their share on a person, and the false positives on no one, those stage 2 takes for a person
    (`PERSON_LIKE`) per 1,000 frames -- with both rankings' mean scores. None for a table replayed before recordings
    were named."""
    if "recordings" not in meta:
        return None

    def mean(x: np.ndarray) -> float:
        return float(x.mean()) if len(x) else math.nan

    distance = np.hypot(*cand["xy"].T)
    old = (distance >= RANGE_EDGES_M[0]) & (distance < RANGE_EDGES_M[1]) & (cand["age"] >= AGE_EDGES_S[-1])
    no_one = ~cand["matched"] & ~cand["beside"]
    groups = [(name, cand["recording"] == r, meta["frames_by_recording"][r], meta["labels_by_recording"][r])
              for r, name in enumerate(meta["recordings"])]
    groups.append(("all", np.ones(len(old), dtype=bool), sum(meta["frames_by_recording"]), sum(meta["labels_by_recording"])))
    rows = []
    for name, here, frames, labels in groups:
        s2, sm, matched = cand["s2"][here], cand["sm"][here], cand["matched"][here]
        ap = (dict(stage2=ranked_ap(s2, matched, labels), whole=ranked_ap(sm, matched, labels)) if labels
              else dict(stage2=math.nan, whole=math.nan))
        cell, person = here & old, here & old & cand["matched"]
        fp, like = cell & no_one, cell & no_one & (cand["s2"] >= PERSON_LIKE)
        rows.append(dict(
            recording=name, frames=int(frames), labels=int(labels), ranked_ap=dict(**ap, gap=ap["whole"] - ap["stage2"]),
            old_slot=dict(n=int(cell.sum()), precision=mean(cand["matched"][cell].astype(float)),
                          person=dict(n=int(person.sum()), stage2=mean(cand["s2"][person]), whole=mean(cand["sm"][person])),
                          fp_on_no_one=dict(n=int(fp.sum()), stage2=mean(cand["s2"][fp]), whole=mean(cand["sm"][fp])),
                          person_like=dict(n=int(like.sum()), per_1000_frames=1000.0 * like.sum() / frames if frames else math.nan,
                                           stage2=mean(cand["s2"][like]), whole=mean(cand["sm"][like])))))
    return rows


def fold_networks(stored: Dict[str, object]) -> List[Path]:
    """The fold networks a memory trained on, from its stored arguments -- strings, so the list comes back as its repr,
    `"[WindowsPath('...'), ...]"`; none for a memory trained without folds."""
    return [Path(p) for p in re.findall(r"Path\('([^']*)'\)", str(stored.get("fold_stage2")))]


def save_table(path: Path, cand: Dict[str, np.ndarray], meta: Dict[str, object]) -> None:
    """The candidate table and the replay's facts, so a reading can be redone without replaying."""
    np.savez_compressed(path, **cand, _meta=np.array(json.dumps(meta)))


def load_table(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "_meta"}, json.loads(str(z["_meta"]))


def room_cells(world: np.ndarray, recording: np.ndarray, cell_m: float = ROOM_CELL_M, top: int = 5) -> Dict[str, object]:
    """Points `[P, 2]` in the room frame counted by `cell_m` cell of their own recording: how many cells hold them, the
    `top` largest (each cell's centre and count), and the share those hold. A few objects that stay put fill a few cells."""
    world = np.asarray(world, np.float64).reshape(-1, 2)
    keys = [(int(r), int(i), int(j)) for r, (i, j) in zip(recording, np.floor(world / cell_m).astype(np.int64))]
    counts: Dict[Tuple[int, int, int], int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return dict(cells=len(counts), top_share=float(sum(n for _, n in ranked[:top]) / len(keys)) if keys else math.nan,
                top=[dict(recording=r, x=(i + 0.5) * cell_m, y=(j + 0.5) * cell_m, n=n) for (r, i, j), n in ranked[:top]])


def placed_labels(ds, offsets: np.ndarray) -> Dict[int, np.ndarray]:
    """A `SixthSense_Dataset`'s labels `[M, 2]` keyed by packed frame index, recording by recording in the split's order."""
    from takheliped.utils.drow_utils import project_cartesian_from_polar
    out = {}
    for r, (people, rows) in enumerate(zip(ds.det_wp, ds.idet2iscan)):
        for d, persons in enumerate(people):
            out[int(offsets[r] + rows[d])] = np.array([project_cartesian_from_polar(q, phi) for q, phi in persons], np.float64).reshape(-1, 2)
    return out


def replay(args) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Replay one stage 2 + memory pair over the split: every candidate with both its scores, its pairing with the labels,
    its place in the sensor's and the room's frame, its backing slot's age, whether it sits in a gap of its own label
    source and, with `--other-labels`, whether the other source labels a person there."""
    import torch
    from train_takheliped import (DATASETS, detect_device, evaluate, evaluation_segments, is_inclusive, load_split, object_memory,
                                  out_of_fold_train, reads_candidate_features, score_detections, with_class_features,
                                  without_features)

    device, _ = detect_device()
    spec = DATASETS[args.dataset]
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    stored = checkpoint.get("args", {})
    folds = fold_networks(stored)
    out_of_fold = args.split == "train" and bool(folds)
    if out_of_fold:
        split, _, _ = out_of_fold_train(folds, 0, device, args.frog_mode, spec, is_inclusive(stored))
    else:
        split = load_split(args.split, 0, args.stage2, device, args.frog_mode, spec, is_inclusive(stored))
    names = recording_names(args.dataset, args.frog_mode, args.split, len(split.lengths))
    if not reads_candidate_features(stored):
        split = without_features(split)
    if is_inclusive(stored):                                        # as `score` reads an inclusive memory
        split = with_class_features(split, int(stored["memory_classes"]))
    frames: dict = {}
    evaluate(object_memory(checkpoint, split.data.features.shape[-1]).to(device), split, device, 1, args.max_streams,
             evaluation_segments(split, 0, 0, 0), frames_out=frames, compute_metrics=False, spec=spec)
    base, whole = score_detections(frames["candidates"]), score_detections(frames["memory"])
    coasting = int(sum(len(m[0]) - n for m, n in zip(frames["memory"], frames["rescored"])))

    period = 1.0 / spec.rate_hz
    window = int(round(GAP_WINDOW_S / period))
    offsets = split.offsets
    rows = dict(frame=[], recording=[], s2=[], sm=[], matched=[], beside=[], xy=[], world=[], age=[])
    labels_world, labels_frame, labels_recording = [], [], []
    for (s2, xy, gt), (sm, _, _), n, age, idx in zip(frames["candidates"], frames["memory"], frames["rescored"],
                                                    frames["slot_age"], frames["index"]):
        r = int(np.searchsorted(offsets, idx, side="right") - 1)
        pose = split.data.pose[idx]
        xy, gt = np.asarray(xy, np.float64).reshape(-1, 2), np.asarray(gt, np.float64).reshape(-1, 2)
        matched, beside = match_candidates(xy, gt)
        rows["frame"].append(np.full(len(xy), idx)), rows["recording"].append(np.full(len(xy), r))
        rows["s2"].append(np.asarray(s2, np.float64)), rows["sm"].append(np.asarray(sm[:n], np.float64))
        rows["matched"].append(matched), rows["beside"].append(beside), rows["xy"].append(xy)
        rows["world"].append(to_world(xy, pose) if len(xy) else xy), rows["age"].append(np.asarray(age, np.float64))
        labels_world.append(to_world(gt, pose) if len(gt) else gt)
        labels_frame.append(np.full(len(gt), idx)), labels_recording.append(np.full(len(gt), r))
    cand = {k: np.concatenate(v) for k, v in rows.items()}
    fp = ~cand["matched"]
    cand["gap"] = np.zeros(len(fp), dtype=bool)
    cand["gap"][fp] = label_gap(cand["world"][fp], cand["frame"][fp], cand["recording"][fp], np.concatenate(labels_world),
                                np.concatenate(labels_frame), np.concatenate(labels_recording), window, period)
    meta: Dict[str, object] = dict(stage2=str(args.stage2), memory=str(args.memory), dataset=args.dataset, partition=args.frog_mode,
                                   split=args.split, frames=len(frames["index"]), labels=int(sum(len(g) for _, _, g in frames["candidates"])),
                                   candidates=int(len(fp)), coasting_reports=coasting, ap=dict(stage2=base["ap"], whole=whole["ap"]),
                                   peak_f1=dict(stage2=base["peak_f1"], whole=whole["peak_f1"]), other_labels=args.other_labels)
    frame_recording = np.searchsorted(offsets, np.asarray(frames["index"]), side="right") - 1
    meta.update(recordings=names, out_of_fold=out_of_fold,
                frames_by_recording=np.bincount(frame_recording, minlength=len(names)).tolist(),
                labels_by_recording=np.bincount(frame_recording, weights=[len(g) for _, _, g in frames["candidates"]],
                                                minlength=len(names)).astype(int).tolist())
    if args.other_labels:
        from takheliped.datasets.sixth_sense_dataset import SixthSense_Dataset
        same = SixthSense_Dataset(split=args.split, partition=args.frog_mode, view="crop", verbose=False,
                                  labels="sensor" if args.dataset == "sixth-sense-tracker" else None)
        own = placed_labels(same, offsets)
        for (_, _, gt), idx in zip(frames["candidates"], frames["index"]):
            if not np.allclose(np.sort(np.asarray(gt).reshape(-1, 2), axis=0), np.sort(own.get(int(idx), np.zeros((0, 2))), axis=0), atol=1e-4):
                raise SystemExit(f"frame {idx}: this source's labels do not sit where the replay put them; the placement is wrong")
        other = placed_labels(SixthSense_Dataset(split=args.split, partition=args.frog_mode, view="crop", verbose=False,
                                                 labels=args.other_labels), offsets)
        cand["on_other"] = np.zeros(len(fp), dtype=bool)
        for i in np.nonzero(fp)[0]:
            g = other.get(int(cand["frame"][i]), np.zeros((0, 2)))
            cand["on_other"][i] = bool(len(g)) and float(np.linalg.norm(g - cand["xy"][i], axis=1).min()) < MATCH_RADIUS_M
        meta["other_label_count"] = int(sum(len(v) for k, v in other.items() if k in set(int(i) for i in frames["index"])))
    return cand, meta


def columns(cand: Dict[str, np.ndarray], meta: Dict[str, object]) -> Dict[str, np.ndarray]:
    """The categories each candidate is read by; only the crop places a candidate off its axis -- the full circle and a
    fixed laser have no window, and the window view's candidates sit in the sensor's frame, not the crop's."""
    fp = ~cand["matched"]
    distance = np.hypot(*cand["xy"].T)
    table = dict(window=np.array([band(b, WINDOW_EDGES_DEG) for b in window_bearing_deg(cand["xy"])])) if meta["dataset"] in CROPS else {}
    table.update(range=np.array([band(r, RANGE_EDGES_M) for r in distance]),
                 slot_age=np.array(["none" if math.isnan(a) else band(a, AGE_EDGES_S) for a in cand["age"]]),
                 where=np.where(cand["matched"], "person", np.where(cand["beside"], "beside a person", "on no one")),
                 label_gap=np.where(fp, np.where(cand["gap"], "in a gap", "no gap"), "n/a"))
    if "on_other" in cand:
        table["other_source"] = np.where(fp, np.where(cand["on_other"], f"a {meta['other_labels']} person", "none"), "n/a")
    return table


def reading(cand: Dict[str, np.ndarray], meta: Dict[str, object]) -> Dict[str, object]:
    """Everything the docstring lists, at every head share."""
    table = columns(cand, meta)
    matched, n_labels = cand["matched"], int(meta["labels"])
    fp = ~matched
    result = dict(meta)
    result["head_precision"] = {name: {f"{s:g}": v for s, v in head_precision(cand[key], matched, n_labels).items()}
                                for name, key in (("stage2", "s2"), ("whole", "sm"))}
    result["heads"] = {}
    for share in HEAD_SHARES:
        k = share_k(share, n_labels)
        lifted_fp, dropped_tp = moved(cand["s2"], cand["sm"], matched, k)
        head_s2, head_sm = head(cand["s2"], k), head(cand["sm"], k)
        result["heads"][f"{share:g}"] = dict(
            k=k, lifted_fp=profile(table, lifted_fp, fp), dropped_tp=profile(table, dropped_tp, matched),
            fp_whole=profile(table, head_sm & fp, fp), fp_stage2=profile(table, head_s2 & fp, fp),
            person_whole=profile(table, head_sm & matched, matched), person_stage2=profile(table, head_s2 & matched, matched),
            room_cells={name: room_cells(cand["world"][m], cand["recording"][m])
                        for name, m in (("lifted_fp", lifted_fp), ("fp_whole", head_sm & fp), ("fp_stage2", head_s2 & fp))})
    scores = dict(stage2=cand["s2"], whole=cand["sm"])
    result["by_category"] = {name: by_category(table[name], matched, scores) for name in ("slot_age", "range", "window") if name in table}
    result["by_category"]["range, slot_age"] = by_category(np.char.add(np.char.add(table["range"], " m, slot "), table["slot_age"]),
                                                           matched, scores)
    result["room_cells_all_fp"] = room_cells(cand["world"][fp], cand["recording"][fp])
    split = gap_split(cand["s2"], cand["sm"], matched, n_labels, table)
    split["ranked_ap"] = dict(stage2=ranked_ap(cand["s2"], matched, n_labels), whole=ranked_ap(cand["sm"], matched, n_labels))
    cell = np.array([f"{r} {i} {j}" for r, (i, j) in zip(cand["recording"], np.floor(cand["world"] / ROOM_CELL_M).astype(np.int64))])
    top = [c for c, _ in Counter(cell[head(cand["sm"], share_k(HEAD_SHARES[0], n_labels)) & fp].tolist()).most_common(5)]
    split["without_top_cells"] = {}
    for k in (1, 3, 5):
        keep = ~(fp & np.isin(cell, top[:k]))
        split["without_top_cells"][str(k)] = dict(n=int((~keep).sum()), gap=ranked_ap(cand["sm"][keep], matched[keep], n_labels)
                                                  - ranked_ap(cand["s2"][keep], matched[keep], n_labels))
    result["gap_split"] = split
    result["by_recording"] = by_recording(cand, meta)
    result["mean_score"] = {name: dict(stage2=float(cand["s2"][mask].mean()), whole=float(cand["sm"][mask].mean()), n=int(mask.sum()))
                            for name, mask in (("person", matched), ("beside a person", cand["beside"]),
                                               ("on no one", fp & ~cand["beside"]), ("false positive in a gap", cand["gap"]))
                            if mask.any()}
    return result


def report(result: Dict[str, object], printed_shares: Sequence[str] = ("0.1", "1")) -> None:
    """The reading on the console; the JSON holds every share."""
    print(f"{result['dataset']} {result['partition']} {result['split']}: {result['frames']} frames; AP stage 2 "
          f"{result['ap']['stage2']:.2%}, whole {result['ap']['whole']:.2%}; peak F1 {result['peak_f1']['stage2']:.2%} -> "
          f"{result['peak_f1']['whole']:.2%}; {result['coasting_reports']} coasting reports", flush=True)
    hp = result["head_precision"]
    print(f"head precision (top share x {result['labels']} labels): "
          + "; ".join(f"{s} {hp['stage2'][s]:.1%} -> {hp['whole'][s]:.1%}" for s in hp["stage2"]), flush=True)
    for share in printed_shares:
        h = result["heads"][share]
        print(f"top {h['k']} ({share} x labels): the memory lifts {h['lifted_fp']['n']} false positives in and drops "
              f"{h['dropped_tp']['n']} people out", flush=True)
        for name in ("lifted_fp", "dropped_tp", "fp_whole", "fp_stage2", "person_whole"):
            p = h[name]
            print(f"  {name} ({p['n']} of {p['base_n']}):", flush=True)
            for column, cats in p.items():
                if isinstance(cats, dict):
                    print(f"    {column}: " + ", ".join(f"{c} {v['share']:.0%} (base {v['base']:.0%})" for c, v in cats.items()), flush=True)
        for name, c in h["room_cells"].items():
            print(f"  room cells of {ROOM_CELL_M:g} m, {name}: {c['cells']} cells, the largest 5 hold {c['top_share']:.0%}: "
                  + ", ".join(f"rec {t['recording']} ({t['x']:.2f}, {t['y']:.2f}) {t['n']}" for t in c["top"]), flush=True)
    for column, cats in result["by_category"].items():
        print(f"by {column}: n, precision, mean score person / false positive, stage 2 -> whole", flush=True)
        for c, v in cats.items():
            print(f"    {c}: {v['n']}, {v['precision']:.0%}, {v['stage2']['person']:.3f} / {v['stage2']['false_positive']:.3f} -> "
                  f"{v['whole']['person']:.3f} / {v['whole']['false_positive']:.3f}", flush=True)
    for name, m in result["mean_score"].items():
        print(f"  mean score, {name} ({m['n']}): stage 2 {m['stage2']:.3f} -> whole {m['whole']:.3f}", flush=True)
    g = result["gap_split"]
    print(f"ranked AP (one fixed pairing) {g['ranked_ap']['stage2']:.2%} -> {g['ranked_ap']['whole']:.2%}: the memory's gap "
          f"{g['gap'] * 100:+.2f} pp", flush=True)
    for column, cats in g["people"].items():
        print(f"  carried by the people, by {column}: " + "; ".join(f"{c} ({v['n']}) {v['gap'] * 100:+.2f}" for c, v in cats.items()), flush=True)
    for column, cats in g["without_false_positives"].items():
        print(f"  left without the false positives, by {column}: " + "; ".join(f"{c} ({v['n']}) {v['gap'] * 100:+.2f}" for c, v in cats.items()), flush=True)
    print("  left without the false positives in the memory's top room cells: "
          + "; ".join(f"top {k} ({v['n']}) {v['gap'] * 100:+.2f}" for k, v in g["without_top_cells"].items()), flush=True)
    if result.get("by_recording"):
        print(f"by recording, at 1-3 m on slots of {AGE_EDGES_S[-1]:g} s or more: frames, ranked-AP gap; candidates, share on a "
              f"person; people's score; false positives on no one and their score; those stage 2 scores >= {PERSON_LIKE:g} "
              "per 1000 frames and their score (stage 2 -> whole)", flush=True)
        for row in result["by_recording"]:
            o = row["old_slot"]
            p, f, like = o["person"], o["fp_on_no_one"], o["person_like"]
            print(f"  {row['recording']}: {row['frames']}, {row['ranked_ap']['gap'] * 100:+.2f} pp; {o['n']}, {o['precision']:.0%}; "
                  f"{p['stage2']:.3f} -> {p['whole']:.3f}; {f['n']}, {f['stage2']:.3f} -> {f['whole']:.3f}; "
                  f"{like['n']} = {like['per_1000_frames']:.1f}, {like['stage2']:.3f} -> {like['whole']:.3f}", flush=True)


def main(argv=None) -> int:
    from train_takheliped import DATASETS, PARTITIONS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path)
    ap.add_argument("--memory", type=Path)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="sixth-sense",
                    help="any dataset; on Sixth-Sense the crop on its default labels (OptiTrack on test), the crop on the head "
                         "camera's tracker everywhere, the full circle against OptiTrack (test only, no --other-labels), or "
                         "the full circle read inside the camera's window on either source (no --other-labels)")
    ap.add_argument("--frog-mode", choices=PARTITIONS, default="official", help="the partition")
    ap.add_argument("--split", choices=("train", "val", "test"), default="test",
                    help="train is read as the memory trained on it: out of fold, from its own fold networks, when it trained so")
    ap.add_argument("--other-labels", choices=("optitrack", "sensor"), default=None,
                    help="also read the other label source on the same frames (OptiTrack exists on the test recording only)")
    ap.add_argument("--max-streams", type=int, default=32)
    ap.add_argument("--from-table", type=Path, default=None,
                    help="read the candidate table an earlier run wrote instead of replaying; the replay's options are then unused")
    ap.add_argument("--out", type=Path, required=True, help="the reading's JSON; a replay also writes its table beside it as .npz")
    args = ap.parse_args(argv)

    if args.from_table:
        cand, meta = load_table(args.from_table)
    else:
        if not (args.stage2 and args.memory):
            ap.error("--stage2 and --memory are needed to replay (or give --from-table)")
        if args.other_labels and not args.dataset.startswith("sixth-sense"):
            ap.error("--other-labels is Sixth-Sense's alone: no other dataset has a second label source")
        if args.dataset == CIRCLE and (args.other_labels or args.split != "test"):
            ap.error("the circle is labelled on the test recording alone, by OptiTrack alone")
        if args.dataset in WINDOW_VIEWS and args.other_labels:
            ap.error("--other-labels places the other source from the crop, in the crop's frame; the window view is in the sensor's")
        cand, meta = replay(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_table(args.out.with_suffix(".npz"), cand, meta)
    result = reading(cand, meta)
    report(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
