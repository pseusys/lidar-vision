#!/usr/bin/env python3
"""Identity over time: does the memory keep one person in one slot? (the owner's question, 2026-11-26)

Detection AP never asks it -- a found person counts whatever slot holds them -- and following a person needs nothing
else. This replays a trained detector over a test split whose labels carry identities and scores who is who:

- **the whole detector**: every reported person takes the identity of the slot behind it (`frame_identities`), so a
  person whose slot faded and was refilled, or who was handed someone else's slot, shows up as a switch;
- **SORT** on stage 2's candidates, the classical reference (`replay_sort`, ego-motion from the poses).

Each is read at its own operating point, the score threshold at peak F1 on val, and scored by `motmetrics`
(CLEAR MOT and IDF1) at 0.5 m, and by LoPF's time on target: each labelled person taken as the target at first sight,
the share of its frames on which the identity that first found it still holds it.

Identities: JRDB's `label_id`, read back from the label files (as `trajectory_predictability.py` does) and kept under
the loader's visibility rule, so the people scored are the ones AP is scored on.

Every switch is sorted by cause (`switch_kinds`). On JRDB 91% were churn -- a fresh identity picking a person up -- so
each tracker is also read through a **gallery** of identities lost a moment ago (`relink`, `Gallery`), chosen on val's
identities by IDF1 and read once on test. It relabels what the tracker reports and changes none of it.

    python identity_replay.py --dataset jrdb --stage2 <best> --memory <step3a best> --out ../results/identity_jrdb.json

It loads the split's candidates and scans: run it only with no training job alive (`memory/gotchas.md`).
"""
import json
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from train_takheliped import (DEFAULT_MODE, MATCH_RADIUS_M, _prec_rec_2d, detect_device, evaluate, evaluation_segments, load_split,
                              object_memory, replay_sort, score_detections, split_for_memory)
from takheliped.utils.drow_utils import project_cartesian_from_polar

#: A label matched to the split's own copy of it must lie this close; anything further means the two are misaligned.
SAME_PLACE_M = 1e-3
SORT_MIN_HITS = 3
#: The galleries tried on val: how near (beyond what a person could walk meanwhile) and how long a lost identity is kept.
GALLERY_RADII_M = (0.3, 0.5, 1.0)
GALLERY_KEEP_S = (1.0, 3.0, 10.0)
#: With an appearance head: a wider reach, which a look may make safe, and the look's weight and floor. The floors sit
#: inside the spread the head's cosines span on val's pairs, where a different person's median is 0.70 and the same
#: person's 0.87 (`appearance.json`). A floor of 0.5, below nearly every pair, refused nothing in the first replay.
APPEARANCE_RADII_M = (0.5, 1.0, 2.0)
APPEARANCE_WEIGHTS_M = (0.5, 2.0, 5.0)
APPEARANCE_FLOORS = (None, 0.7, 0.8)


def peak_f1_threshold(frames: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius: float = MATCH_RADIUS_M) -> float:
    """The score threshold at peak F1 over frames of (scores, xy, people), on the same curve `score_detections` reads."""
    d_s, d_xy, d_f, g_xy, g_f = [], [], [], [], []
    for f, (scores, xy, gt) in enumerate(frames):
        d_s.append(np.asarray(scores)), d_xy.append(np.asarray(xy).reshape(-1, 2)), d_f.append(np.full(len(scores), f))
        g_xy.append(np.asarray(gt).reshape(-1, 2)), g_f.append(np.full(len(gt), f))
    g_f = np.concatenate(g_f)
    recs, precs, threshs = _prec_rec_2d(np.concatenate(d_s).astype(np.float32), np.concatenate(d_xy).astype(np.float32), np.concatenate(d_f),
                                        np.concatenate(g_xy).astype(np.float32), g_f, np.full(len(g_f), radius, np.float32))
    recs, precs = np.asarray(recs, np.float64), np.asarray(precs, np.float64)
    f1 = np.where(recs + precs > 0, 2 * recs * precs / np.maximum(recs + precs, 1e-12), 0.0)
    return float(np.asarray(threshs)[int(np.argmax(f1))])


def _accumulate(frames: Sequence[tuple], threshold: float, radius: float):
    """One recording's `motmetrics` accumulator, and each integer hypothesis id's own name. Integer ids, one numbering
    per recording, because `motmetrics` stores ids in float columns under this pandas."""
    import motmetrics as mm
    acc, people, hypotheses = mm.MOTAccumulator(auto_id=True), {}, {}
    for scores, xy, hyp, gt_xy, gt_ids, *_ in frames:
        keep = np.asarray(scores) >= threshold
        hxy = np.asarray(xy, np.float64).reshape(-1, 2)[keep]
        distance = mm.distances.norm2squared_matrix(np.asarray(gt_xy, np.float64).reshape(-1, 2), hxy, max_d2=radius ** 2)
        acc.update([people.setdefault(g, len(people)) for g in gt_ids],
                   [hypotheses.setdefault(h, len(hypotheses)) for h, k in zip(hyp, keep) if k], distance)
    return acc, {number: name for name, number in hypotheses.items()}


#: How far back a swap looks: an identity that held someone else within this many frames was taken from them.
SWAP_FRAMES = 10


@dataclass(frozen=True)
class Gallery:
    """How long a lost identity is kept, and how near a newcomer must turn up to inherit it: `radius_m` plus how far a
    person could walk at `speed_mps` since it was lost. `handover` also lets a younger identity already in view take over
    one that has just gone -- two slots that were on one person -- where without it only a fresh identity inherits.

    Where the frames carry appearance vectors (`appearance_embedding.py`), the heir is the candidate with the least place
    gap plus `appearance_m` metres per unit of cosine distance from the lost identity's look, and `min_similarity`
    refuses an heir that looks less like it than that. A detection with no vector is chosen by place alone."""
    radius_m: float
    keep_s: float
    speed_mps: float = 1.5
    handover: bool = False
    appearance_m: float = 0.0
    min_similarity: Optional[float] = None


#: How far an identity's look moves towards each new detection of it: a running average over its last few.
LOOK_RATE = 0.2


def _similarity(look: Optional[np.ndarray], vector: Optional[np.ndarray]) -> Optional[float]:
    """The cosine between an identity's look and a detection's vector, or None where either is missing."""
    if look is None or vector is None or not np.isfinite(vector).all():
        return None
    return float(look @ vector / max(np.linalg.norm(look) * np.linalg.norm(vector), 1e-12))


def _followed(look: Optional[np.ndarray], vector: np.ndarray) -> np.ndarray:
    blended = vector if look is None else (1.0 - LOOK_RATE) * look + LOOK_RATE * vector
    return blended / max(np.linalg.norm(blended), 1e-12)


def _room(xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Detection-frame points (x = -r sin phi, y = r cos phi) placed in the room by the robot's pose (x, y, yaw)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    forward, left = xy[:, 1], -xy[:, 0]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * forward - s * left, pose[1] + s * forward + c * left], 1)


def relink(sequences: Sequence[Sequence[tuple]], threshold: float, gallery: Gallery) -> List[List[tuple]]:
    """The same frames (scores, xy, ids, people xy, people ids, pose, time[, appearance vectors]) with each reported
    identity relabelled causally through `gallery`: an identity reported in an earlier frame and not in this one is lost,
    and is inherited by the nearest eligible newcomer within reach -- nearest by place, plus by look where the frames
    carry vectors. Only the labels change; the detections and their scores do not."""
    out = []
    for frames in sequences:
        alias: Dict[str, str] = {}                       # raw identity -> the identity it is reported as
        seen: Dict[str, float] = {}                      # identity -> when it was first reported
        last: Dict[str, Tuple[float, np.ndarray]] = {}   # reported identity -> when and where it was last reported
        look: Dict[str, np.ndarray] = {}                 # reported identity -> its running appearance
        relinked = []
        for scores, xy, hyp, gt_xy, gt_ids, pose, t, *extra in frames:
            vectors = np.asarray(extra[0], np.float64) if extra else None
            reported = [i for i, keep in enumerate(np.asarray(scores) >= threshold) if keep]
            room = _room(xy, pose)
            for i in reported:
                seen.setdefault(hyp[i], t)
            current = {alias[hyp[i]] for i in reported if hyp[i] in alias}
            lost = [(name, when, place) for name, (when, place) in last.items() if name not in current and when < t
                    and t - when <= gallery.keep_s]
            pairs = []
            for name, when, place in lost:
                for i in reported:
                    raw = hyp[i]
                    fresh = raw not in alias
                    younger = gallery.handover and alias.get(raw) == raw and seen[raw] > seen.get(name, t)
                    if raw != name and (fresh or younger):
                        gap = float(np.linalg.norm(room[i] - place))
                        if gap <= gallery.radius_m + gallery.speed_mps * (t - when):
                            similarity = _similarity(look.get(name), None if vectors is None else vectors[i])
                            if similarity is not None and gallery.min_similarity is not None and similarity < gallery.min_similarity:
                                continue
                            cost = gap if similarity is None else gap + gallery.appearance_m * (1.0 - similarity)
                            pairs.append((cost, name, raw))
            taken_names, taken_raw = set(), set()
            for _, name, raw in sorted(pairs):
                if name in taken_names or raw in taken_raw:
                    continue
                last.pop(alias.get(raw, raw), None)
                alias[raw] = name
                taken_names.add(name), taken_raw.add(raw)
            for i in reported:
                alias.setdefault(hyp[i], hyp[i])
                seen.setdefault(alias[hyp[i]], t)
                last[alias[hyp[i]]] = (t, room[i])
                if vectors is not None and np.isfinite(vectors[i]).all():
                    look[alias[hyp[i]]] = _followed(look.get(alias[hyp[i]]), vectors[i])
            labels = [alias[h] if i in set(reported) else h for i, h in enumerate(hyp)]
            relinked.append((scores, xy, labels, gt_xy, gt_ids, pose, t, *extra))
        out.append(relinked)
    return out


def switch_kinds(sequences: Sequence[Sequence[tuple]], threshold: float, radius: float = MATCH_RADIUS_M) -> Dict[str, int]:
    """Every identity switch sorted by cause. **Unbacked**: either identity is a detection no slot backs. **Swap**: the
    new identity held someone else within `SWAP_FRAMES` frames, or the old one holds someone else now. **Churn**: a
    fresh identity picks the person up -- after a gap in which they went unmatched, or while in view."""
    kinds = dict(churn_after_gap=0, churn_in_view=0, swap=0, unbacked=0)
    for frames in sequences:
        acc, names = _accumulate(frames, threshold, radius)
        events = acc.mot_events.reset_index()
        events = events[events["Type"].isin(["MATCH", "SWITCH", "MISS"])]
        matched = events[events["Type"] != "MISS"]
        holder = {(int(f), h): o for f, h, o in zip(matched["FrameId"], matched["HId"], matched["OId"])}
        last_hyp, last_frame = {}, {}
        for f, o, h, kind in zip(events["FrameId"], events["OId"], events["HId"], events["Type"]):
            f = int(f)
            if kind == "MISS":
                continue
            if kind == "SWITCH":
                old = last_hyp.get(o)
                if ":free:" in names[h] or (old is not None and ":free:" in names[old]):
                    kinds["unbacked"] += 1
                elif any(holder.get((g, h), o) != o for g in range(f - SWAP_FRAMES, f)) or holder.get((f, old), o) != o:
                    kinds["swap"] += 1
                elif last_frame.get(o, f - 1) < f - 1:
                    kinds["churn_after_gap"] += 1
                else:
                    kinds["churn_in_view"] += 1
            last_hyp[o], last_frame[o] = h, f
    return kinds


def identity_metrics(sequences: Sequence[Sequence[tuple]], threshold: float, radius: float = MATCH_RADIUS_M) -> Dict[str, float]:
    """Who is who over recordings, each a time-ordered list of frames (scores, xy, hypothesis ids, people xy, people ids):
    the hypotheses at or above `threshold` matched to the people within `radius`. `motmetrics`' IDF1, ID switches and
    the rest, LoPF's time on target, averaged over the people and over their frames, and why the switches happen
    (`switch_kinds`)."""
    import motmetrics as mm
    accumulators, on_target, present = [], [], []
    for frames in sequences:
        acc, _ = _accumulate(frames, threshold, radius)
        accumulators.append(acc)
        events = acc.mot_events
        states = events[events["Type"].isin(["MATCH", "SWITCH", "MISS"])]
        for _, rows in states.groupby("OId"):
            matched = rows["HId"].dropna()
            target = matched.iloc[0] if len(matched) else None
            on_target.append(int((rows["HId"] == target).sum()) if target is not None else 0)
            present.append(len(rows))
    summary = mm.metrics.create().compute_many(
        accumulators, metrics=["idf1", "idp", "idr", "num_switches", "num_fragmentations", "mota", "motp", "mostly_tracked",
                               "num_unique_objects", "num_frames"], generate_overall=True).loc["OVERALL"]
    shares = np.asarray(on_target, np.float64) / np.maximum(np.asarray(present, np.float64), 1)
    return dict(idf1=float(summary["idf1"]), idp=float(summary["idp"]), idr=float(summary["idr"]),
                id_switches=int(summary["num_switches"]), fragmentations=int(summary["num_fragmentations"]),
                mota=float(summary["mota"]), motp_m=float(np.sqrt(summary["motp"])) if np.isfinite(summary["motp"]) else float("nan"),
                mostly_tracked=int(summary["mostly_tracked"]), people=int(summary["num_unique_objects"]), frames=int(summary["num_frames"]),
                time_on_target=float(shares.mean()) if len(shares) else float("nan"),
                time_on_target_frames=float(np.sum(on_target) / max(np.sum(present), 1)), threshold=float(threshold),
                switches=switch_kinds(sequences, threshold, radius))


def jrdb_identities(split: str, spec) -> Dict[int, Tuple[np.ndarray, List[str]]]:
    """Each annotated frame's people, packed frame index -> (xy `[G, 2]`, ids), as the loader keeps them: JRDB's label ids
    attached to the extracted rows by content, then its visibility rule and the sensor's rated range."""
    from extract_jrdb import DEFAULT_SOURCE, box_polar
    from trajectory_predictability import identities
    from takheliped.datasets.jrdb_dataset import JRDB_Dataset, VISIBLE_MIN_RETURNS, VISIBLE_RADIUS_M, jrdb_laser_angles, returns_near

    ds, angles, out, offset = JRDB_Dataset(split=split, verbose=False), jrdb_laser_angles(), {}, 0
    for s, name in enumerate(ds.filenames):
        recording = Path(name).name[:-len(".bag")]
        labels = json.loads((DEFAULT_SOURCE / "labels" / "labels_3d" / f"{recording}.json").read_text())["labels"]
        stamps = json.loads((DEFAULT_SOURCE / "timestamps" / recording / "frames_pc.json").read_text())["data"]
        frame_times = {Path(f["pointclouds"][0]["url"]).name: f["timestamp"] for f in stamps}
        frames = [([b["label_id"] for b in labels[n]], box_polar(labels[n])) for n in sorted(labels, key=frame_times.__getitem__)]
        scan_ids, rows = JRDB_Dataset._load_det(name + ".wp")
        where = {int(i): r for r, i in enumerate(ds.scan_id[s])}
        for scan, row, ids in zip(scan_ids, rows, identities(rows, frames)):
            r = where[int(scan)]
            keep = (returns_near(ds.scans[s][r], angles, row, VISIBLE_RADIUS_M) > VISIBLE_MIN_RETURNS) if len(row) else np.zeros(0, bool)
            keep &= row[:, 0] <= spec.rated_range_m if len(row) else keep
            xy = np.array([project_cartesian_from_polar(rr, phi) for rr, phi in row[keep]], np.float64).reshape(-1, 2)
            out[offset + r] = (xy, [f"{recording}/{i}" for i, k in zip(ids, keep) if k])
        offset += len(ds.scans[s])
    return out


def attach(frames: Sequence[tuple], ids: Sequence[List[str]], index: Sequence[int], labels: Dict[int, Tuple[np.ndarray, List[str]]],
           split, looks: Optional[Sequence[np.ndarray]] = None) -> List[List[tuple]]:
    """Frames (scores, xy, people) with their hypothesis ids, the people's ids found by place, grouped by recording in
    time order: the sequences `identity_metrics` reads, each frame with its appearance vectors last where `looks` is
    given. A person with no labelled twin within `SAME_PLACE_M` is an error."""
    recording = np.searchsorted(split.offsets, np.asarray(index), side="right") - 1
    grouped: Dict[int, List[Tuple[int, tuple]]] = {}
    for k, ((scores, xy, gt), hyp, f, r) in enumerate(zip(frames, ids, index, recording)):
        gt = np.asarray(gt, np.float64).reshape(-1, 2)
        place, names = labels[int(f)]
        gt_ids = []
        for person in gt:
            gap = np.linalg.norm(place - person, axis=1) if len(place) else np.array([np.inf])
            if gap.min() > SAME_PLACE_M:
                raise ValueError(f"frame {f}: a person at {person} has no labelled twin (nearest {gap.min():.4f} m)")
            gt_ids.append(names[int(np.argmin(gap))])
        extra = () if looks is None else (looks[k],)
        grouped.setdefault(int(r), []).append((int(f), (scores, xy, hyp, gt, gt_ids, split.data.pose[int(f)].astype(np.float64),
                                                         float(split.data.time[int(f)]), *extra)))
    return [[frame for _, frame in sorted(rows, key=lambda row: row[0])] for _, rows in sorted(grouped.items())]


def frame_looks(head, split, frames: Sequence[tuple], index: Sequence[int]) -> List[np.ndarray]:
    """Each whole-detector frame's appearance vectors, from `split` decoded with its decoder features: the frame's
    rescored candidates come first, its valid person candidates in order, and take the head's vectors; its coasting
    reports, which no candidate backs, take NaN. A first entry off its candidate's place is an ordering error."""
    from appearance_embedding import embed

    d, out = split.data, []
    for (scores, xy, _), f in zip(frames, index):
        keep = d.valid[f] & (d.cls[f] == 0)
        vectors = embed(head, d.features[f][keep].astype(np.float32))
        if len(vectors) > len(scores) or not np.allclose(np.asarray(xy)[:len(vectors)], d.xy[f][keep], atol=1e-4):
            raise ValueError(f"frame {f}: the reported candidates are not the split's valid person candidates in order")
        out.append(np.concatenate([vectors, np.full((len(scores) - len(vectors), vectors.shape[1]), np.nan)]))
    return out


def main() -> None:
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("jrdb",), required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--streams", type=int, default=32)
    parser.add_argument("--radius", type=float, default=MATCH_RADIUS_M)
    parser.add_argument("--appearance", type=Path, help="an `appearance_embedding.py` head on this stage 2: the whole detector's "
                                                         "gallery is also chosen with the heir's look")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device, _ = detect_device()
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    head = None
    if args.appearance is not None:
        from appearance_embedding import load_head
        head = load_head(args.appearance, args.stage2)
    readings = {}
    for name in ("val", "test"):
        # One split at a time, and nothing of it kept but the light per-frame sequences: the candidates are the weight.
        split, spec = split_for_memory(name, 0, args.stage2, device, checkpoint)
        model = object_memory(checkpoint, split.data.features.shape[-1]).to(device)
        frames, ids = {}, []
        evaluate(model, split, device, 1, args.streams, evaluation_segments(split, 0, 0, 0), frames_out=frames, compute_metrics=False,
                 spec=spec, identities_out=ids)
        sort_ids, sort_index = [], []
        sort_frames = replay_sort(split, SORT_MIN_HITS, args.radius, identities_out=sort_ids, index_out=sort_index)
        labels = jrdb_identities(name, spec)
        looks = None
        if head is not None:
            # The featureless memory's split carries no decoder features, so the same candidates are read again with them.
            mode = checkpoint.get("frog_mode", checkpoint.get("args", {}).get("frog_mode", DEFAULT_MODE))
            looks = frame_looks(head, load_split(name, 0, args.stage2, device, mode, spec), frames["memory"], frames["index"])
        readings[name] = dict(memory=attach(frames["memory"], ids, frames["index"], labels, split, looks),
                              sort=attach(sort_frames, sort_ids, sort_index, labels, split),
                              ap=dict(memory=float(score_detections(frames["memory"])["ap"]), sort=float(score_detections(sort_frames)["ap"])),
                              threshold=dict(memory=peak_f1_threshold(frames["memory"]), sort=peak_f1_threshold(sort_frames)))
        del split, model, frames, sort_frames, looks
    thresholds = readings["val"]["threshold"]
    result = dict(dataset=args.dataset, stage2=str(args.stage2), memory=str(args.memory), radius_m=args.radius, sort_min_hits=SORT_MIN_HITS,
                  appearance=None if head is None else str(args.appearance), thresholds_from_val=thresholds, detection=readings["test"]["ap"],
                  galleries={})

    def chosen(tracker: str, grid: List[Gallery]) -> Tuple[Gallery, dict]:
        """The gallery of `grid` with the best IDF1 on val's identities, and the record of the choice."""
        on_val = [(identity_metrics(relink(readings["val"][tracker], thresholds[tracker], g), thresholds[tracker], args.radius)["idf1"], g)
                  for g in grid]
        best_idf1, best = max(on_val, key=lambda row: row[0])
        return best, dict(val=[dict(vars(g), idf1=v) for v, g in on_val], chosen=dict(vars(best), val_idf1=best_idf1))

    def on_test(tracker: str, gallery: Gallery) -> Dict[str, float]:
        return identity_metrics(relink(readings["test"][tracker], thresholds[tracker], gallery), thresholds[tracker], args.radius)

    for tracker in ("memory", "sort"):
        # Each gallery is chosen on val's identities by IDF1, and read once on test.
        place = [Gallery(radius, keep, handover=handover) for radius in GALLERY_RADII_M for keep in GALLERY_KEEP_S for handover in (False, True)]
        best, result["galleries"][tracker] = chosen(tracker, place)
        result[tracker] = dict(plain=identity_metrics(readings["test"][tracker], thresholds[tracker], args.radius), gallery=on_test(tracker, best))
        if tracker == "memory" and head is not None:
            looked = [Gallery(radius, keep, handover=handover, appearance_m=weight, min_similarity=floor) for radius in APPEARANCE_RADII_M
                      for keep in GALLERY_KEEP_S for handover in (False, True) for weight in APPEARANCE_WEIGHTS_M for floor in APPEARANCE_FLOORS]
            best, result["galleries"]["memory_appearance"] = chosen(tracker, looked)
            result[tracker]["gallery_appearance"] = on_test(tracker, best)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for tracker in ("memory", "sort"):
        for what in [k for k in ("plain", "gallery", "gallery_appearance") if k in result[tracker]]:
            m = result[tracker][what]
            print(f"{tracker:7s} {what:8s} IDF1 {m['idf1']:.2%}  ID switches {m['id_switches']}  time on target {m['time_on_target']:.2%} "
                  f"(frames {m['time_on_target_frames']:.2%})  MOTA {m['mota']:.2%}  switches: {m['switches']}", flush=True)
        print(f"{tracker:7s} gallery chosen on val: {result['galleries'][tracker]['chosen']}", flush=True)
    if "memory_appearance" in result["galleries"]:
        print(f"memory  gallery with appearance chosen on val: {result['galleries']['memory_appearance']['chosen']}", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
