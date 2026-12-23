#!/usr/bin/env python3
"""An appearance embedding for the identity gallery, tried at seed 0 on JRDB (decided 2026-11-27).

The gallery (`identity_replay.relink`) hands a lost identity to the nearest newcomer within reach. Place alone cannot
tell two people who were near each other apart, and after the gallery 43% of JRDB's remaining ID switches are such
wrong inheritances. An appearance cue would choose the heir by who it looks like. Any such cue here is a **learned
embedding** (decided 2026-11-26): a small head on stage 2's decoder features at each detection -- the features the
candidate decoder averages over the beams that voted for it -- trained on JRDB's training identities.

- **Detections**: every candidate on an annotated frame, matched one to one to a labelled person within the match radius,
  carries that person's identity (`labelled_detections`). Stage 2 is the full seed-0 network the replay reads val and
  test through, so the embedding sees the feature space it will be used in.
- **Loss**: the supervised contrastive loss (Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020): every
  detection against every other in the batch, its own person's as positives. Each batch is drawn from one recording
  within `WINDOW_S` of a random detection (`sample_batch`), so its negatives are the people around at that moment, the
  ones the gallery has to tell apart.
  - Hermans et al.'s batch-hard triplet loss was tried first, hinged at 0.3 and then with its soft margin. Both
    collapsed on JRDB: every val cosine was above 0.986, then at 1.000.
  - Batch-hard mining picks the hardest positive. In a crowd that is often a candidate matched to the wrong person, and
    pulling it in pulls everything together. The contrastive loss does not mine.
- **Reading**, before the gallery uses it: verification AUC on the pairs the gallery faces (`verification_pairs`) -- an
  earlier detection and a later one in the same recording, `PAIR_GAP_S` apart and within `PAIR_NEAR_M` -- same person or
  not, on val and test, against the cosine of the raw features. Chance is 0.5.

    python appearance_embedding.py --stage2 <JRDB seed-0 step2 best> --out ../checkpoints_three_horizon/jrdb_appearance_s0

It loads three splits' candidates and JRDB's labels: run it only with no training job alive (`memory/gotchas.md`).
"""
import json
import time
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from train_takheliped import DATASETS, DEFAULT_MODE, MATCH_RADIUS_M, Split, load_split

EMBED_DIM = 32
HIDDEN = 64
#: A batch: this many identities, this many detections of each, all from one recording within this many seconds.
IDENTITIES_PER_BATCH = 16
PER_IDENTITY = 4
WINDOW_S = 10.0
#: The pairs the gallery faces: a later detection this long after an earlier one, and this near it in the room.
PAIR_GAP_S = (0.2, 3.0)
PAIR_NEAR_M = 2.0
STEPS = 3000
LEARNING_RATE = 1e-3
#: The contrastive loss's temperature, Khosla et al.'s 0.1.
TEMPERATURE = 0.1
VAL_EVERY = 250


@dataclass
class Detections:
    """Labelled detections: stage 2's decoder features `[N, C]`, the person's identity code `[N]` (one numbering per
    split), the recording `[N]`, the time `[N]` and the room-frame place `[N, 2]`."""
    features: np.ndarray
    identity: np.ndarray
    recording: np.ndarray
    time: np.ndarray
    room: np.ndarray


def _room(xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Detection-frame points (x = -r sin phi, y = r cos phi) placed in the room by the robot's pose (x, y, yaw)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    forward, left = xy[:, 1], -xy[:, 0]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * forward - s * left, pose[1] + s * forward + c * left], 1)


def labelled_detections(split: Split, labels: Dict[int, Tuple[np.ndarray, List[str]]], radius: float = MATCH_RADIUS_M) -> Detections:
    """Every person candidate of `split` on a frame of `labels` (packed frame -> people's xy and identities) matched one
    to one, by distance, to a labelled person within `radius`, with that person's identity."""
    d = split.data
    features, names, recording, stamp, room = [], [], [], [], []
    for f in sorted(labels):
        place, ids = labels[f]
        keep = d.valid[f] & (d.cls[f] == 0)
        xy = d.xy[f][keep].astype(np.float64)
        if not len(xy) or not len(ids):
            continue
        gap = np.linalg.norm(xy[:, None] - np.asarray(place, np.float64)[None], axis=-1)
        # Pairs beyond the radius cost more than any set of pairs within it, so they never displace a match.
        rows, cols = linear_sum_assignment(np.where(gap <= radius, gap, 1e6))
        near = gap[rows, cols] <= radius
        rows, cols = rows[near], cols[near]
        features.append(d.features[f][keep][rows].astype(np.float32))
        names += [ids[c] for c in cols]
        recording.append(np.full(len(rows), np.searchsorted(split.offsets, f, side="right") - 1))
        stamp.append(np.full(len(rows), float(d.time[f])))
        room.append(_room(xy[rows], d.pose[f].astype(np.float64)))
    _, identity = np.unique(np.asarray(names), return_inverse=True)
    width = d.features.shape[-1]
    return Detections(np.concatenate(features) if features else np.zeros((0, width), np.float32), identity.astype(np.int64),
                      np.concatenate(recording) if recording else np.zeros(0, np.int64),
                      np.concatenate(stamp) if stamp else np.zeros(0), np.concatenate(room) if room else np.zeros((0, 2)))


class AppearanceHead(nn.Module):
    """Stage 2's decoder features at a detection, standardised by the training set's moments, through a two-layer MLP to
    a unit vector: two detections of one person should point the same way."""

    def __init__(self, features: int, hidden: int = HIDDEN, dim: int = EMBED_DIM):
        super().__init__()
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("std", torch.ones(features))
        self.net = nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net((features - self.mean) / self.std), dim=-1)


def supervised_contrastive(embedding: torch.Tensor, identity: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    """Khosla et al.'s loss on unit vectors `[N, D]`: for each anchor, the mean over its positives of the log-softmax of
    their similarity against every other detection in the batch, at `temperature`. Anchors with no positive leave the
    mean."""
    n = len(identity)
    eye = torch.eye(n, dtype=torch.bool, device=embedding.device)
    similarity = (embedding @ embedding.T / temperature).masked_fill(eye, float("-inf"))
    log_prob = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    positive = (identity[:, None] == identity[None, :]) & ~eye
    has = positive.any(1)
    if not has.any():
        return embedding.sum() * 0.0
    mean_log = log_prob.masked_fill(~positive, 0.0).sum(1) / positive.sum(1).clamp(min=1)
    return -mean_log[has].mean()


def sample_batch(det: Detections, rng: np.random.Generator, identities: int = IDENTITIES_PER_BATCH, per_identity: int = PER_IDENTITY,
                 window_s: float = WINDOW_S) -> Optional[np.ndarray]:
    """Indices of one batch: up to `identities` people seen in one recording within `window_s` of a random detection,
    `per_identity` detections each (drawn with replacement where a person has fewer). None where only one person is there."""
    seed = int(rng.integers(len(det.identity)))
    near = np.nonzero((det.recording == det.recording[seed]) & (np.abs(det.time - det.time[seed]) <= window_s))[0]
    people = np.unique(det.identity[near])
    if len(people) < 2:
        return None
    out = []
    for person in rng.choice(people, min(identities, len(people)), replace=False):
        own = near[det.identity[near] == person]
        out.append(rng.choice(own, per_identity, replace=len(own) < per_identity))
    return np.concatenate(out)


def verification_pairs(det: Detections, rng: np.random.Generator, anchors: int = 20000, gap_s: Tuple[float, float] = PAIR_GAP_S,
                       near_m: float = PAIR_NEAR_M, per_anchor: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs (earlier i, later j, same person) as the gallery meets them: one recording, j `gap_s` after i, and within
    `near_m` of it in the room. Up to `per_anchor` partners for each of up to `anchors` earlier detections."""
    first, second, same = [], [], []
    for r in np.unique(det.recording):
        rows = np.nonzero(det.recording == r)[0]
        rows = rows[np.argsort(det.time[rows], kind="stable")]
        times = det.time[rows]
        picked = rng.choice(len(rows), min(len(rows), max(1, anchors * len(rows) // len(det.identity))), replace=False)
        for a in picked:
            lo, hi = np.searchsorted(times, times[a] + gap_s[0], "left"), np.searchsorted(times, times[a] + gap_s[1], "right")
            later = rows[lo:hi]
            later = later[np.linalg.norm(det.room[later] - det.room[rows[a]], axis=1) <= near_m]
            if len(later) > per_anchor:
                later = rng.choice(later, per_anchor, replace=False)
            first += [rows[a]] * len(later)
            second += list(later)
            same += list(det.identity[later] == det.identity[rows[a]])
    return np.asarray(first, np.int64), np.asarray(second, np.int64), np.asarray(same, bool)


def roc_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """The chance that a random positive outscores a random negative, ties counting half (Mann-Whitney)."""
    scores, positive = np.asarray(scores, np.float64), np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _pair_cosines(vectors: np.ndarray, pairs: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    i, j, _ = pairs
    a = vectors[i] / np.maximum(np.linalg.norm(vectors[i], axis=1, keepdims=True), 1e-12)
    b = vectors[j] / np.maximum(np.linalg.norm(vectors[j], axis=1, keepdims=True), 1e-12)
    return (a * b).sum(1)


def pair_auc(vectors: np.ndarray, pairs: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
    """Verification AUC of the cosine between the two detections of each pair."""
    return roc_auc(_pair_cosines(vectors, pairs), pairs[2])


def cosine_spread(vectors: np.ndarray, pairs: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Dict[str, float]:
    """How far the pairs' cosines spread: the median for the same person and for different people, and the 5th and
    95th percentiles over all. A collapsed embedding has an AUC above chance and every cosine near 1; a gallery floor is
    only meaningful inside this range."""
    cos, same = _pair_cosines(vectors, pairs), pairs[2]
    return dict(same_median=float(np.median(cos[same])), different_median=float(np.median(cos[~same])),
                all_q05=float(np.quantile(cos, 0.05)), all_q95=float(np.quantile(cos, 0.95)))


def load_head(path: Path, stage2: Path) -> AppearanceHead:
    """The head saved at `path`, refused unless it was trained on `stage2`'s features: another network's feature space
    would make its vectors noise."""
    stored = torch.load(path, map_location="cpu", weights_only=False)
    if Path(stored["stage2"]).resolve() != Path(stage2).resolve():
        raise SystemExit(f"{path} was trained on {stored['stage2']}'s features, not {stage2}'s")
    head = AppearanceHead(stored["features"], stored["hidden"], stored["dim"])
    head.load_state_dict(stored["state"])
    return head.eval()


def embed(head: AppearanceHead, features: np.ndarray, chunk: int = 65536) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        return np.concatenate([head(torch.from_numpy(features[k:k + chunk])).numpy() for k in range(0, len(features), chunk)]
                              or [np.zeros((0, head.net[-1].out_features), np.float32)])


def train_head(train: Detections, val: Detections, *, steps: int = STEPS, lr: float = LEARNING_RATE, seed: int = 0,
               log=print) -> Tuple[AppearanceHead, List[dict]]:
    """The head trained on `train`'s identities, kept at its best val verification AUC (read every `VAL_EVERY` steps)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = AppearanceHead(train.features.shape[1])
    head.mean.copy_(torch.from_numpy(train.features.mean(0)))
    head.std.copy_(torch.from_numpy(train.features.std(0) + 1e-6))
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    val_pairs = verification_pairs(val, np.random.default_rng(seed + 1))
    best, best_state, history = -1.0, None, []
    for step in range(1, steps + 1):
        batch = None
        while batch is None:
            batch = sample_batch(train, rng)
        head.train()
        loss = supervised_contrastive(head(torch.from_numpy(train.features[batch])), torch.from_numpy(train.identity[batch]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % VAL_EVERY == 0 or step == steps:
            auc = pair_auc(embed(head, val.features), val_pairs)
            history.append(dict(step=step, loss=float(loss.detach()), val_auc=auc))
            log(f"step {step}: loss {float(loss.detach()):.4f}, val verification AUC {auc:.4f}")
            if auc > best:
                best, best_state = auc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, history


def main() -> None:
    from identity_replay import jrdb_identities

    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a directory: the head and its readings")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.time()
    torch.set_num_threads(4)
    spec = DATASETS["jrdb"]
    detections = {}
    for name in ("train", "val", "test"):
        # One split at a time; only its labelled detections are kept.
        split = load_split(name, 0, args.stage2, "cpu", DEFAULT_MODE, spec)
        detections[name] = labelled_detections(split, jrdb_identities(name, spec))
        del split
        d = detections[name]
        print(f"{name}: {len(d.identity)} labelled detections of {len(np.unique(d.identity))} people, {d.features.shape[1]} features", flush=True)
    head, history = train_head(detections["train"], detections["val"], steps=args.steps, seed=args.seed,
                               log=lambda line: print(line, flush=True))
    readings = {}
    for name in ("val", "test"):
        d = detections[name]
        pairs = verification_pairs(d, np.random.default_rng(args.seed + 2))
        standardised = (d.features - head.mean.numpy()) / head.std.numpy()
        vectors = embed(head, d.features)
        readings[name] = dict(pairs=int(len(pairs[2])), same_share=float(pairs[2].mean()) if len(pairs[2]) else float("nan"),
                              auc_embedding=pair_auc(vectors, pairs), auc_raw_features=pair_auc(standardised, pairs),
                              cosines=cosine_spread(vectors, pairs))
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=head.state_dict(), features=int(head.mean.numel()), hidden=HIDDEN, dim=EMBED_DIM, stage2=str(args.stage2)),
               args.out / "appearance_head.pth")
    result = dict(stage2=str(args.stage2), seed=args.seed, steps=args.steps, loss="supervised contrastive", temperature=TEMPERATURE, window_s=WINDOW_S, pair_gap_s=PAIR_GAP_S,
                  pair_near_m=PAIR_NEAR_M, detections={k: int(len(v.identity)) for k, v in detections.items()},
                  people={k: int(len(np.unique(v.identity))) for k, v in detections.items()}, history=history, readings=readings,
                  hours=(time.time() - started) / 3600)
    (args.out / "appearance.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name, r in readings.items():
        c = r["cosines"]
        print(f"{name}: cosines same person median {c['same_median']:.3f}, different {c['different_median']:.3f}, "
              f"all from {c['all_q05']:.3f} to {c['all_q95']:.3f} (5th-95th)", flush=True)
        print(f"{name}: verification AUC {r['auc_embedding']:.4f} embedding, {r['auc_raw_features']:.4f} raw features "
              f"({r['pairs']} pairs, {r['same_share']:.1%} the same person)", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
