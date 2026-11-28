#!/usr/bin/env python3
"""Online adaptation to an unseen place, from the detector's own labels (designed with the owner, 2026-11-26).

Every measured failure of this project's models is a test place unseen in training. This asks whether the detector can
adapt to such a place while it runs, with no human label, the way LoPF (Chen et al., IEEE TIM 2022) retrains its
re-identifier on the robot's own data. A test recording is played in time order through the whole detector -- stage 2
live, decoded, the memory behind it (`joint_step`) -- starting from the frozen weights, and every frame takes one small
step on that frame's self-labels:

- **static structure is background**: a return that has held one place in the room (`StaticMap`) for `window_s`
  while odometry has the robot travel `travel_m` -- so parallax, not a detector, says it is not a person;
- **in the second label arm, the memory's long, confident tracks that moved are people** (`track_positives`).

Three parts may adapt (`adapt`): stage 2's per-beam head, the memory's rescoring head, or both; `none` is the frozen
detector through the same path, the comparison every arm is read against, on the same frames after the same warm-up.

Every adapting arm of the first screen collapsed, so two more label arms check the machinery rather than adapt (owner,
2026-11-27), and both read the annotation, on annotated frames only:

- **`oracle`** is the annotation itself: annotated people are people, every other beam and candidate background. It must
  not hurt; if it does, the loop is wrong. On DROW it knows only the person class;
- **`static-clean`** is the static self-labels with every beam and candidate an annotated person covers taken out of the
  background, which separates the self-labels' noise from their one-sidedness.

The step size is the other suspect: Adam moves each parameter by about `lr` per step whatever the gradient, so a long
recording of one-sided steps drifts a head by thousands of learning rates. `--optimizer sgd` takes plain SGD, whose step
shrinks with the loss, and `--anchor` adds L2-SP's pull back to the frozen weights (Li et al., ICML 2018).

    python place_adaptation.py --memory <step3a best> --adapt both --labels static+tracks --out ../results/adapt_jrdb_both_tracks.json
    python place_adaptation.py --memory <step3a best> --adapt stage2 --labels static --optimizer sgd --lr 1e-2 --out ...

It loads the split's scans: run it only with no training job alive (`memory/gotchas.md`).
"""
import copy
import json
import time
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from train_takheliped import (DATASETS, DEFAULT_DATASET, DEFAULT_MODE, MATCH_RADIUS_M, MIN_REPORTED_SCORE, CalibrationNetwork, FrameSplit,
                              ObjectMemory, anchor_ranges, beam_heatmap, calibration_network, class_columns, compute_loss, detach_joint,
                              detect_device, focal_loss, frame_periods, joint_step, load_frames, make_targets, object_memory,
                              reads_candidate_features, recording_bounds, score_detections, stage2_training)

from sixth_sense_camera import camera_frames, in_window

ADAPTS = ("none", "stage2", "memory", "both")
#: The two self-label arms, then the two that read the annotation to check the machinery.
#: Then two that teach one window of the scan alone: a second sensor's people (Sixth-Sense's head camera), and the
#: annotation cut to the same window, their bound.
LABELS = ("static", "static+tracks", "static-clean", "oracle", "camera", "oracle-window")
ANNOTATION_LABELS = ("static-clean", "oracle")
WINDOW_LABELS = ("camera", "oracle-window")
OPTIMIZERS = ("adam", "sgd")
#: One Adam step per frame at this rate; the owner set the arms, the step size is the agent's.
LEARNING_RATE = 1e-4
WARMUP_S = 10.0
#: The static map's cell, how long a return must hold it, how far the robot must travel meanwhile, and the share of the
#: frames since it was first seen in which it must have been seen again.
STATIC_CELL_M = 0.15
STATIC_WINDOW_S = 10.0
STATIC_TRAVEL_M = 0.5
STATIC_HIT_SHARE = 0.2
#: A track positive: a slot alive this long, this sure, and this far from where it started.
TRACK_MIN_AGE_S = 3.0
TRACK_MIN_PROBABILITY = 0.9
TRACK_MIN_MOVE_M = 0.5


class StaticMap:
    """Returns that hold one place in the room. A cell is static once it was first hit `window_s` ago, has been hit in at
    least `hit_share` of the frames since, and the robot has moved `travel_m` from where it stood at that first hit --
    the parallax that tells a wall from a person standing still in front of a robot that is too."""

    def __init__(self, cell_m: float = STATIC_CELL_M, window_s: float = STATIC_WINDOW_S, travel_m: float = STATIC_TRAVEL_M,
                 hit_share: float = STATIC_HIT_SHARE):
        self.cell_m, self.window_s, self.travel_m, self.hit_share = cell_m, window_s, travel_m, hit_share
        self.cells: Dict[Tuple[int, int], list] = {}          # cell -> [first seen s, hits, robot x, robot y at first sight]
        self.period_s, self.last_t = None, None

    def _keys(self, world: np.ndarray) -> List[Tuple[int, int]]:
        return [tuple(k) for k in np.floor(np.asarray(world, np.float64).reshape(-1, 2) / self.cell_m).astype(np.int64)]

    def _static(self, record: Optional[list], t: float, robot: np.ndarray) -> bool:
        if record is None or self.period_s is None:
            return False
        held = t - record[0]
        seen_enough = record[1] >= self.hit_share * held / self.period_s
        travelled = np.hypot(robot[0] - record[2], robot[1] - record[3]) >= self.travel_m
        return held >= self.window_s and seen_enough and travelled

    def observe(self, world: np.ndarray, t: float, robot: np.ndarray) -> np.ndarray:
        """Count this frame's returns `world` `[N, 2]` at time `t` from `robot` `[2]`, and say which are static."""
        if self.last_t is not None and t > self.last_t:
            step = t - self.last_t
            self.period_s = step if self.period_s is None else 0.95 * self.period_s + 0.05 * step
        self.last_t = t
        keys = self._keys(world)
        for key in set(keys):
            record = self.cells.get(key)
            if record is None:
                self.cells[key] = [t, 1, float(robot[0]), float(robot[1])]
            else:
                record[1] += 1
        return np.array([self._static(self.cells.get(k), t, robot) for k in keys], bool)

    def query(self, world: np.ndarray, t: float, robot: np.ndarray) -> np.ndarray:
        """Which of `world` `[N, 2]` lie on static cells, without counting them as seen."""
        return np.array([self._static(self.cells.get(k), t, robot) for k in self._keys(world)], bool)


def track_positives(alive: torch.Tensor, age_s: torch.Tensor, position: torch.Tensor, origin: torch.Tensor, matched: torch.Tensor,
                    match_index: torch.Tensor, candidate_logit: torch.Tensor, cand_xy: torch.Tensor) -> np.ndarray:
    """The memory's long, confident tracks that moved, as people `[P, 2]` in the detection frame (stream 0): each is the
    candidate a slot matched this frame, where the slot is `TRACK_MIN_AGE_S` old, has moved `TRACK_MIN_MOVE_M` from
    where it started, and the memory scores the candidate at `TRACK_MIN_PROBABILITY` or more. The confidence is the
    rescored candidate's: a memory trained without its coasting head holds the slot's own logit at a constant."""
    moved = torch.linalg.vector_norm(position[0] - origin[0], dim=-1) >= TRACK_MIN_MOVE_M
    keep = alive[0] & matched[0] & (age_s[0] >= TRACK_MIN_AGE_S) & moved
    index = match_index[0][keep]
    sure = torch.sigmoid(candidate_logit[0][index]) >= TRACK_MIN_PROBABILITY
    return cand_xy[0][index[sure]].detach().cpu().numpy().astype(np.float64).reshape(-1, 2)


def _polar(xy: np.ndarray) -> np.ndarray:
    """Detection-frame xy (x = -r sin phi, y = r cos phi) back to (range, bearing)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.stack([np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(-xy[:, 0], xy[:, 1])], 1)


def beam_labels(scan: np.ndarray, angles: np.ndarray, static: np.ndarray, people_xy: np.ndarray, *, radius: float, nearest: bool,
                vote_frame: str, class_ids: Sequence[int], head: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage 2's targets from self-labels: the beams within `radius` of a tracked person are people, with their votes;
    static beams are background; every other beam leaves the loss (`ignore`). Labels are the head's columns, mapped as
    `train_calibration` maps them for every head (`head` is accepted for the reader; the mapping keeps a binary head's
    `labels > 0`)."""
    polar = _polar(people_xy)
    labels, votes = make_targets(scan, angles, {3: [tuple(p) for p in polar]}, vote_collect_radius=radius, nearest=nearest, frame=vote_frame)
    person = labels > 0
    ignore = ~(person | np.asarray(static, bool))
    return class_columns(labels, tuple(class_ids)), votes, ignore


def _near(xy: np.ndarray, people_xy: np.ndarray) -> np.ndarray:
    """Which of `xy` `[N, 2]` lie within the match radius of one of `people_xy` `[P, 2]`."""
    xy, people_xy = np.asarray(xy, np.float64).reshape(-1, 2), np.asarray(people_xy, np.float64).reshape(-1, 2)
    return (np.linalg.norm(xy[:, None] - people_xy[None], axis=-1) <= MATCH_RADIUS_M).any(1) if len(people_xy) else np.zeros(len(xy), bool)


def candidate_labels(cand_xy: np.ndarray, cand_valid: np.ndarray, people_xy: np.ndarray, on_static: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The memory's targets: a candidate within the match radius of a tracked person is a person, one on static structure
    is not, and the rest leave the loss (`mask` False)."""
    near = _near(cand_xy, people_xy)
    background = np.asarray(on_static, bool) & ~near
    return near, np.asarray(cand_valid, bool) & (near | background)


def frame_labels(kind: str, static: np.ndarray, tracks: np.ndarray, annotated: Optional[np.ndarray],
                 covered: Optional[np.ndarray], window: Optional[np.ndarray] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """One frame's background beams and people `[P, 2]` under the label arm `kind`, or None where it has nothing to teach.
    `static` and `static+tracks` are the self-labels (`static` beams, the memory's `tracks`); `static-clean` takes out of
    the static background every beam an `annotated` person `covered`, and adds no one; `oracle` is the annotation, every
    beam it does not make a person being background. The last two need an annotated frame. The window arms teach
    `window` alone: `annotated` holds its people (the camera's, or the annotation's inside it), every other beam in it
    is background, and every beam outside it leaves the loss."""
    if kind in WINDOW_LABELS:
        if window is None:
            return None
        return np.asarray(window, bool) & ~(np.zeros_like(window, bool) if covered is None else covered), np.asarray(annotated, np.float64).reshape(-1, 2)
    if kind in ANNOTATION_LABELS and annotated is None:
        return None
    if kind == "oracle":
        return np.ones_like(static, dtype=bool), np.asarray(annotated, np.float64).reshape(-1, 2)
    if kind == "static-clean":
        return static & ~covered, np.zeros((0, 2))
    return static, tracks if kind == "static+tracks" else np.zeros((0, 2))


def make_optimizer(parameters: List[torch.nn.Parameter], kind: str, lr: float) -> torch.optim.Optimizer:
    """Adam, or plain SGD (no momentum), whose step shrinks with the gradient where Adam's does not."""
    if kind not in OPTIMIZERS:
        raise ValueError(f"optimizer is one of {OPTIMIZERS}")
    return torch.optim.Adam(parameters, lr=lr) if kind == "adam" else torch.optim.SGD(parameters, lr=lr)


def adapted_parameters(net: CalibrationNetwork, memory: ObjectMemory, adapt: str) -> List[torch.nn.Parameter]:
    """What `adapt` trains: stage 2's per-beam head, the memory's rescoring head (its last layer and its gate), or both."""
    out: List[torch.nn.Parameter] = []
    if adapt in ("stage2", "both"):
        out += list(net.head.parameters())
    if adapt in ("memory", "both"):
        out += list(memory.rescore[-1].parameters())
        if isinstance(getattr(memory, "rescore_gate", None), torch.nn.Parameter):
            out.append(memory.rescore_gate)
    return out


def _world(points_robot: np.ndarray, pose: np.ndarray) -> np.ndarray:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * points_robot[:, 0] - s * points_robot[:, 1], pose[1] + s * points_robot[:, 0] + c * points_robot[:, 1]], 1)


def play(net: CalibrationNetwork, memory: ObjectMemory, split: FrameSplit, *, adapt: str, labels: str, device, labelling: dict,
         static: Optional[dict] = None, warmup_s: float = WARMUP_S, lr: float = LEARNING_RATE, class_ids: Sequence[int] = (3,),
         period_frames: int = 32, optimizer: str = "adam", anchor: float = 0.0,
         camera: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None) -> Dict[str, object]:
    """Play every recording of `split` through the whole detector from copies of the frozen `net` and `memory`, adapting
    `adapt` on the `labels` arm with `optimizer` at `lr`, plus `anchor` times the squared distance of the adapted
    parameters from their frozen values; score every annotated frame after `warmup_s`. The window arms read `camera`,
    one `(window [N], people [P, 2])` per frame of `split`. Returns the scored frames
    (`memory`, `candidates`), how many steps were taken, how far stage 2's head moved, and the label counts."""
    if adapt not in ADAPTS or labels not in LABELS:
        raise ValueError(f"adapt is one of {ADAPTS}, labels one of {LABELS}")
    angles = net.angles.cpu().numpy().astype(np.float64)
    offsets, lengths = recording_bounds(split.start)
    periods = frame_periods(split.time, offsets, lengths, period_frames)
    people_at = {int(f): i for i, f in enumerate(split.annotated)}
    frames_memory, frames_candidates = [], []
    steps, moved, counts = 0, 0.0, dict(background_beams=0, person_beams=0, labelled_candidates=0, track_people=0)
    for offset, length in zip(offsets, lengths):
        stage2, mem = copy.deepcopy(net).to(device).eval(), copy.deepcopy(memory).to(device).eval()
        for p in (*stage2.parameters(), *mem.parameters()):
            p.requires_grad_(False)
        trained = adapted_parameters(stage2, mem, adapt)
        for p in trained:
            p.requires_grad_(True)
        frozen = [p.detach().clone() for p in trained]
        step_rule = make_optimizer(trained, optimizer, lr) if trained else None
        head_before = stage2.head.weight.detach().clone()
        smap, state = StaticMap(**(static or {})), None
        start = float(split.time[offset])
        for f in range(int(offset), int(offset + length)):
            t, pose = float(split.time[f]) - start, split.poses[f].astype(np.float64)
            with torch.set_grad_enabled(step_rule is not None):
                joint, state = joint_step(stage2, mem, torch.from_numpy(split.scans[f][None]).to(device), torch.from_numpy(split.poses[f][None]).to(device),
                                          torch.from_numpy(np.asarray([periods[f]], np.float32)).to(device), state)
            if f in people_at and t >= warmup_s:
                gt = split.people_xy[people_at[f]]
                cand_p, slot_p = torch.sigmoid(joint.memory.candidate_logit[0]).detach().cpu().numpy(), torch.sigmoid(joint.memory.slot_logit[0]).detach().cpu().numpy()
                valid, xy, score = joint.cand_valid[0].cpu().numpy(), joint.cand_xy[0].cpu().numpy(), joint.cand_score[0].cpu().numpy()
                report = joint.memory.coasting[0].cpu().numpy() & (slot_p >= MIN_REPORTED_SCORE)
                slot_xy = joint.memory.slot_xy[0].detach().cpu().numpy()
                frames_candidates.append((score[valid], xy[valid], gt))
                frames_memory.append((np.concatenate([cand_p[valid], slot_p[report]]), np.concatenate([xy[valid], slot_xy[report]]), gt))
            if step_rule is None:
                state = detach_joint(state)
                continue
            # The frame's labels. The static map learns from every frame an adapting run plays.
            scan = anchor_ranges(split.scans[f], stage2.max_range_m)
            returns = scan < stage2.max_range_m - 1e-3
            world = _world(np.stack([scan * np.cos(angles), scan * np.sin(angles)], 1), pose)
            static_beams = np.zeros(len(scan), bool)
            static_beams[returns] = smap.observe(world[returns], t, pose[:2])
            slots, events = joint.memory.slots, joint.memory.events
            tracks = track_positives(slots.alive, slots.age_s, slots.position, slots.origin, events.matched, events.match_index,
                                     joint.memory.candidate_logit, joint.cand_xy) if labels == "static+tracks" else np.zeros((0, 2))
            annotated = split.people_xy[people_at[f]] if f in people_at else None
            covered, window = None, None
            if labels in WINDOW_LABELS:
                window, annotated = camera[f]
            if annotated is not None and (labels in ANNOTATION_LABELS or labels in WINDOW_LABELS):
                covered = make_targets(scan, angles, {3: [tuple(p) for p in _polar(annotated)]}, vote_collect_radius=labelling["vote_collect_radius"],
                                       nearest=labelling["nearest"], frame=stage2.vote_frame)[0] > 0
            taught = frame_labels(labels, static_beams, tracks, annotated, covered, window=window)
            if taught is None:
                state = detach_joint(state)
                continue
            background, people = taught
            counts["track_people"] += len(tracks)
            loss, labelled = torch.zeros((), device=device), False
            if adapt in ("stage2", "both"):
                beams, votes, ignore = beam_labels(scan, angles, background, people, radius=labelling["vote_collect_radius"],
                                                   nearest=labelling["nearest"], vote_frame=stage2.vote_frame, class_ids=class_ids, head=stage2.head_kind)
                if not ignore.all():
                    soft = None
                    if labelling.get("sigma_m") and len(people):
                        soft = torch.from_numpy(beam_heatmap(scan, angles, {3: [tuple(p) for p in _polar(people)]}, sigma_m=labelling["sigma_m"],
                                                             vote_collect_radius=labelling["vote_collect_radius"])).to(device).reshape(-1)
                    term, _, _ = compute_loss(joint.logit[0].reshape(-1, stage2.class_columns), joint.votes[0], torch.from_numpy(beams).to(device),
                                              torch.from_numpy(votes).to(device), soft_labels=soft, ignore=torch.from_numpy(ignore).to(device),
                                              class_norm=stage2.class_norm)
                    loss, labelled = loss + term, True
                    person = beams > 0
                    counts["background_beams"] += int((background & ~person).sum())
                    counts["person_beams"] += int(person.sum())
            if adapt in ("memory", "both"):
                cand_xy = joint.cand_xy[0].cpu().numpy()
                if labels == "oracle":
                    on_static = np.ones(len(cand_xy), bool)
                elif labels in WINDOW_LABELS:
                    on_static = in_window(cand_xy, window, angles)
                else:
                    rng, bearing = _polar(cand_xy).T
                    on_static = smap.query(_world(np.stack([rng * np.cos(bearing), rng * np.sin(bearing)], 1), pose), t, pose[:2])
                    if labels == "static-clean":
                        on_static &= ~_near(cand_xy, annotated)
                target, mask = candidate_labels(cand_xy, joint.cand_valid[0].cpu().numpy(), people, on_static)
                if mask.any():
                    loss = loss + focal_loss(joint.memory.candidate_logit[0], torch.from_numpy(target).to(device), torch.from_numpy(mask).to(device))
                    labelled = True
                    counts["labelled_candidates"] += int(mask.sum())
            if labelled:
                if anchor:
                    loss = loss + anchor * sum(((p - p0) ** 2).sum() for p, p0 in zip(trained, frozen))
                step_rule.zero_grad(set_to_none=True)
                loss.backward()
                step_rule.step()
                steps += 1
            state = detach_joint(state)
        moved += float(torch.linalg.vector_norm(stage2.head.weight.detach() - head_before))
    return dict(memory=frames_memory, candidates=frames_candidates, steps=steps, head_moved=moved, **counts)


def main() -> None:
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--memory", type=Path, required=True, help="the frozen stage 3; its stage 2 is the one it was trained behind")
    parser.add_argument("--adapt", choices=ADAPTS, required=True)
    parser.add_argument("--labels", choices=LABELS, default="static")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--warmup-s", type=float, default=WARMUP_S)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="adam")
    parser.add_argument("--anchor", type=float, default=0.0, help="L2-SP's weight on the squared distance from the frozen head")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default=None,
                        help="read this view instead of the one the memory trained on: Sixth-Sense's full circle, say")
    parser.add_argument("--stage2", type=Path, default=None, help="this stage 2 instead of the memory's own: the circle-wrapped copy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device, _ = detect_device()
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    stored = checkpoint.get("args", {})
    stage2_path = args.stage2 or Path(stored["stage2"])
    stage2_checkpoint = torch.load(stage2_path, map_location="cpu", weights_only=False)
    spec = DATASETS[args.dataset or checkpoint.get("dataset", stored.get("dataset", DEFAULT_DATASET))]
    mode = checkpoint.get("frog_mode", stored.get("frog_mode", DEFAULT_MODE))
    net = calibration_network(stage2_checkpoint, spec.angles()).to(device)
    memory = object_memory(checkpoint, net.head.in_channels if reads_candidate_features(stored) else 0).to(device)
    split = load_frames(args.split, mode, spec)
    camera = camera_frames("sensor" if args.labels == "camera" else "optitrack") if args.labels in WINDOW_LABELS else None
    if camera is not None and len(camera) != len(split.scans):
        raise SystemExit(f"the camera labels hold {len(camera)} rows and {spec.name}'s {args.split} split {len(split.scans)}: "
                         "the window arms read Sixth-Sense's one test recording, row for row")
    started = time.time()
    result = play(net, memory, split, adapt=args.adapt, labels=args.labels, device=device, labelling=stage2_training(stage2_checkpoint.get("args", {})),
                  warmup_s=args.warmup_s, lr=args.lr, class_ids=spec.class_ids, period_frames=spec.dt_average_frames,
                  optimizer=args.optimizer, anchor=args.anchor, camera=camera)
    scored = dict(memory=score_detections(result["memory"]), candidates=score_detections(result["candidates"]))
    out = dict(dataset=spec.name, partition=mode, split=args.split, memory_checkpoint=str(args.memory), stage2=str(stage2_path),
               adapt=args.adapt, labels=args.labels, optimizer=args.optimizer, lr=args.lr, anchor=args.anchor, warmup_s=args.warmup_s,
               steps=result["steps"], head_moved=result["head_moved"], background_beams=result["background_beams"],
               person_beams=result["person_beams"], labelled_candidates=result["labelled_candidates"], track_people=result["track_people"],
               hours=(time.time() - started) / 3600,
               test={k: {m: float(v) for m, v in r.items() if np.isscalar(v)} for k, r in scored.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{spec.name} adapt={args.adapt} labels={args.labels} {args.optimizer} lr={args.lr:g} anchor={args.anchor:g}: whole detector AP {scored['memory']['ap']:.2%}, stage 2 "
          f"{scored['candidates']['ap']:.2%}, {result['steps']} steps; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
