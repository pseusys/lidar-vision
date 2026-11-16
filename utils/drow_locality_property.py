#!/usr/bin/env python3
"""Which property of DROW makes locality matter? Our stage 2 against the cutout, scored per bin of each candidate.

Our stage 2 fits DROW's training recordings (63.6% train AP) and reaches its test recordings at 29.5%; DROW3's cutout,
retrained here on the same frames, scores 66.5% / 63.2%. A cutout sees one depth-normalised metre around each beam and
our network sees most of the scan, so the question is which property of DROW makes the wide view a liability. Three
candidates, each measured where it can separate the two models (`TODO.md` item 102):

1. **Scene novelty.** Each test frame's distance to the nearest *training* scan, as the mean absolute difference of
   coarse sector medians (the room's shape, which a person a few beams wide barely moves) over small rotations. The
   same distance for FROG says whether FROG's test ever leaves the familiar range at all.
2. **Look-alike objects.** Whether a wheelchair or a walker is within a metre of a person in the frame.
3. **Repeated backgrounds.** Train AP per kind of training recording -- driving, the lunch room, staged with the robot
   stationary, turning in place -- for both models: memorising shows as our stage 2 far above the cutout where the
   background never changes.

**What would name the property, written before the run.** A cause makes our deficit to the cutout grow along it while
the cutout stays roughly flat: our AP falling across the novelty quartiles with the cutout's level says the wide view
fails on unseen scenes; a deficit concentrated where look-alikes stand next to people says the wide view cannot tell
them apart; our train AP towering over the cutout's on the stationary recordings says repetition is what is learnt.

**The second pass, added after the first** found the deficit flat at ~30 pp in every novelty and look-alike bin, and
what looked like FROG's test scenes at distance zero from its training ones -- a ROCm `cdist` fault, which reading 5 is
what caught (`memory/gotchas.md`):

4. **Ranking within a frame against ranking across frames.** Pooled AP puts every frame's detections on one scale;
   `top_k_hits` asks only whether each frame's own best detections are its people, and AP over the frames with a person
   in them drops the scans with nobody there. Near the cutout within frames and far below it pooled says our scores do
   not compare between scans; AP per test recording reads the same at the scale of a whole recording.
5. **Whether FROG's zero is real.** The share of descriptor sectors at the clip, the distance again at the sensor's
   30 m, and the share of test scans found byte for byte in train.
6. **Whether 4's gap is DROW's.** The same readings for our FROG stage 2 on FROG test, every 5th annotated frame (its
   80.89%): pooled AP over within-frame hits at 0.75 or more says DROW's, 0.60 or less a trait of our model that FROG's
   test tolerates, written before the run (`TODO.md` row 102).

7. **What moves our score level** (`score-level`): per populated DROW test scan, the rank correlation of model-free
   scan statistics with each model's top false positive and mean true positive, and each statistic's quartiles on DROW
   train and FROG test. It found no statistic that moves ours and not the cutout's, and one pair that separates the
   splits: DROW test's returns are close (median 1.74 m against DROW train's 4.33 m).
8. **Geometry inside DROW test** (`geometry`): AP per bin of where a scan's median return range falls in DROW train's.
   Almost every test scan is in the bottom bin, so it could not reach the familiar regime.
9. **Geometry on DROW val** (`val-geometry`), which spans both regimes, with and without val's sister segments of train
   recordings, and per bin the readings no person-free scan moves. Prediction written before the run: geometry is the
   trigger if ours' deficit in the top bin is at most half the bottom bin's in both scopes.

10. **The geometry partitions** (`partitions`, `TODO.md` row 106): each partition's stage-2 seeds scored on their own
    partition's train and test, and the verdict by the rule written before any of them trained.
11. **Item 104's arms** (`arms`): the scan-normalised range and the local level beside the headline at the same seeds,
    read the same way on official DROW.
12. **The person's range** (`ranges`, item 107): where each split's people stand, and AP per band of range for our stage 2
    and the cutout on official DROW and `geometry-balanced`, and ours on FROG.
13. **Context dropout and the learning curve over places** (`residual`, item 107), each run on its own partition, with
    range bands, and train against test by range for the headline and the cutout.
14. **Context removal at inference** (`context`, item 107): each person's score with everything outside 0.75 m of them
    blanked, against the intact scan's, by range band, our DROW and FROG stage 2s.
15. **The per-beam norm** (`norm`, item 107 (f)): stage 2 normalised per beam as ConvNeXt is, against the scan-wide
    GroupNorm, on DROW by range and train against test, and FROG's cost against a control trained the same way.
16. **The receptive field** (`field`, item 107 (g)): the per-beam norm at 180, 104 and 58 beams of field against its
    256, read the same way.
17. **DROW test part by part** (`parts`, the owner's method): people per scan, scan geometry, look-alikes, range, every
    run's AP per part as a share of the cutout's.
18. **FROG's cost of a smaller field** (`frog-field`, item 107 (i)): FROG's own test pass for both norms and the per-beam
    norm at kernel 5 and kernel 3.
19. **The two DROW follow-ups** (`followups`, rows 109 and 110): the multi-class head on the new stage 2, and the new
    stage 2 on `geometry-balanced` against the cutout trained there, train / test and part by part.
20. **FROG end to end** (`freeze`, row 108): candidates and whole detector for the frozen seeds and the per-beam norm at
    kernel 5 through the same pipeline.
21. **The softmax multi-class head, scored as its softmax probability** (`multiclass`, row 109): `drow_softmax_k5`,
    trained with the person score fixed (`CHANGELOG.md`, 2026-11-13), against the binary head, train / test and part by
    part. Until that fix it read `drow_multiclass_k5_long`, whose numbers are withdrawn.
22. **Where averaging puts each stage 2** (`averaging`, row 114): the val-best checkpoint, the standard window menu's
    val choice and a menu of the same widths centred on the run's own val-best epoch, on val and on test -- FROG's
    frozen and per-beam stage 2s, DROW's old and per-beam ones.
23. **Both heads on the per-beam stage 2** (`heads`): five seeds of each on official DROW, two on `geometry-balanced`,
    train / test and part by part against the cutout trained on each partition.
24. **DROW end to end** (`drow-stage3`): stage 3 at the frozen recipe on the old norm, the per-beam norm and the
    per-beam norm with the softmax head, each stage 2 averaged by `average_checkpoints.py --val-chosen`.

    python drow_locality_property.py
    python drow_locality_property.py --readings drow-test frog-ranking --out ../results/drow_locality_ranking.json
    python drow_locality_property.py --readings val-geometry --out ../results/drow_val_geometry.json
    python drow_locality_property.py --readings partitions --out ../results/drow_partitions.json
    python drow_locality_property.py --readings arms --out ../results/drow_locality_arms.json
    python drow_locality_property.py --readings ranges --out ../results/drow_ranges.json
    python drow_locality_property.py --readings residual --out ../results/drow_residual.json
    python drow_locality_property.py --readings context --out ../results/drow_context.json
    python drow_locality_property.py --readings norm --out ../results/drow_norm.json
    python drow_locality_property.py --readings field --out ../results/drow_field.json
    python drow_locality_property.py --readings parts --out ../results/drow_parts.json
    python drow_locality_property.py --readings frog-field --out ../results/frog_field.json
    python drow_locality_property.py --readings followups --out ../results/drow_followups.json
    python drow_locality_property.py --readings freeze --out ../results/frog_freeze_k5.json
    python drow_locality_property.py --readings multiclass --out ../results/drow_softmax_k5.json
    python drow_locality_property.py --readings averaging --out ../results/stage2_averaging.json
    python drow_locality_property.py --readings heads --out ../results/drow_heads_k5.json
    python drow_locality_property.py --readings drow-stage3 --out ../results/drow_stage3_k5.json
"""

import re
from argparse import ArgumentParser, RawDescriptionHelpFormatter
import json
from json import dumps
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from average_checkpoints import VAL_FRAMES, WINDOWS, average_window, placed_windows, window_members
from check_drow_scoring import detections_by_frame
from duration_curve import checkpoints
from evaluate import _load_dataset, eval_nn_model
from takheliped.datasets.drow_partitions import ENCLOSED_M
from takheliped.utils.drow_utils import project_cartesian_from_polar
from train import detect_device
from train_takheliped import (DROW, FROG, MATCH_RADIUS_M, EVAL_BATCH, FrameSplit, calibration_frames, calibration_network,
                              evaluate_calibration, frames_from_dataset, keep_window, load_frames, recording_bounds,
                              score_detections)

_HERE = Path(__file__).parent
CHECKPOINTS = _HERE.parent / "checkpoints_three_horizon"
#: The headline stage 2's two seeds, and DROW3 retrained here on DR-SPAAM's recipe (`TODO.md` item 92).
OURS = {"ours_s0": CHECKPOINTS / "drow_stage2_s0" / "step2_calibration.best.pth",
        "ours_s1": CHECKPOINTS / "drow_headline_s1" / "step2_calibration.best.pth"}
CUTOUT = _HERE.parent / "checkpoints_drow" / "drow_t1_drspaam_recipe.pth"
#: The same recipe on `geometry-balanced` (item 106's phase 2).
CUTOUT_BALANCED = _HERE.parent / "checkpoints_drow" / "drow_t1_drspaam_recipe_geometry_balanced.pth"
#: Reading 12's bands of the person's range: DROW test's median person stands at 2.76 m, its train's at 4.51 m.
RANGE_EDGES_M = (0.0, 2.0, 3.0, 5.0, 10.0, 30.0)
#: Reading 13's runs (`queue_drow_residual.py` trains them): each with the partition it trained on, two seeds.
RESIDUAL_SEEDS = (0, 1)
#: Reading 14's context probe: the half-width of the arc a person keeps around them, the rest blanked.
PROBE_ARC_M = 0.75
#: Reading 15's runs (`queue_drow_norm.py` trains the new ones): the per-beam norm against the scan-wide one, two seeds.
NORM_SEEDS = (0, 1)
NORM_RUNS = {name: [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in NORM_SEEDS]
             for name in ("drow_default_radii", "drow_position_norm", "frog_scan_norm", "frog_position_norm")}
#: Reading 16's runs (`queue_drow_field.py`): the per-beam norm at three receptive fields, 180 / 104 / 58 beams against the
#: headline shape's 256, two seeds each, beside the per-beam norm at the headline shape.
FIELD_RUNS = {name: [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in NORM_SEEDS]
              for name in ("drow_position_norm", "drow_field_k5", "drow_field_k3", "drow_field_k3_small")}
#: Reading 17's runs: the headline, the per-beam norm and its three smaller fields, two seeds each.
PARTS_RUNS = {"drow_default_radii": NORM_RUNS["drow_default_radii"], **FIELD_RUNS}
CROWDING_BINS = ("no person", "one person", "2-3 people", "4 or more")
#: Reading 18's FROG runs (`queue_frog_field.py` trains the two new ones): both norms, and the per-beam norm at two fields.
FROG_FIELD_RUNS = {name: [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in NORM_SEEDS]
                   for name in ("frog_scan_norm", "frog_position_norm", "frog_field_k5", "frog_field_k3")}
#: Reading 19's runs (`queue_position_norm_k5.py` trains the new ones): the per-beam norm at kernel 5 with the multi-class
#: head on official DROW, and on `geometry-balanced`, beside the binary head on official and the old stage 2 on the partition.
FOLLOWUP_RUNS = {name: [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in NORM_SEEDS]
                 for name in ("drow_field_k5", "drow_multiclass_k5", "drow_geometry_balanced", "drow_balanced_k5",
                              "drow_multiclass_k5_long", "drow_softmax_k5")}
#: Reading 20's stage-3 runs: the frozen detector's three seeds, and the same pipeline on the per-beam norm at kernel 5.
FREEZE_SEEDS = (0, 1, 2)
FREEZE_RUNS = {"frozen": [CHECKPOINTS / f"a71_freeze_s{s}" for s in FREEZE_SEEDS],
               "per_beam_norm_k5": [CHECKPOINTS / f"frog_k5_freeze_s{s}" for s in FREEZE_SEEDS],
               "per_beam_norm_k5_val_chosen": [CHECKPOINTS / f"frog_k5_val_chosen_freeze_s{s}" for s in FREEZE_SEEDS]}
#: Reading 24's stage-3 runs on DROW, each on its stage 2's `--val-chosen` checkpoint, keyed by the stage-2 run.
DROW_STAGE3_SOURCES = {"scan_norm": "drow_default_radii", "per_beam_norm_k5": "drow_field_k5",
                       "per_beam_norm_k5_softmax": "drow_softmax_k5"}
DROW_STAGE3_RUNS = {name: [CHECKPOINTS / f"{source}_stage3_s{s}" for s in NORM_SEEDS] for name, source in DROW_STAGE3_SOURCES.items()}
#: Reading 23: the per-beam stage 2's two heads, five seeds on official DROW and two on `geometry-balanced`.
HEAD_SEEDS = (0, 1, 2, 3, 4)
HEAD_RUNS = {name: [CHECKPOINTS / f"{name}_s{s}" / "step2_calibration.best.pth" for s in HEAD_SEEDS]
             for name in ("drow_field_k5", "drow_softmax_k5")}
BALANCED_HEAD_RUNS = {name: [CHECKPOINTS / f"{name}_s{s}" / "step2_calibration.best.pth" for s in NORM_SEEDS]
                      for name in ("drow_balanced_k5", "drow_balanced_softmax_k5")}
RESIDUAL_RUNS = {name: (mode, [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in RESIDUAL_SEEDS])
                 for name, mode in (("drow_default_radii", "official"), ("drow_context_dropout", "official"),
                                    ("drow_places_50", "official-places-50"), ("drow_places_25", "official-places-25"))}
#: Our FROG stage 2 whose train and test AP (93.66% / 80.89%) item 96 measured, and the stride that 80.89% is at.
OURS_FROG = CHECKPOINTS / "a69_no_aggregator_s0" / "step2_calibration.best.pth"
FROG_TEST_STRIDE = 5
#: Reading 22's stage 2s, as run directories since averaging reads their periodic checkpoints: on FROG the frozen
#: detector's three (each `a71_freeze_s*` stored which) and the per-beam norm at kernel 5, on DROW the per-beam norm
#: against the old norm at DROW's own radii.
AVERAGING_RUNS = {"frog": {"frozen": [CHECKPOINTS / n for n in ("a71_soft_label_s0", "a72_soft_s1", "a72_soft_s2")],
                           "per_beam_norm_k5": [CHECKPOINTS / f"frog_field_k5_s{s}" for s in FREEZE_SEEDS]},
                  "drow": {"old_norm": [CHECKPOINTS / f"drow_default_radii_s{s}" for s in NORM_SEEDS],
                           "per_beam_norm_k5": [CHECKPOINTS / f"drow_field_k5_s{s}" for s in NORM_SEEDS]}}
READINGS = ("novelty", "drow-test", "drow-train", "frog-ranking", "score-level", "geometry", "val-geometry", "partitions", "arms",
            "ranges", "residual", "context", "norm", "field", "parts", "frog-field", "followups", "freeze", "multiclass",
            "averaging", "heads", "drow-stage3")
#: Reading 10's stage-2 runs, one directory per geometry partition and seed (`queue_drow_partitions.py` trains them), and
#: the rule written into `TODO.md` row 106 before any of them ran.
PARTITION_SEEDS = (0, 1)
PARTITION_RUNS = {mode: [CHECKPOINTS / f"drow_{mode.replace('-', '_')}_s{seed}" / "step2_calibration.best.pth" for seed in PARTITION_SEEDS]
                  for mode in ("geometry-balanced", "geometry-shifted")}
PARTITION_RULE = dict(balanced_ratio=1.4, balanced_comparability=0.80, shifted_ratio=1.8, shifted_comparability=0.72)
#: Reading 11: item 104's two arms (`queue_drow_locality_arms.py` trains them) and the headline at the same two seeds.
ARM_SEEDS = (0, 1)
ARM_RUNS = {name: [CHECKPOINTS / f"{name}_s{seed}" / "step2_calibration.best.pth" for seed in ARM_SEEDS]
            for name in ("drow_default_radii", "drow_scan_norm", "drow_local_level")}
#: The rule for reading 7, written before its run (`TODO.md` row 102): a statistic moves our level at |rho| >= 0.3 for
#: both seeds with the cutout under half of ours, and is the property if DROW test's median also leaves the
#: interquartile range of both DROW train and FROG test.
LEVEL_RHO = 0.3
LEVELS = ("fp_top", "tp_mean")
#: Reading 8's bins: where a DROW test scan's median return range falls in DROW train's distribution.
GEOMETRY_PERCENTILES = (10, 25)
GEOMETRY_BINS = ("under DROW train's p10", "DROW train's p10-p25", "DROW train's p25 or above")
GEOMETRY_STATS = ("returns_within_10m", "median_range_m")
#: The descriptor: 2.5 deg sectors of ranges clipped at FROG's 10 m annotation limit, so both datasets are read alike.
SECTOR_DEG = 2.5
CLIP_M = 10.0
#: The second clip, at both sensors' rated range, so a scene beyond 10 m is told apart from another.
CLIP_WIDE_M = 30.0
#: Rotations tried when matching a scene, either way: 4 sectors, 10 deg.
MAX_SHIFT = 4
#: Every Nth scan of a training split goes into the bank of scenes seen; DROW at 12.7 Hz, FROG at 40 Hz.
BANK_STRIDE = {"drow": 5, "frog": 15}
#: Every Nth annotated FROG test frame is a query; FROG annotates every scan.
FROG_QUERY_STRIDE = 10
CONFUSER_M = 1.0
NOVELTY_BINS = ("novelty q1", "novelty q2", "novelty q3", "novelty q4")
CONFUSER_BINS = ("look-alike within 1 m of a person", "look-alike in frame, none near a person", "no look-alike")
RECORDING_KINDS = ("driving", "lunch", "stationary", "turning")


def scan_descriptor(scans: np.ndarray, spacing_deg: float, sector_deg: float = SECTOR_DEG, clip_m: float = CLIP_M) -> np.ndarray:
    """Scans `[F, N]` as the median range of each `sector_deg` sector, every reading clipped at `clip_m` and a missing
    one read as the clip: the room's coarse shape, which a person a few beams wide barely moves."""
    per = max(1, round(sector_deg / spacing_deg))
    n = scans.shape[1] // per * per
    r = np.asarray(scans[:, :n], np.float32)
    r = np.where(np.isfinite(r) & (r > 0), np.minimum(r, clip_m), clip_m)
    return np.median(r.reshape(len(r), n // per, per), axis=2)


def nearest_distance(query: np.ndarray, bank: np.ndarray, max_shift: int, device, chunk: int = 512) -> np.ndarray:
    """Each query descriptor's mean absolute difference, in metres, to its closest bank descriptor, over rotations of up
    to `max_shift` sectors either way, each compared on the sectors the two share.

    Explicit differences in `chunk` x `chunk` blocks, not `torch.cdist`: on this machine's ROCm build `cdist(p=1)`
    returns wrong distances, most of them zero, from a few thousand query rows on (`memory/gotchas.md`)."""
    q_all = torch.as_tensor(np.asarray(query, np.float32), device=device)
    b_all = torch.as_tensor(np.asarray(bank, np.float32), device=device)
    sectors = q_all.shape[1]
    best = torch.full((len(q_all),), float("inf"), device=device)
    for k in range(-max_shift, max_shift + 1):
        q_k = q_all[:, max(0, k):sectors + min(0, k)]
        b_k = b_all[:, max(0, -k):max(0, -k) + q_k.shape[1]]
        for qs in range(0, len(q_k), chunk):
            q = q_k[qs:qs + chunk, None, :]
            for bs in range(0, len(b_k), chunk):
                d = (q - b_k[None, bs:bs + chunk]).abs().mean(dim=2).min(dim=1).values
                best[qs:qs + chunk] = torch.minimum(best[qs:qs + chunk], d)
    return best.cpu().numpy().astype(np.float64)


def confuser_bins(people_xy: Sequence[np.ndarray], others_xy: Sequence[np.ndarray], radius: float = CONFUSER_M) -> np.ndarray:
    """Per frame: 0 if a wheelchair or walker stands within `radius` of a person, 1 if one is in the frame but near
    nobody, 2 if there is none."""
    out = np.full(len(people_xy), 2, np.int64)
    for i, (people, others) in enumerate(zip(people_xy, others_xy, strict=True)):
        if not len(others):
            continue
        near = len(people) and np.linalg.norm(np.asarray(people)[:, None] - np.asarray(others)[None], axis=-1).min() < radius
        out[i] = 0 if near else 1
    return out


def ap_by_bin(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], bins: np.ndarray, names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """`score_detections` over each bin's frames alone, keyed by the bin's name; a bin nobody stands in has no AP."""
    out = {}
    for i, name in enumerate(names):
        part = [f for f, b in zip(frames, bins, strict=True) if b == i]
        out[name] = score_detections(part) if sum(len(g) for _, _, g in part) else dict(ap=float("nan"), frames=len(part), people=0)
    return out


def crowding_bins(people_xy: Sequence[np.ndarray]) -> np.ndarray:
    """Per scan, `CROWDING_BINS`' index: nobody, one person, two or three, four or more."""
    counts = np.array([len(np.asarray(p).reshape(-1, 2)) for p in people_xy])
    return np.digitize(counts, (1, 2, 4))


def top_k_hits(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius: float = MATCH_RADIUS_M) -> float:
    """Of the people in frames that have any, the share found by their own frame's `k` best detections, `k` the frame's
    number of people, each detection taking the nearest person within `radius` that no better detection took: ranking
    inside the frame alone, which no per-scene score offset can move."""
    hits = people = 0
    for scores, xy, gt in frames:
        if not len(gt):
            continue
        gt = np.asarray(gt, np.float64)
        people += len(gt)
        free = np.ones(len(gt), bool)
        for j in np.argsort(-np.asarray(scores), kind="stable")[:len(gt)]:
            d = np.where(free, np.linalg.norm(gt - xy[j], axis=1), np.inf)
            i = int(d.argmin())
            if d[i] <= radius:
                free[i] = False
                hits += 1
    return hits / people if people else float("nan")


def ranking_summary(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Dict[str, float]:
    """Pooled AP over every frame, pooled AP over the frames with a person in them, and `top_k_hits`. What separates the
    first two is confident detections on scans with nobody there; what separates the last two is how scores compare
    between scans that do have people."""
    populated = [f for f in frames if len(f[2])]
    return dict(pooled_ap=score_detections(frames)["ap"], populated_ap=score_detections(populated)["ap"],
                top_k_hits=top_k_hits(frames), frames=len(frames), person_free=len(frames) - len(populated))


def scan_levels(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius: float = MATCH_RADIUS_M) -> Tuple[np.ndarray, np.ndarray]:
    """Per scan, the mean score of its true positives and the highest score of its false positives (NaN where it has
    none), each detection in score order taking the nearest person within `radius` that no better detection took."""
    tp_mean, fp_top = np.full(len(frames), np.nan), np.full(len(frames), np.nan)
    for f, (scores, xy, gt) in enumerate(frames):
        gt = np.asarray(gt, np.float64).reshape(-1, 2)
        free, tps, fps = np.ones(len(gt), bool), [], []
        for j in np.argsort(-np.asarray(scores), kind="stable"):
            d = np.where(free, np.linalg.norm(gt - xy[j], axis=1), np.inf) if len(gt) else np.array([np.inf])
            i = int(d.argmin())
            if d[i] <= radius:
                free[i] = False
                tps.append(scores[j])
            else:
                fps.append(scores[j])
        if tps:
            tp_mean[f] = float(np.mean(tps))
        if fps:
            fp_top[f] = float(max(fps))
    return tp_mean, fp_top


def scan_statistics(scans: np.ndarray, people_xy: Sequence[np.ndarray], spacing_deg: float, near_m: float = CLIP_M,
                    jump_m: float = 0.5) -> Dict[str, np.ndarray]:
    """Per scan, model-free: the share of beams with a return within `near_m`, those returns' median range, range
    jumps over `jump_m` between neighbouring returns per 10 degrees of field of view (clutter), and its people's count
    and mean range."""
    r = np.asarray(scans, np.float64)
    near = np.isfinite(r) & (r > 0) & (r < near_m)
    with np.errstate(invalid="ignore"):                    # inf - inf between two missing returns; masked out below
        jumps = (np.abs(np.diff(r, axis=1)) > jump_m) & near[:, 1:] & near[:, :-1]
    median = np.array([np.median(row[m]) if m.any() else np.nan for row, m in zip(r, near, strict=True)])
    return dict(returns_within_10m=near.mean(axis=1), median_range_m=median,
                jumps_per_10deg=jumps.sum(axis=1) / (r.shape[1] * spacing_deg / 10.0),
                people=np.array([len(p) for p in people_xy], np.float64),
                people_range_m=np.array([np.hypot(*np.asarray(p).T).mean() if len(p) else np.nan for p in people_xy]))


def reference_bins(values: np.ndarray, reference: np.ndarray, percentiles: Sequence[float]) -> np.ndarray:
    """Each value's bin among `reference`'s `percentiles`: 0 below the first, then one bin per edge passed. An undefined
    value -- a scan with no return in range has no median range -- reads as the open end."""
    edges = np.nanpercentile(reference, percentiles)
    return np.digitize(np.where(np.isnan(values), np.inf, values), edges)


def sister_recordings(names: Sequence[str], train_names: Sequence[str]) -> np.ndarray:
    """Whether each recording is a lettered segment (`-a`, `-b`, ...) of a recording another segment of which is in
    `train_names`: the same place, minutes apart."""
    def base(n: str) -> str:
        return re.sub(r"-[a-z]$", "", n)
    train_bases = {base(n) for n in train_names}
    return np.array([bool(re.search(r"-[a-z]$", n)) and base(n) in train_bases for n in names])


def transfer_summary(train_frames: list, test_frames: list, enclosed: np.ndarray) -> Dict[str, object]:
    """One stage 2 on one partition: train and test AP and their ratio, and the ranking readings over the test's
    enclosed scans and over the rest, `comparability` being populated AP over within-scan hits."""
    def ranking(frames):
        r = ranking_summary(frames)
        # A bin whose scans hold no hit at all has no within-scan ranking to compare against: undefined, not infinite.
        return dict(r, scans=len(frames), comparability=r["populated_ap"] / r["top_k_hits"] if r["top_k_hits"] else float("nan"))
    train_ap, test_ap = score_detections(train_frames)["ap"], score_detections(test_frames)["ap"]
    return dict(train_ap=train_ap, test_ap=test_ap, ratio=train_ap / test_ap, all=ranking(test_frames),
                enclosed=ranking([f for f, e in zip(test_frames, enclosed, strict=True) if e]),
                typical=ranking([f for f, e in zip(test_frames, enclosed, strict=True) if not e]))


def partition_verdict(balanced: Sequence[dict], shifted: Sequence[dict]) -> Dict[str, object]:
    """`TODO.md` row 106's rule, written before any run, on the means over seeds: geometry is the trigger if the balanced
    partition transfers (train/test ratio <= 1.4, enclosed comparability >= 0.80) while the shifted control reproduces the
    failure (ratio >= 1.8, enclosed comparability <= 0.72); a control that does not reproduce it says the construction
    changed things; a balanced partition that does not transfer says geometry is not the trigger."""
    def means(rows):
        return float(np.mean([r["ratio"] for r in rows])), float(np.mean([r["enclosed"]["comparability"] for r in rows]))
    (ratio_b, comp_b), (ratio_s, comp_s) = means(balanced), means(shifted)
    balanced_transfers = ratio_b <= PARTITION_RULE["balanced_ratio"] and comp_b >= PARTITION_RULE["balanced_comparability"]
    shifted_reproduces = ratio_s >= PARTITION_RULE["shifted_ratio"] and comp_s <= PARTITION_RULE["shifted_comparability"]
    verdict = ("the construction, not the geometry" if not shifted_reproduces else
               "geometry is the trigger" if balanced_transfers else "geometry is not the trigger")
    return dict(verdict=verdict, balanced=dict(ratio=ratio_b, enclosed_comparability=comp_b, transfers=balanced_transfers),
                shifted=dict(ratio=ratio_s, enclosed_comparability=comp_s, reproduces=shifted_reproduces))


def score_runs(mode: str, runs: Mapping[str, Sequence[Path]], device) -> Dict[str, list]:
    """Every stage-2 checkpoint in `runs` scored on partition `mode`'s train and test by `transfer_summary`, keyed as
    `runs` is; the partition is loaded once for all of them."""
    train, test = load_frames("train", mode, DROW), load_frames("test", mode, DROW)
    enclosed = scan_statistics(test.scans[test.annotated], test.people_xy, DROW.spacing_deg)["median_range_m"] < ENCLOSED_M
    out = {}
    for name, paths in runs.items():
        out[name] = []
        for path in paths:
            net = calibration_network(torch.load(path, map_location="cpu"), DROW.angles()).to(device)
            r = transfer_summary(calibration_frames(net, train, np.arange(len(train.annotated)), device, EVAL_BATCH),
                                 calibration_frames(net, test, np.arange(len(test.annotated)), device, EVAL_BATCH), enclosed)
            out[name].append(r)
            print(f"{mode} {path.parent.name}: train AP {r['train_ap']:.2%}  test AP {r['test_ap']:.2%}  ratio {r['ratio']:.2f}  "
                  f"comparability {r['all']['comparability']:.2f}, enclosed {r['enclosed']['comparability']:.2f} "
                  f"({r['enclosed']['scans']} scans), typical {r['typical']['comparability']:.2f} ({r['typical']['scans']} scans)  "
                  f"within-scan hits {r['all']['top_k_hits']:.2%}", flush=True)
    return out


def arms_reading(device) -> Dict[str, object]:
    """Reading 11: item 104's arms beside the headline at the same seeds, on official DROW (`TODO.md` row 104)."""
    return score_runs("official", ARM_RUNS, device)


def partition_reading(device) -> Dict[str, object]:
    """Reading 10: each geometry partition's stage-2 seeds on their own partition's train and test (`TODO.md` row 106)."""
    out = {mode: score_runs(mode, {mode: paths}, device)[mode] for mode, paths in PARTITION_RUNS.items()}
    out["verdict"] = partition_verdict(out["geometry-balanced"], out["geometry-shifted"])
    v = out["verdict"]
    print(f"\nverdict: {v['verdict']}  (balanced ratio {v['balanced']['ratio']:.2f}, enclosed {v['balanced']['enclosed_comparability']:.2f}; "
          f"shifted ratio {v['shifted']['ratio']:.2f}, enclosed {v['shifted']['enclosed_comparability']:.2f})", flush=True)
    return out


def person_ranges(people_xy: Sequence[np.ndarray]) -> np.ndarray:
    """Every annotated person's distance from the sensor, over all frames."""
    rows = [np.asarray(p, np.float64).reshape(-1, 2) for p in people_xy]
    return np.hypot(*np.concatenate(rows).T) if rows else np.zeros(0)


def range_band_frames(frames: list, lo: float, hi: float) -> list:
    """`frames` with only the detections and the people whose range is in `[lo, hi)`, both, as range-limited AP is read."""
    out = []
    for scores, xy, gt in frames:
        xy, gt = np.asarray(xy, np.float64).reshape(-1, 2), np.asarray(gt, np.float64).reshape(-1, 2)
        d, g = np.hypot(*xy.T), np.hypot(*gt.T)
        keep = (d >= lo) & (d < hi)
        out.append((np.asarray(scores)[keep], xy[keep], gt[(g >= lo) & (g < hi)]))
    return out


def ap_by_range(frames: list, edges: Sequence[float]) -> Dict[str, Dict[str, float]]:
    """`score_detections` and `top_k_hits` inside each band between consecutive `edges`, keyed like "2.0-3.0 m"."""
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = range_band_frames(frames, lo, hi)
        # A band nobody stands in has no AP -- FROG's labels stop at 10 m -- so it reads undefined, not as an error.
        empty = not sum(len(g) for _, _, g in band)
        out[f"{lo:.1f}-{hi:.1f} m"] = (dict(ap=float("nan"), people=0, frames=len(band), top_k_hits=float("nan")) if empty
                                       else dict(score_detections(band), top_k_hits=top_k_hits(band)))
    return out


def stage2_frames(paths: Sequence[Path], split: FrameSplit, spec, device, stride: int = 1) -> list:
    """Each stage-2 checkpoint's detections on every `stride`-th annotated frame of `split`."""
    positions = np.arange(0, len(split.annotated), stride)
    return [calibration_frames(calibration_network(torch.load(path, map_location="cpu"), spec.angles()).to(device), split, positions,
                               device, EVAL_BATCH) for path in paths]


def range_reading(device) -> Dict[str, object]:
    """Reading 12 (item 107): where each split's people stand, and AP per band of the person's range for our stage 2 and
    the cutout on official DROW and on `geometry-balanced`, and for our FROG stage 2 on FROG."""
    out = dict(people={}, bands={})
    for spec, mode, split_name, stride in ((DROW, "official", "train", 1), (DROW, "official", "val", 1), (DROW, "official", "test", 1),
                                           (DROW, "geometry-balanced", "train", 1), (DROW, "geometry-balanced", "test", 1),
                                           (FROG, "official", "train", 25), (FROG, "official", "test", FROG_TEST_STRIDE)):
        s = load_frames(split_name, mode, spec)
        r = person_ranges([s.people_xy[a] for a in range(0, len(s.annotated), stride)])
        key = f"{spec.name} {mode} {split_name}"
        out["people"][key] = dict(quartiles=np.percentile(r, [25, 50, 75]).tolist(), people=len(r),
                                  shares={f"{lo:.1f}-{hi:.1f} m": float(np.mean((r >= lo) & (r < hi))) for lo, hi in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:])})
        q = out["people"][key]["quartiles"]
        print(f"{key:<32} people {len(r):>6}  range p25 / p50 / p75 {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} m  "
              + "  ".join(f"{b} {v:.0%}" for b, v in out["people"][key]["shares"].items()), flush=True)
        del s
    for mode, ours, cutout in (("official", ARM_RUNS["drow_default_radii"], CUTOUT), ("geometry-balanced", PARTITION_RUNS["geometry-balanced"], CUTOUT_BALANCED)):
        test = load_frames("test", mode, DROW)
        ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="test", frog_mode=mode))
        played = {f"ours_s{i}": f for i, f in enumerate(stage2_frames(ours, test, DROW, device))}
        played["cutout"] = cutout_frames(ds, cfg, test, cutout)
        out["bands"][mode] = {m: ap_by_range(f, RANGE_EDGES_M) for m, f in played.items()}
        print_range_table(f"DROW {mode} test, AP by the person's range (people and detections both inside the band)", out["bands"][mode])
        del test, ds
    frog = load_frames("test", "official", FROG)
    out["bands"]["frog"] = {"ours_frog": ap_by_range(stage2_frames([OURS_FROG], frog, FROG, device, FROG_TEST_STRIDE)[0], RANGE_EDGES_M)}
    print_range_table("FROG official test (every 5th annotated frame), our FROG stage 2, AP by the person's range", out["bands"]["frog"])
    return out


def residual_reading(device) -> Dict[str, object]:
    """Reading 13 (item 107): context dropout and the learning curve over training places, each run scored on its own
    partition's train and official test, with AP by the person's range; and train against test by range for the
    headline and the cutout, which says where on the range axis each one fits and does not carry."""
    out = dict(runs={}, bands={}, train_bands={})
    test = load_frames("test", "official", DROW)
    for name, (mode, paths) in RESIDUAL_RUNS.items():
        out["runs"][name] = score_runs(mode, {name: paths}, device)[name]
        out["bands"][name] = [ap_by_range(f, RANGE_EDGES_M) for f in stage2_frames(paths, test, DROW, device)]
    train = load_frames("train", "official", DROW)
    out["train_bands"]["ours_s0"] = ap_by_range(stage2_frames(RESIDUAL_RUNS["drow_default_radii"][1][:1], train, DROW, device)[0],
                                                RANGE_EDGES_M)
    ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="train"))
    out["train_bands"]["cutout"] = ap_by_range(cutout_frames(ds, cfg, train), RANGE_EDGES_M)
    print_range_table("DROW official TRAIN, AP by the person's range", out["train_bands"])
    for name, rows in out["bands"].items():
        print_range_table(f"DROW official test, {name}, AP by the person's range", {f"s{i}": r for i, r in enumerate(rows)})
    return out


def beam_span(angles: np.ndarray, bearing: float, range_m: float, half_width_m: float) -> Tuple[int, int]:
    """The beams `(lo, hi)` whose arc at `range_m` lies within `half_width_m` of the beam nearest `bearing`, clipped to the scan."""
    step = float(angles[1] - angles[0])
    centre = int(np.abs(angles - bearing).argmin())
    half = int(np.ceil(np.arctan(half_width_m / max(range_m, 1e-3)) / step))
    return max(0, centre - half), min(len(angles), centre + half + 1)


def person_score(logits: np.ndarray, angles: np.ndarray, bearing: float, range_m: float, core_m: float = 0.35) -> float:
    """A person's score: the best logit among the beams within `core_m` of their centre."""
    lo, hi = beam_span(angles, bearing, range_m, core_m)
    return float(np.max(logits[lo:hi]))


def context_probe(net, split: FrameSplit, angles: np.ndarray, device, stride: int = 1, batch: int = 64) -> np.ndarray:
    """Per annotated person: (range, score in the intact scan, score with everything outside `PROBE_ARC_M` of them read as
    no return). The blanking is `keep_window`'s, the one context dropout trains with."""
    rows, jobs = [], []
    for a in range(0, len(split.annotated), stride):
        for r, phi in np.asarray(split.people_polar[a], np.float64).reshape(-1, 2):
            jobs.append((a, r, phi))
    net.eval()
    with torch.no_grad():
        for start in range(0, len(jobs), batch):
            chunk = jobs[start:start + batch]
            intact = [split.scans[split.annotated[a]] for a, _, _ in chunk]
            masked = [keep_window(s, np.zeros((0, 2)), (), angles, beam_span(angles, phi, r, PROBE_ARC_M), net.max_range_m)[0]
                      for s, (_, r, phi) in zip(intact, chunk, strict=True)]
            both = torch.from_numpy(np.stack(intact + masked).astype(np.float32)).to(device)
            logits = net.person_logit(net(both)[0]).cpu().numpy()
            for i, (_, r, phi) in enumerate(chunk):
                rows.append((r, person_score(logits[i], angles, phi, r), person_score(logits[len(chunk) + i], angles, phi, r)))
    net.train()
    return np.array(rows)


def context_reading(device) -> Dict[str, object]:
    """Reading 14 (item 107 (d)): each person's score with and without their context, by range band, for our DROW stage 2
    on DROW test and our FROG stage 2 on FROG test."""
    out = {}
    cases = [(f"drow s{i}", path, DROW, load_frames("test", "official", DROW), 1) for i, path in enumerate(ARM_RUNS["drow_default_radii"])]
    cases.append(("frog", OURS_FROG, FROG, load_frames("test", "official", FROG), 25))
    print(f"\nScore change when everything outside {PROBE_ARC_M} m of the person is blanked (masked minus intact logit)", flush=True)
    for name, path, spec, split, stride in cases:
        net = calibration_network(torch.load(path, map_location="cpu"), spec.angles()).to(device)
        rows = context_probe(net, split, spec.angles(), device, stride)
        out[name] = {}
        for lo, hi in zip(RANGE_EDGES_M[:-1], RANGE_EDGES_M[1:]):
            band = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
            if not len(band):
                continue
            delta = band[:, 2] - band[:, 1]
            out[name][f"{lo:.1f}-{hi:.1f} m"] = dict(people=len(band), intact=float(band[:, 1].mean()), delta=float(delta.mean()),
                                                     median_delta=float(np.median(delta)), rises=float(np.mean(delta > 0)))
        for b, v in out[name].items():
            print(f"  {name:<8} {b:<12} people {v['people']:>6}  intact logit {v['intact']:>6.2f}  change mean {v['delta']:>+6.2f} "
                  f"median {v['median_delta']:>+6.2f}  rises for {v['rises']:.0%}", flush=True)
    return out


def drow_runs_by_range(runs: Mapping[str, Sequence[Path]], device) -> Dict[str, dict]:
    """Official DROW stage-2 runs scored by `score_runs`, with AP by the person's range on test and on train."""
    out = dict(drow={}, drow_bands={}, drow_train_bands={})
    test, train = load_frames("test", "official", DROW), load_frames("train", "official", DROW)
    for name, paths in runs.items():
        out["drow"][name] = score_runs("official", {name: paths}, device)[name]
        out["drow_bands"][name] = [ap_by_range(f, RANGE_EDGES_M) for f in stage2_frames(paths, test, DROW, device)]
        out["drow_train_bands"][name] = [ap_by_range(f, RANGE_EDGES_M) for f in stage2_frames(paths, train, DROW, device)]
        for split, bands in (("test", out["drow_bands"][name]), ("TRAIN", out["drow_train_bands"][name])):
            print_range_table(f"DROW official {split}, {name}, AP by the person's range", {f"s{i}": r for i, r in enumerate(bands)})
    return out


def field_reading(device) -> Dict[str, object]:
    """Reading 16 (item 107 (g)): the receptive field shrunk under the per-beam norm, read like reading 15's DROW half."""
    return drow_runs_by_range(FIELD_RUNS, device)


def norm_reading(device) -> Dict[str, object]:
    """Reading 15 (item 107 (f)): the per-beam norm against the scan-wide one -- on DROW scored like reading 13, train and
    test with AP by range; on FROG each run's own test pass, control and arm trained the same way."""
    out = dict(drow_runs_by_range({name: NORM_RUNS[name] for name in ("drow_default_radii", "drow_position_norm")}, device), frog={})
    for name in ("frog_scan_norm", "frog_position_norm"):
        out["frog"][name] = [json.loads((p.parent / "step2_results.json").read_text())["test"] for p in NORM_RUNS[name]]
    print("\nFROG official test, each run's own test pass", flush=True)
    for name, rows in out["frog"].items():
        print(f"  {name:<20}" + "".join(f"  s{i} AP {r['ap']:.2%}" for i, r in enumerate(rows))
              + f"   mean {np.mean([r['ap'] for r in rows]):.2%}", flush=True)
    return out


def parts_reading(device, mode: str = "official", runs: Mapping[str, Sequence[Path]] = None, cutout: Path = None) -> Dict[str, object]:
    """Reading 17 (item 107, the owner's method): DROW test split along every property measured so far -- people per scan,
    scan geometry, look-alikes near people, the person's range -- each of our runs and the cutout scored per part, and
    every run's AP over the cutout's per part, so what still fails after the per-beam norm and the field is read off.
    `mode`, `runs` and `cutout` (the cutout trained on that partition) let rows 109 and 110 read the same way."""
    runs = PARTS_RUNS if runs is None else runs
    split = load_frames("test", mode, DROW)
    ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="test", frog_mode=mode))
    played = {"cutout": cutout_frames(ds, cfg, split, cutout)}
    for name, paths in runs.items():
        for i, f in enumerate(stage2_frames(paths, split, DROW, device)):
            played[f"{name}_s{i}"] = f
    medians = scan_statistics(split.scans[split.annotated], split.people_xy, DROW.spacing_deg)["median_range_m"]
    properties = {"people per scan": (crowding_bins(split.people_xy), CROWDING_BINS),
                  "scan geometry": ((np.nan_to_num(medians, nan=np.inf) >= ENCLOSED_M).astype(int), ("enclosed", "open")),
                  "look-alikes": (confuser_bins(split.people_xy, others_xy(split)), CONFUSER_BINS)}
    out = {}
    for prop, (bins, names) in properties.items():
        out[prop] = {m: ap_by_bin(f, bins, names) for m, f in played.items()}
    out["range"] = {m: ap_by_range(f, RANGE_EDGES_M) for m, f in played.items()}
    for prop, table in out.items():
        print(f"\nDROW {mode} test by {prop}: AP per part, and each run's mean over seeds as a share of the cutout's", flush=True)
        parts = list(table["cutout"])
        print(f"  {'run':<22}" + "".join(f"{p[:18]:>20}" for p in parts), flush=True)
        for name in ["cutout", *runs]:
            rows = [table[m] for m in table if m == name or m.startswith(name + "_s")]
            ap = [np.nanmean([r[p]["ap"] for r in rows]) for p in parts]
            cut = [table["cutout"][p]["ap"] for p in parts]
            print(f"  {name:<22}" + "".join(f"{a:>12.2%} ({a / c if c else float('nan'):.2f})" for a, c in zip(ap, cut, strict=True)), flush=True)
        print(f"  {'people':<22}" + "".join(f"{table['cutout'][p]['people']:>20}" for p in parts), flush=True)
    return out


def followups_reading(device) -> Dict[str, object]:
    """Reading 19 (rows 109 and 110): the multi-class head on the new stage 2 against the binary one on official DROW, and
    the new stage 2 on `geometry-balanced` against the cutout trained there, each with train / test and part by part."""
    official = {n: FOLLOWUP_RUNS[n] for n in ("drow_field_k5", "drow_multiclass_k5")}
    balanced = {n: FOLLOWUP_RUNS[n] for n in ("drow_geometry_balanced", "drow_balanced_k5")}
    return {"official": score_runs("official", official, device), "balanced": score_runs("geometry-balanced", balanced, device),
            "official_parts": parts_reading(device, "official", official, CUTOUT),
            "balanced_parts": parts_reading(device, "geometry-balanced", balanced, CUTOUT_BALANCED)}


def stage3_table(title: str, runs: Mapping[str, Sequence[Path]], stride: int) -> Dict[str, list]:
    """Each stage-3 run's own test pass at `stride`, candidates and whole detector, per seed and as a mean."""
    out = {}
    print(f"\n{title} official test, every {stride} annotated frame: stage 2's candidates / the whole detector", flush=True)
    for name, dirs in runs.items():
        rows = [json.loads((d / "step3a_results.json").read_text())["test"][f"stride_{stride}"] for d in dirs]
        out[name] = [dict(candidates=r["candidates"], memory=r["memory"]) for r in rows]
        aps = [(r["candidates"]["ap"], r["memory"]["ap"]) for r in out[name]]
        print(f"  {name:<28}" + "".join(f"  s{i} {c:.2%} / {m:.2%}" for i, (c, m) in enumerate(aps))
              + f"   mean {np.mean([c for c, _ in aps]):.2%} / {np.mean([m for _, m in aps]):.2%}", flush=True)
    return out


def freeze_reading(device) -> Dict[str, object]:
    """Reading 20: FROG end to end, every 5th test frame, each stage-3 run's own test pass -- the
    frozen detector's three seeds and the same pipeline on the per-beam norm at kernel 5, averaged both ways."""
    return stage3_table("FROG", FREEZE_RUNS, FROG_TEST_STRIDE)


def drow_stage3_reading(device) -> Dict[str, object]:
    """Reading 24: DROW end to end on every annotated test frame -- the old norm, the per-beam norm, and the
    per-beam norm with the softmax head, each stage 2 averaged by `average_checkpoints.py --val-chosen`."""
    return stage3_table("DROW", DROW_STAGE3_RUNS, 1)


def heads_reading(device) -> Dict[str, object]:
    """Reading 23: the per-beam stage 2's binary and softmax heads, five seeds on official DROW and two
    on `geometry-balanced`, train / test and part by part against the cutout trained on each partition."""
    out = {"official": score_runs("official", HEAD_RUNS, device),
           "balanced": score_runs("geometry-balanced", BALANCED_HEAD_RUNS, device),
           "official_parts": parts_reading(device, "official", HEAD_RUNS, CUTOUT),
           "balanced_parts": parts_reading(device, "geometry-balanced", BALANCED_HEAD_RUNS, CUTOUT_BALANCED)}
    for mode in ("official", "balanced"):
        print(f"\nDROW {mode} test AP, mean and sample sd over seeds", flush=True)
        for name, rows in out[mode].items():
            aps = [r["test_ap"] for r in rows]
            sd = np.std(aps, ddof=1) * 100 if len(aps) > 1 else float("nan")
            print(f"  {name:<26} " + " / ".join(f"{a:.2%}" for a in aps) + f"   mean {np.mean(aps):.2%}  sd {sd:.2f} pp", flush=True)
    return out


def multiclass_reading(device) -> Dict[str, object]:
    """Reading 21 (row 109): the softmax multi-class head trained and scored with its person score as the softmax
    probability, against the binary head, on official DROW, train / test and part by part."""
    runs = {n: FOLLOWUP_RUNS[n] for n in ("drow_field_k5", "drow_softmax_k5")}
    return {"official": score_runs("official", runs, device), "official_parts": parts_reading(device, "official", runs, CUTOUT)}


def averaging_reading(device) -> Dict[str, object]:
    """Reading 22 (row 114): where weight averaging puts each stage 2 -- the val-best checkpoint, the standard menu's
    val-chosen window and the placed menu's, each on `average_checkpoints`' own val sample, the three then on test (FROG
    every 5th annotated frame, DROW all of them)."""
    out = {}
    for dataset, spec in (("frog", FROG), ("drow", DROW)):
        val, test = load_frames("val", "official", spec), load_frames("test", "official", spec)
        val_positions = np.unique(np.linspace(0, len(val.annotated) - 1, VAL_FRAMES).astype(int))
        test_positions = np.arange(0, len(test.annotated), FROG_TEST_STRIDE if dataset == "frog" else 1)

        def score(ckpt, split, positions, spec=spec):
            return evaluate_calibration(calibration_network(ckpt, spec.angles()).to(device), split, positions, device, EVAL_BATCH)

        out[dataset] = {}
        print(f"\n{dataset.upper()} official: val AP on {len(val_positions)} frames, then test AP -- val-best / standard menu / placed menu",
              flush=True)
        for name, runs in AVERAGING_RUNS[dataset].items():
            out[dataset][name] = []
            for run in runs:
                best = torch.load(run / "step2_calibration.best.pth", map_location="cpu", weights_only=False)
                epochs = [e for e, _ in checkpoints(run, [])]
                menus = {"standard": [w for w in WINDOWS if len(window_members(epochs, w)) > 1],
                         "placed": placed_windows(float(best["epoch"]), epochs)}
                val_ap = {"best": score(best, val, val_positions)["ap"]}
                for window in dict.fromkeys(menus["standard"] + menus["placed"]):
                    val_ap[f"{window[0]:.2f}-{window[1]:.2f}"] = score(average_window(run, window), val, val_positions)["ap"]
                chosen = {menu: max((f"{lo:.2f}-{hi:.2f}" for lo, hi in windows), key=val_ap.get) for menu, windows in menus.items()}
                test_r = {"best": score(best, test, test_positions)}
                for menu, key in chosen.items():
                    test_r[menu] = score(average_window(run, tuple(float(x) for x in key.split("-"))), test, test_positions)
                row = dict(run=run.name, best_epoch=float(best["epoch"]), val_ap=val_ap, chosen=chosen, test=test_r)
                out[dataset][name].append(row)
                print(f"  {name:<18} {run.name:<22} best epoch {row['best_epoch']:.2f}  val {val_ap['best']:.2%} / "
                      f"{val_ap[chosen['standard']]:.2%} ({chosen['standard']}) / {val_ap[chosen['placed']]:.2%} ({chosen['placed']})  "
                      f"test {test_r['best']['ap']:.2%} / {test_r['standard']['ap']:.2%} / {test_r['placed']['ap']:.2%}", flush=True)
        for name, rows in out[dataset].items():
            print(f"  {name:<18} mean test  " + " / ".join(f"{np.mean([r['test'][k]['ap'] for r in rows]):.2%}"
                                                    for k in ("best", "standard", "placed")), flush=True)
    return out


def frog_field_reading(device) -> Dict[str, object]:
    """Reading 18 (item 107 (i)): FROG's own test pass for both norms and the per-beam norm at two smaller fields."""
    out = {name: [json.loads((p.parent / "step2_results.json").read_text())["test"] for p in paths] for name, paths in FROG_FIELD_RUNS.items()}
    print("\nFROG official test, each run's own test pass", flush=True)
    for name, rows in out.items():
        print(f"  {name:<20}" + "".join(f"  s{i} AP {r['ap']:.2%}" for i, r in enumerate(rows))
              + f"   mean {np.mean([r['ap'] for r in rows]):.2%}", flush=True)
    return out


def print_range_table(title: str, table: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print(f"\n{title}", flush=True)
    models = list(table)
    bands = list(next(iter(table.values())))
    print(f"  {'band':<12}" + "".join(f"{m + ' AP':>14}" for m in models) + "".join(f"{m + ' hits':>14}" for m in models) + f"{'people':>8}", flush=True)
    for b in bands:
        row = [table[m][b] for m in models]
        print(f"  {b:<12}" + "".join(f"{r['ap']:>14.2%}" for r in row) + "".join(f"{r['top_k_hits']:>14.2%}" for r in row)
              + f"{row[0]['people']:>8}", flush=True)


def print_ranking(title: str, table: Dict[str, Dict[str, float]]) -> None:
    print(f"\n{title}: pooled AP, the same over populated frames only, and each frame's own k best detections (k = its people)", flush=True)
    for m, r in table.items():
        print(f"  {m:<10} pooled AP {r['pooled_ap']:.2%}   populated only {r['populated_ap']:.2%}   top-k hits {r['top_k_hits']:.2%}   "
              f"pooled / top-k {r['pooled_ap'] / r['top_k_hits']:.2f}   ({r['person_free']} of {r['frames']} frames person-free)", flush=True)


def exact_twins(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Whether each query scan occurs byte for byte among the bank's scans."""
    seen = {row.tobytes() for row in np.ascontiguousarray(bank, np.float32)}
    return np.array([row.tobytes() in seen for row in np.ascontiguousarray(query, np.float32)])


def recording_type(name: str) -> str:
    """DROW's four kinds of recording, from the file name: `run` driving, `lunch` one room, `rot` turning in place, and
    the staged scenes (`n`, `r`, `s`, `s2w2p`) with the robot standing still."""
    prefix = Path(name).name.split("_")[0].split("-")[0]
    return {"run": "driving", "lunch": "lunch", "rot": "turning"}.get(prefix, "stationary")


def others_xy(split: FrameSplit) -> List[np.ndarray]:
    """Every annotated wheelchair and walker per annotated frame, in the detection frame."""
    return [np.array([project_cartesian_from_polar(r, phi) for q in t for r, phi in q], np.float64).reshape(-1, 2)
            for t in split.other_by_class]


def annotated_recordings(split: FrameSplit) -> np.ndarray:
    """The recording index of each annotated frame, in the order the loader read the recordings."""
    offsets, _ = recording_bounds(split.start)
    return np.searchsorted(offsets, split.annotated, side="right") - 1


def ours_frames(split: FrameSplit, device) -> Dict[str, list]:
    angles = DROW.angles()
    out = {}
    for name, path in OURS.items():
        net = calibration_network(torch.load(path, map_location="cpu"), angles).to(device)
        out[name] = calibration_frames(net, split, np.arange(len(split.annotated)), device, EVAL_BATCH)
    return out


def cutout_frames(ds, cfg, split: FrameSplit, weights: Path = None) -> list:
    """DROW3's detections through `evaluate.py`'s own pass, paired with `FrameSplit`'s labels (identical, item 93);
    `weights` defaults to the cutout retrained on official DROW."""
    aucs = eval_nn_model("drow", weights or CUTOUT, ds, cfg, eval_r=MATCH_RADIUS_M, batch_size=16, return_detections=True)
    return [(s, xy, people) for (s, xy), people in zip(detections_by_frame(aucs["detections"]), split.people_xy, strict=True)]


def print_table(title: str, table: Dict[str, Dict[str, Dict[str, float]]], bins: Sequence[str]) -> None:
    print(f"\n{title}", flush=True)
    print(f"  {'bin':<42}" + "".join(f"{m:>10}" for m in table) + f"{'frames':>8}{'people':>8}")
    for b in bins:
        any_model = next(iter(table.values()))[b]
        print(f"  {b:<42}" + "".join(f"{table[m][b]['ap']:>10.2%}" for m in table) + f"{any_model['frames']:>8}{any_model['people']:>8}")


def score_level_reading(split: FrameSplit, played: Dict[str, list], novelty_m: np.ndarray) -> Dict[str, object]:
    """Reading 7: over populated DROW test scans, each statistic's rank correlation with each model's per-scan levels,
    and its distribution on DROW train, DROW test and FROG test; the verdict by `LEVEL_RHO`'s rule."""
    stats = scan_statistics(split.scans[split.annotated], split.people_xy, DROW.spacing_deg)
    populated = stats["people"] > 0
    test_stats = {**stats, "novelty_m": novelty_m}
    levels = {m: dict(zip(LEVELS, scan_levels(f)[::-1])) for m, f in played.items()}
    rho = {s: {m: {lv: float(spearmanr(v[populated], levels[m][lv][populated], nan_policy="omit")[0]) for lv in LEVELS}
               for m in played} for s, v in test_stats.items()}
    quartiles = {"drow_test": {s: np.nanpercentile(v[populated], [25, 50, 75]).tolist() for s, v in stats.items()}}
    for spec, name, split_name, stride in ((DROW, "drow_train", "train", 1), (FROG, "frog_test", "test", FROG_TEST_STRIDE)):
        other = load_frames(split_name, "official", spec)
        rows = np.arange(0, len(other.annotated), stride)
        s = scan_statistics(other.scans[other.annotated[rows]], [other.people_xy[a] for a in rows], spec.spacing_deg)
        quartiles[name] = {k: np.nanpercentile(v[s["people"] > 0], [25, 50, 75]).tolist() for k, v in s.items()}
        del other
    verdict = {}
    for s in test_stats:
        moves = [lv for lv in LEVELS
                 if min(abs(rho[s]["ours_s0"][lv]), abs(rho[s]["ours_s1"][lv])) >= LEVEL_RHO
                 and np.sign(rho[s]["ours_s0"][lv]) == np.sign(rho[s]["ours_s1"][lv])
                 and abs(rho[s]["cutout"][lv]) < 0.5 * min(abs(rho[s]["ours_s0"][lv]), abs(rho[s]["ours_s1"][lv]))]
        separates = s in stats and all(not quartiles[o][s][0] <= quartiles["drow_test"][s][1] <= quartiles[o][s][2]
                                       for o in ("drow_train", "frog_test"))
        verdict[s] = dict(moves_our_level=moves, separates_the_splits=bool(separates), is_the_property=bool(moves and separates))
    print("\nDROW test, populated scans: Spearman rho of each statistic with each model's level (fp = top false positive, "
          "tp = mean true positive)", flush=True)
    print(f"  {'statistic':<20}" + "".join(f"{m + ' ' + lv[:2]:>13}" for lv in LEVELS for m in played) + "   verdict", flush=True)
    for s in test_stats:
        v = verdict[s]
        print(f"  {s:<20}" + "".join(f"{rho[s][m][lv]:>13.2f}" for lv in LEVELS for m in played)
              + f"   moves {','.join(v['moves_our_level']) or '-'}; separates {v['separates_the_splits']}", flush=True)
    print("\nThe same statistics, populated scans, quartiles p25 / p50 / p75", flush=True)
    for s in stats:
        print(f"  {s:<20}" + "".join(f"   {o}: " + " / ".join(f"{x:.3g}" for x in quartiles[o][s]) for o in ("drow_train", "drow_test", "frog_test")),
              flush=True)
    return dict(rho=rho, quartiles=quartiles, verdict=verdict, populated_scans=int(populated.sum()))


def geometry_reading(split: FrameSplit, played: Dict[str, list]) -> Dict[str, object]:
    """Reading 8: DROW test scored per bin of where each scan's median return range falls in DROW train's, and the two
    geometry statistics' quartiles on every split that matters -- DROW train, val and test, FROG train and test."""
    train = load_frames("train", "official", DROW)
    reference = scan_statistics(train.scans[train.annotated], train.people_xy, DROW.spacing_deg)["median_range_m"]
    del train
    test_stats = scan_statistics(split.scans[split.annotated], split.people_xy, DROW.spacing_deg)
    bins = reference_bins(test_stats["median_range_m"], reference, GEOMETRY_PERCENTILES)
    by_bin = {m: ap_by_bin(f, bins, GEOMETRY_BINS) for m, f in played.items()}
    print_table("DROW test AP by where the scan's median return range falls in DROW train's", by_bin, GEOMETRY_BINS)
    quartiles = {}
    for spec, name, split_name, stride in ((DROW, "drow_train", "train", 1), (DROW, "drow_val", "val", 1), (DROW, "drow_test", "test", 1),
                                           (FROG, "frog_train", "train", 25), (FROG, "frog_test", "test", FROG_TEST_STRIDE)):
        other = load_frames(split_name, "official", spec)
        rows = np.arange(0, len(other.annotated), stride)
        s = scan_statistics(other.scans[other.annotated[rows]], [other.people_xy[a] for a in rows], spec.spacing_deg)
        quartiles[name] = {k: np.nanpercentile(s[k], [25, 50, 75]).tolist() for k in GEOMETRY_STATS}
        del other
    print("\nGeometry of every annotated scan, quartiles p25 / p50 / p75", flush=True)
    for k in GEOMETRY_STATS:
        print(f"  {k}", flush=True)
        for name, q in quartiles.items():
            print(f"    {name:<12}" + " / ".join(f"{x:.3g}" for x in q[k]), flush=True)
    edges = np.nanpercentile(reference, GEOMETRY_PERCENTILES).tolist()
    return dict(by_bin=by_bin, train_edges_m=edges, quartiles=quartiles,
                test_scans_per_bin=np.bincount(bins, minlength=len(GEOMETRY_BINS)).tolist())


def val_geometry_reading(device) -> Dict[str, object]:
    """Reading 9: reading 8's bins on DROW val, which spans both geometries where DROW test does not, scored over every
    val recording and over the ones with no sister segment in train alone (a familiar scene would flatter the wide view)."""
    train_ds = DROW.load("train", None, "official")
    train = frames_from_dataset(train_ds, DROW)
    reference = scan_statistics(train.scans[train.annotated], train.people_xy, DROW.spacing_deg)["median_range_m"]
    train_names = [Path(n).stem for n in train_ds.filenames]
    del train_ds, train
    ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="val"))
    split = frames_from_dataset(ds, DROW)
    played = {**ours_frames(split, device), "cutout": cutout_frames(ds, cfg, split)}
    names = [Path(n).stem for n in ds.filenames]
    sister = sister_recordings(names, train_names)[annotated_recordings(split)]
    bins = reference_bins(scan_statistics(split.scans[split.annotated], split.people_xy, DROW.spacing_deg)["median_range_m"],
                          reference, GEOMETRY_PERCENTILES)
    out = dict(no_sister_recordings=[n for n, s in zip(names, sister_recordings(names, train_names), strict=True) if not s])
    for scope, keep in (("all_val", np.ones(len(bins), bool)), ("no_sister_in_train", ~sister)):
        idx = np.nonzero(keep)[0]
        table = {m: ap_by_bin([f[i] for i in idx], bins[idx], GEOMETRY_BINS) for m, f in played.items()}
        # The density check: the enclosed bins are sparse in people, which pooled AP punishes on its own, so each bin also
        # gets the two readings no person-free scan moves -- AP over populated scans, and the within-scan hits.
        ranking = {b: {m: ranking_summary([f[i] for i in idx[bins[idx] == k]]) for m, f in played.items()}
                   for k, b in enumerate(GEOMETRY_BINS)}
        out[scope] = dict(by_bin=table, by_bin_ranking=ranking, scans_per_bin=np.bincount(bins[idx], minlength=len(GEOMETRY_BINS)).tolist(),
                          whole={m: ranking_summary([f[i] for i in idx]) for m, f in played.items()})
        print_table(f"DROW val ({scope.replace('_', ' ')}) AP by where the scan's median return range falls in DROW train's",
                    table, GEOMETRY_BINS)
        for b in GEOMETRY_BINS:
            print_ranking(f"  {b}", ranking[b])
    print(f"\nval recordings with no sister segment in train: {', '.join(out['no_sister_recordings'])}", flush=True)
    return out


def main() -> int:
    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=_HERE.parent / "results" / "drow_locality_property.json")
    ap.add_argument("--readings", nargs="+", choices=READINGS, default=list(READINGS),
                    help="which readings to run (default all); drow-test bins by DROW's novelty, so it computes that either "
                         "way, and drow-train is twenty minutes of the cutout on the CPU")
    args = ap.parse_args()
    device, _ = detect_device()
    results = {"novelty": {}}

    # 1. Scene novelty: test frames against the scenes their own training split shows, at both clips, with the share
    # of test scans recorded byte for byte in train (reading 5).
    novelty = {}
    drow_test = bool({"drow-test", "score-level", "geometry"} & set(args.readings))
    specs = ((DROW, "drow"), (FROG, "frog")) if "novelty" in args.readings else ((DROW, "drow"),) if drow_test else ()
    for spec, name in specs:
        train = load_frames("train", "official", spec)
        test = load_frames("test", "official", spec)
        rows = np.arange(len(test.annotated)) if name == "drow" else np.arange(0, len(test.annotated), FROG_QUERY_STRIDE)
        query = test.scans[test.annotated[rows]]
        entry = dict(frames=len(rows), exact_twins=float(exact_twins(query, train.scans).mean()))
        for clip in (CLIP_M, CLIP_WIDE_M):
            bank = scan_descriptor(train.scans[::BANK_STRIDE[name]], spec.spacing_deg, clip_m=clip)
            described = scan_descriptor(query, spec.spacing_deg, clip_m=clip)
            dist = nearest_distance(described, bank, MAX_SHIFT, device)
            if clip == CLIP_M:
                novelty[name] = dist
            q = np.percentile(dist, [10, 25, 50, 75, 90])
            entry[f"clip_{clip:g}m"] = dict(zip(("p10", "p25", "p50", "p75", "p90"), q.tolist()), sectors_at_clip=float((described >= clip).mean()),
                                            bank_sectors_at_clip=float((bank >= clip).mean()), at_zero=float((dist < 1e-3).mean()))
            print(f"{name} test, clip {clip:g} m, distance to the nearest training scene (m): p10 {q[0]:.3f}  p25 {q[1]:.3f}  median {q[2]:.3f}  "
                  f"p75 {q[3]:.3f}  p90 {q[4]:.3f}  ({len(rows)} frames; {(dist < 1e-3).mean():.1%} under 1 mm, "
                  f"{(described >= clip).mean():.1%} of test sectors and {(bank >= clip).mean():.1%} of train sectors at the clip)", flush=True)
        print(f"{name} test scans found byte for byte in train: {entry['exact_twins']:.2%}", flush=True)
        results["novelty"][name] = entry
        del train, test, bank

    if drow_test:
        # 2. Both models on DROW test, scored per novelty quartile and per look-alike bin.
        ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="test"))
        split = frames_from_dataset(ds, DROW)
        played = {**ours_frames(split, device), "cutout": cutout_frames(ds, cfg, split)}
        quartile = np.digitize(novelty["drow"], np.percentile(novelty["drow"], [25, 50, 75]))
        look_alike = confuser_bins(split.people_xy, others_xy(split))
        results["test_by_novelty"] = {m: ap_by_bin(f, quartile, NOVELTY_BINS) for m, f in played.items()}
        results["test_by_look_alike"] = {m: ap_by_bin(f, look_alike, CONFUSER_BINS) for m, f in played.items()}
        results["novelty_quartile_edges_m"] = np.percentile(novelty["drow"], [25, 50, 75]).tolist()
        print_table("DROW test AP by scene novelty (q1 most familiar)", results["test_by_novelty"], NOVELTY_BINS)
        print_table("DROW test AP by look-alikes near people", results["test_by_look_alike"], CONFUSER_BINS)

        # 4. Ranking inside each frame against the pooled ranking, and AP per test recording.
        recordings = [Path(ds.filenames[r]).stem for r in range(len(ds.filenames))]
        results["test_ranking"] = {m: ranking_summary(f) for m, f in played.items()}
        results["test_by_recording"] = {m: ap_by_bin(f, annotated_recordings(split), recordings) for m, f in played.items()}
        print_ranking("DROW test", results["test_ranking"])
        print_table("DROW test AP per recording", results["test_by_recording"], recordings)
        if "score-level" in args.readings:
            results["score_level"] = score_level_reading(split, played, novelty["drow"])
        if "geometry" in args.readings:
            results["geometry"] = geometry_reading(split, played)
        del ds, split, played

    if "drow-train" in args.readings:
        # 3. Train AP per kind of training recording, for one seed of ours and the cutout.
        ds, cfg = _load_dataset(SimpleNamespace(dataset="drow", split="train"))
        split = frames_from_dataset(ds, DROW)
        kinds = np.array([RECORDING_KINDS.index(recording_type(ds.filenames[r])) for r in annotated_recordings(split)])
        net = calibration_network(torch.load(OURS["ours_s0"], map_location="cpu"), DROW.angles()).to(device)
        train_played = {"ours_s0": calibration_frames(net, split, np.arange(len(split.annotated)), device, EVAL_BATCH),
                        "cutout": cutout_frames(ds, cfg, split)}
        results["train_by_recording_kind"] = {m: ap_by_bin(f, kinds, RECORDING_KINDS) for m, f in train_played.items()}
        print_table("DROW train AP by kind of recording", results["train_by_recording_kind"], RECORDING_KINDS)
        del ds, split, train_played

    if "val-geometry" in args.readings:
        results["val_geometry"] = val_geometry_reading(device)

    if "partitions" in args.readings:
        results["partitions"] = partition_reading(device)

    if "arms" in args.readings:
        results["arms"] = arms_reading(device)

    if "ranges" in args.readings:
        results["ranges"] = range_reading(device)

    if "residual" in args.readings:
        results["residual"] = residual_reading(device)

    if "context" in args.readings:
        results["context"] = context_reading(device)

    if "norm" in args.readings:
        results["norm"] = norm_reading(device)

    if "field" in args.readings:
        results["field"] = field_reading(device)

    if "parts" in args.readings:
        results["parts"] = parts_reading(device)

    if "frog-field" in args.readings:
        results["frog_field"] = frog_field_reading(device)

    if "followups" in args.readings:
        results["followups"] = followups_reading(device)

    if "freeze" in args.readings:
        results["freeze"] = freeze_reading(device)

    if "multiclass" in args.readings:
        results["multiclass"] = multiclass_reading(device)
    if "averaging" in args.readings:
        results["averaging"] = averaging_reading(device)
    if "heads" in args.readings:
        results["heads"] = heads_reading(device)
    if "drow-stage3" in args.readings:
        results["drow_stage3"] = drow_stage3_reading(device)

    if "frog-ranking" in args.readings:
        # 6. Our FROG stage 2, the same readings as 4, through the pass that scored its 80.89%.
        split = load_frames("test", "official", FROG)
        net = calibration_network(torch.load(OURS_FROG, map_location="cpu"), FROG.angles()).to(device)
        frames = calibration_frames(net, split, np.arange(0, len(split.annotated), FROG_TEST_STRIDE), device, EVAL_BATCH)
        results["frog_test_ranking"] = {"ours_frog": ranking_summary(frames)}
        print_ranking(f"FROG test, every {FROG_TEST_STRIDE}th annotated frame", results["frog_test_ranking"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dumps(results, indent=1), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
