#!/usr/bin/env python3
"""Train the three-horizon detector (`docs/PROPOSAL.md` section 8, section 10) with the training budgets the three-memory design settled on.

`step1` -- stage 3 alone on saved LFE-Peaks candidates: detections down to a 0.01 score, the best 64 per frame, on every frame
of FROG `official` train, val and test, cached once. Recordings play as parallel streams, trained in chunks with truncated
backpropagation over a chunk-length curriculum, selected on val AP over warmed-up windows, and scored on the whole test
recording against the candidates alone: AP, false positives and negatives per frame at 0.3, and the exchange rate.

`step2` -- stages 1-2, training phase A: single annotated frames, DROW head loss, selected on val AP, and scored on every
annotated test frame. Stage 2 reads one frame; its coarse temporal convolution was dropped when it was tested end to end and earned nothing (code at e76aa94).

Usage (from utils/)
-----
    python train_takheliped.py step1
    python train_takheliped.py step2
    python train_takheliped.py step3a --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth
    python train_takheliped.py step4 --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth --memory ../checkpoints_three_horizon/step3a_object_memory.best.pth --joint ../checkpoints_three_horizon/step3b_joint.best.pth
    python train_takheliped.py step3b --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth --memory ../checkpoints_three_horizon/step3a_object_memory.best.pth
    python train_takheliped.py step1 --chunk-s 1 --max-epochs 1 --min-epochs 0 --limit-recordings 3 --val-windows 4   # smoke run
    python train_takheliped.py step2 --max-epochs 0.02 --eval-every 0.01 --min-epochs 0 --val-frames 64 --test-stride 500   # smoke run
"""
import argparse
import ctypes
import json
import math
import os
import pickle
import re
import sys
import time
import traceback
from ast import literal_eval
from dataclasses import dataclass, fields, replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn.functional import binary_cross_entropy_with_logits

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from takheliped.datasets.drow_dataset import DROW_Dataset, partition_files
from takheliped.datasets.frog_dataset import FROG_Dataset, frog_laser_angles
from takheliped.datasets.jrdb_dataset import KNEE_SLICE_PATH as JRDB_KNEE_SLICE_PATH, KNEE_VISIBLE_MIN_RETURNS, JRDB_Dataset, jrdb_laser_angles
from takheliped.datasets.sixth_sense_dataset import PARTITION_NAMES as SIXTH_SENSE_PARTITION_NAMES, SixthSense_Dataset, circle_angles, crop_angles
from takheliped.detectors import LFEPeaksDetector
from takheliped.detectors.takheliped import (
    ASSOCIATIONS, BEAM_DIVISOR, BLOCKS, CLASS_NORMS, HEADS, MAX_RANGE_M, RECURRENCES, VOTE_FRAMES, BatchAttention, CalibrationNetwork, MemoryOutput, ObjectMemory, SlotRules, Slots, free_range_profile, load_calibration_weights, render_prior, sanitize_ranges,
    sector_count, world_to_sensor,
)
from takheliped.utils.tracking import SortTracker, odom_xya_delta_to_tracker_frame
from takheliped.utils.drow_utils import (_prec_rec_2d, _win2global, frame_period_s,
                                         laser_angles as drow_laser_angles, legacy_missing_returns, project_cartesian_from_polar,
                                         swap_vote_frame, votes_to_detections)
from train import AdaptiveFocus, _safe_auc, beam_heatmap, compute_loss, detect_device, make_targets

VOTE_DECODING = dict(blur_sigma=2.0, blur_win=11, bin_size=0.1, vote_collect_radius=0.5, min_thresh=1e-3)
MATCH_RADIUS_M = 0.5
VOTE_FLOOR = VOTE_DECODING["min_thresh"]   # a beam this unlikely casts no vote, in either decoder
NMS_DIST_M = 0.5                # `nms_predicted_center`'s `min_dist`, the official DR-SPAAM code's
LABEL_RADIUS_M = 0.6            # `make_targets`' default, the radius every stage 2 so far trained with
EVAL_BATCH = 64                 # frames per stage-2 forward when scoring
DROW_ANNOTATION_STRIDE = 5      # DROW annotates every 5th scan of a burst,
DROW_BURST_FRAMES = 20          # 20 frames to a burst,
DROW_BURST_PERIOD = 400         # one burst every 400 scans (`memory/dataset-properties.md`)
MIRROR_PROBABILITY = 0.5        # share of training clips `step2 --mirror` reverses
ROLL_PROBABILITY = 0.5          # share of training scans `step2 --roll-deg` yaws
#: `step2 --context-dropout`'s kept window, as a share of the scan's beams, drawn uniformly per scan (item 107).
CONTEXT_KEEP = (0.3, 0.7)
#: `step2 --enclose`'s synthetic room (`enclose`), fixed in metres before any run so it is the same on every dataset: its
#: half-extents (a long, narrow draw is a corridor), the gap left behind the farthest labelled object, the wall's range
#: noise, and how near a beam's endpoint must be to a labelled object to count as on it.
ENCLOSE_HALF_EXTENT_M = (1.0, 4.0)
ENCLOSE_MARGIN_M = (0.2, 1.0)
ENCLOSE_NOISE_M = 0.01
ENCLOSE_PROTECT_M = 0.6
#: `step2 --enclose-shape corridor`: two parallel walls this far from the sensor on either side, and a length that leaves
#: the corridor open along its axis -- the shape of official DROW's enclosed test scans (`enclose`).
ENCLOSE_CORRIDOR_WALL_M = (0.7, 2.0)
ENCLOSE_CORRIDOR_LENGTH_M = (10.0, 20.0)
ENCLOSE_SHAPES = ("room", "corridor")
#: `step2 --paste`, ground-truth sampling (SECOND, Yan et al. 2018) adapted to range (`paste`): a training scan lends
#: each label within PASTE_SOURCE_M of the sensor, with every label within PASTE_GROUP_M of it (a walker's user); a
#: pasted scan takes PASTE_OBJECTS of them, each turned to a drawn bearing and pushed out to a range drawn in
#: PASTE_TARGET_M, kept only where every beam it lands on reads PASTE_CLEAR_M beyond it, and given up after PASTE_TRIES
#: draws find no such place. 2-7 m is where every class's train-to-test gap opens on DROW and where a walker still
#: takes in beams to read; past 7 m even training finds a fifth of its walkers (`CHANGELOG.md`, 2026-12-07).
PASTE_SOURCE_M = 2.0
PASTE_TARGET_M = (2.0, 7.0)
PASTE_GROUP_M = 1.0
PASTE_OBJECTS = (1, 2)
PASTE_CLEAR_M = 0.5
PASTE_TRIES = 10
CANDIDATE_FLOOR = 0.01
TOP_P = 64
OPERATING_THRESHOLD = 0.3
MIN_REPORTED_SCORE = 1e-3
GRAD_SKIP_LIMIT = 10                # overflowing gradient norms tolerated in one epoch before a run is called broken
CANDIDATE_AP_TOLERANCE = 0.01      # the candidates' val AP is fixed data; this much drift means the device state is bad
PROBABILITY_EPS = 1e-6
FP_BUDGET_TOLERANCE = 1e-9
TIMED_FRAMES = 2000
EXTRA_TEST_RADII_M = (0.3,)
FOCAL_GAMMA = 2.0
LFE_MISSING_RETURN_M = 10.0     # the baselines' legacy rewrite of missing returns, kept for LFE-Peaks' candidates only
MIN_DT_S = 1e-3
MAX_DT_S = 1.0
DT_MODES = ("exact", "averaged")   # what a decimated stream tells the model about its gaps
GRAD_CLIP = 1.0
EPOCH_TOLERANCE = 0.01
TEST_STRIDES = (1, 5)
CACHE_DIR = _HERE / ".takheliped_cache"
DEFAULT_MODE = "official"       # FROG's published partition; `transferred` is its person-free complement
SPLITS = ("train", "val", "test")
PRIOR_CHANNELS = 2
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _gated_assignment(cand_xy: np.ndarray, cand_valid: np.ndarray, gt_xy: np.ndarray, radius: float) -> List[Tuple[int, int]]:
    """The one-to-one gated Hungarian pairs `(candidate index, person index)` within `radius`.

    Shared by `candidate_targets` and `matched_person_xy` so the two cannot drift: a divergence between *which*
    candidates count as people and *which* person each one regresses towards would train the position-refinement head against a
    target the classification loss disagrees with.
    """
    idx = np.nonzero(cand_valid)[0]
    if not len(idx) or not len(gt_xy):
        return []
    cost = np.linalg.norm(cand_xy[idx, None, :] - gt_xy[None, :, :], axis=-1)
    gated = np.where(cost > radius, 1e6, cost)
    return [(int(idx[i]), int(j)) for i, j in zip(*linear_sum_assignment(gated)) if gated[i, j] < 1e6]


def candidate_targets(cand_xy: np.ndarray, cand_valid: np.ndarray, gt_xy: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """One-to-one gated Hungarian match of valid candidates to annotated people within `radius`:
    (which candidates are people, which people a candidate covers)."""
    target = np.zeros(len(cand_xy), dtype=bool)
    covered = np.zeros(len(gt_xy), dtype=bool)
    for i, j in _gated_assignment(cand_xy, cand_valid, gt_xy, radius):
        target[i] = covered[j] = True
    return target, covered


#: Half the camera window's width: the crop's 64 one-degree rays about the camera's axis (`SixthSense_Dataset`).
WINDOW_HALF_RAD = math.radians(32)


def in_window(xy: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """Which points `xy` `[..., P, 2]` lie inside their frame's camera window `centre` `[...]` (`SequenceCandidates.window`):
    within `WINDOW_HALF_RAD` of its axis by bearing in this project's laser frame (x = -r sin(phi), y = r cos(phi)),
    round the seam. A frame without a window (NaN) holds every point."""
    off = torch.remainder(torch.atan2(-xy[..., 0], xy[..., 1]) - centre[..., None] + math.pi, 2 * math.pi) - math.pi
    return torch.isnan(centre)[..., None] | (off.abs() <= WINDOW_HALF_RAD)


def matched_person_xy(cand_xy: np.ndarray, cand_valid: np.ndarray, gt_xy: np.ndarray, radius: float) -> np.ndarray:
    """Where the person each candidate matched actually is `[P, 2]`, NaN where it matched nobody.

    **NaN rather than zeros**, because a zero is a real position a metre in front of the sensor and an L1 loss would
    chase it. The matching uses the candidate's **own** position, not its refined one, so the head regresses towards a
    fixed anchor instead of drifting to whichever person it has already moved closest to.
    """
    out = np.full((len(cand_xy), 2), np.nan)
    for i, j in _gated_assignment(cand_xy, cand_valid, gt_xy, radius):
        out[i] = gt_xy[j]
    return out


@dataclass
class SequenceCandidates:
    """One recording, per frame: candidates `[T, P]` (detection-frame xy, score, validity, person target), robot pose `[T, 3]`,
    timestamp, whether the frame is annotated, annotated people `[T, G]` (xy, validity, covered by a candidate), and the nearest
    return per angular sector `[T, S]`, which is what tells a coasting slot apart from free space."""
    xy: np.ndarray
    score: np.ndarray
    valid: np.ndarray
    target: np.ndarray
    pose: np.ndarray
    time: np.ndarray
    annotated: np.ndarray
    gt_xy: np.ndarray
    gt_valid: np.ndarray
    gt_covered: np.ndarray
    features: np.ndarray
    free_range: np.ndarray
    #: Each candidate's class `[T, P]`, `DatasetSpec.classes` order, the person 0 -- every candidate is a person unless the
    #: memory is inclusive (`step3a --inclusive`), so a recording or cache built before classes existed reads as all persons.
    cls: Optional[np.ndarray] = None
    #: The annotated objects of every class but the person `[T, G2, 2]` and their classes `[T, G2]`, -1 where padded: what
    #: an inclusive memory's other classes are scored against. `gt_xy` stays the people, which every other path reads.
    other_xy: Optional[np.ndarray] = None
    other_cls: Optional[np.ndarray] = None
    #: Each frame's camera window `[T]`: the bearing of its axis in the sensor frame, NaN where the frame has none -- every
    #: dataset but Sixth-Sense's `window` view, so a recording or cache built before windows existed holds every candidate.
    #: The memory reads every candidate; the loss and the AP read only those `in_window`.
    window: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.cls is None:
            self.cls = np.zeros(self.score.shape, np.int8)
        if self.window is None:
            self.window = np.full(len(self.score), np.nan, np.float32)
        if self.other_xy is None:
            self.other_xy = np.zeros((len(self.score), 1, 2), np.float32)
        if self.other_cls is None:
            self.other_cls = np.full((len(self.score), 1), -1, np.int8)


SECTOR_BEAMS = BEAM_DIVISOR     # stage 2's bottleneck sits three halvings below the beam grid, so a sector is 8 beams
_ANGLES: Dict[Tuple[str, int, str], torch.Tensor] = {}


@dataclass(frozen=True)
class DatasetSpec:
    """One recording source, and every parameter that is a property of the data rather than of the model.

    This is the per-dataset table the owner asked for: printed at the head of a run and stored in the checkpoint,
    so a result states which sensor, rate and range limit produced it instead of leaving that to whoever
    remembers the command. The values are the measured ones in `memory/dataset-properties.md`, not nominal ones.

    `decimate` keeps every `k`-th beam of the source grid, which is how one common angular spacing is met: FROG
    halved to DROW's 0.5 deg invents nothing, where resampling DROW upward would invent a return on every depth
    edge in a dataset whose unknown readings are already open space.
    """

    name: str
    source_beams: int
    fov_deg: float
    source_spacing_deg: float
    rate_hz: float
    max_range_m: float
    rated_range_m: float
    annotated_share: float
    people_per_annotated_frame: float       # on the test split, as `memory/dataset-properties.md` reports it
    classes: Tuple[str, ...]
    #: The annotation files holding `classes` after the first, which is the person class the trainer reads.
    #: DROW writes one file per class and stage 2 only ever opened `.wp`, so its wheelchairs and walkers --
    #: 56.4% of what its test split annotates -- were trained as background. Naming them here is what lets
    #: the ignore region find them; it does not make them targets, which is the swappable head's job.
    other_detections: Tuple[str, ...]
    #: The per-beam label id of each entry of `classes`, in that order. `make_targets` has used DROW's own
    #: numbering since the baselines were written -- 1 wheelchair, 2 walker, 3 person. Where two classes cover one
    #: beam, the last-listed assignment lets the higher id win, so a person beside a wheelchair stays a person; the
    #: adopted nearest assignment gives the beam to the annotation it is deepest inside, as DROW's own targets do,
    #: whatever its class. The head's columns follow `classes`, not these ids, so the person is column 0 on every
    #: dataset; `class_columns` maps one to the other.
    class_ids: Tuple[int, ...]
    #: The recommended stage-2 label radius of each entry of `classes`, in that order -- `--label-radius`'s default.
    #: DROW's are its own published targets (wheelchair 0.6, walker 0.4, person 0.35 m), adopted 2026-11-09: five seeds
    #: put the person's 0.35 m 2.24 pp above 0.6 m, short of the bar but ahead on four seeds of five, and at 0.6 m an
    #: eighth to a sixth of a person's disk lies nearer a wheelchair or walker (`memory/dataset-properties.md`). FROG
    #: annotates people alone, so nothing claims its disks, and keeps the 0.6 m it was tuned at.
    label_radii_m: Tuple[float, ...]
    dt_average_frames: int
    grid: Callable[[int], np.ndarray]
    loader: Callable[[str, Optional[float], str], object]
    #: The partitions `--frog-mode` may name for this dataset, `official` first. FROG's are its loader's modes;
    #: DROW's other two are tables drawn from its three directories (`takheliped/datasets/drow_partitions.py`).
    partitions: Tuple[str, ...] = ("official",)
    decimate: int = 1

    @property
    def beams(self) -> int:
        return self.source_beams // self.decimate

    @property
    def spacing_deg(self) -> float:
        return self.source_spacing_deg * self.decimate

    @property
    def sectors(self) -> int:
        """The bottleneck profile's width, padded where the three halvings do not divide the beams: DROW's 450 gives 57."""
        return sector_count(self.beams)

    def angles(self) -> np.ndarray:
        """This grid's bearings, built by the dataset's own helper and thinned the same way the scans are."""
        return self.grid(self.source_beams)[::self.decimate]

    def decimated(self, every: int) -> "DatasetSpec":
        return self if every == 1 else replace(self, decimate=self.decimate * every)

    def load(self, split: str, missing_return_m: Optional[float], mode: str = DEFAULT_MODE):
        if mode not in self.partitions:
            raise ValueError(f"{self.name} has no partition {mode!r}; it has {', '.join(self.partitions)}")
        return self.loader(split, missing_return_m, mode)

    def thin(self, scans: np.ndarray) -> np.ndarray:
        """`scans` on this spec's beam grid: every `decimate`-th beam of the loader's own, contiguous for torch."""
        return scans if self.decimate == 1 else np.ascontiguousarray(np.asarray(scans)[..., ::self.decimate])

    def real_people(self, polar: np.ndarray) -> np.ndarray:
        """`polar` `[P, 2]` of (range, bearing), without the labels no sensor of this kind could have produced.

        Applied to every annotation file the spec names, not only the person class: nothing says `.wc` and
        `.wa` are cleaner than `.wp`, and an ignore region drawn around a label 400 m away would silence a beam
        that is reading real space.

        DROW carries four annotations at 316-716 m, all in train (`results/scan_anomalies_drow.json`), in a care
        facility whose S300 is rated to 30 m. A vote regressed towards one is a target the beam it sits on cannot
        reach, and a positive on a beam reading 29.96 m of empty space.

        The threshold is the **sensor's** rated range and not the run's `--max-range-m`, because those answer
        different questions: DROW's 3,165 labels between 10 m and 18 m are real people, kept deliberately by
        training at 29.99 m, where these four are not people at all. Measured, this removes nothing from FROG --
        its labels stop at exactly 10.00 m, its annotation limit, in all three splits.
        """
        people = np.asarray(polar, np.float64).reshape(-1, 2)
        return people if not len(people) else people[people[:, 0] <= self.rated_range_m]


def _frog_loader(split: str, missing_return_m: Optional[float], mode: str):
    """FROG's raw readings, which the detector sanitises itself; rewritten to `missing_return_m` only when one is given,
    for LFE-Peaks' candidates."""
    ds = FROG_Dataset(split=split, mode=mode, auto_download=False, verbose=False)
    return ds if missing_return_m is None else legacy_missing_returns(ds, missing_return_m)


#: DROW's partition built in the loader rather than read from disk: `official` with the training bursts densified.
DENSIFIED = "official-densified"
#: Each densified partition and the partition whose files it is: the training split's bursts densified, val and test
#: the source's own. `geometry-balanced` carries the same recipe as `official` (owner, 2026-11-25).
DENSIFIED_FROM = {DENSIFIED: "official", "geometry-balanced-densified": "geometry-balanced", "balanced-densified": "balanced"}


def source_partition(mode: str) -> str:
    """The partition on disk that `mode` is built from -- itself, except for a densified one, which is its source's files."""
    return DENSIFIED_FROM.get(mode, mode)


def _drow_loader(split: str, missing_return_m: Optional[float], mode: str):
    """`mode` is the partition: `official` is DROW's three directories, the geometry partitions are tables of
    recordings drawn from all three (`takheliped/datasets/drow_partitions.py`, TODO.md row 106).

    `missing_return_m` is not consulted: checked across train, val and test, DROW holds no non-finite and no
    non-positive reading, and writes a missing return as a finite value at the sensor limit (29.96-29.99 m).
    There is nothing to rewrite, and a 29.99 m range limit makes `sanitize_ranges` map the 29.99 marker onto
    "nothing within range" on its own -- which is also why `voting_beams` lets no such beam cast a vote.

    `official-densified` is `official` with the training split's bursts densified by interpolating its own labels onto
    the unannotated scans between them (`utils/densify_bursts.py`); val and test are left as they are.
    `geometry-balanced-densified` is the same for `geometry-balanced`, and `balanced-densified` for `balanced`, the
    partition balanced in its classes as well as its geometry (owner, 2026-12-04).
    """
    ds = DROW_Dataset(split=split, verbose=False, mode=source_partition(mode))
    if mode in DENSIFIED_FROM and split == "train":
        from densify_bursts import densify
        totals = densify(ds)
        print(f"train: DROW's bursts densified -- {totals['kept']} of {totals['intervals']} intervals matched, "
              f"{totals['scans_added']} scans labelled by interpolation", flush=True)
    return ds


def _jrdb_loader(split: str, missing_return_m: Optional[float], mode: str):
    """JRDB's split is DR-SPAAM's, with three of its training recordings as val (`JRDB_SPLITS`), in either partition:
    `official` reads the robot's merged 2D laser, `knee-slice` a 10 cm band at knee height of its two Velodynes, which is
    Li2Former's JRDB input (`utils/extract_jrdb_knee.py`), with Li2Former's rule for ground truth: four returns or more.

    `missing_return_m` is not consulted: `segway/scan_multi` writes a missing return as 26.0 m, past the 25 m limit,
    so `sanitize_ranges` maps it onto "nothing within range" on its own, as DROW's 29.99 m marker is; the slice writes
    an empty bearing with the same marker."""
    if mode == "knee-slice":
        return JRDB_Dataset(JRDB_KNEE_SLICE_PATH, split=split, verbose=False, visible_min_returns=KNEE_VISIBLE_MIN_RETURNS)
    return JRDB_Dataset(split=split, verbose=False)


def _sixth_sense_loader(split: str, missing_return_m: Optional[float], mode: str):
    """Sixth-Sense's camera crop, every split (owner, 2026-11-26): the 64 rays around the head camera's view, where its
    labels are, in the camera's frame. `missing_return_m` is not consulted: an empty ray reads the fused scan's 10 m,
    which is the model's range, so `sanitize_ranges` reads it as nothing within range."""
    return SixthSense_Dataset(split=split, partition=mode, view="crop", verbose=False)


def _sixth_sense_tracker_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The camera crop on the head camera's tracker labels on every split, test included: train's and val's own setup,
    where the test is otherwise scored against OptiTrack (owner, 2026-12-03)."""
    return SixthSense_Dataset(split=split, partition=mode, view="crop", verbose=False, labels="sensor")


def _sixth_sense_circle_loader(split: str, missing_return_m: Optional[float], mode: str):
    """Sixth-Sense's full circle against OptiTrack: the test recording only, the scope of the authors' figures."""
    return SixthSense_Dataset(split=split, partition=mode, view="circle", verbose=False)


def _sixth_sense_window_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The full circle as input on every split, the crop's labels -- the head camera's tracker on train and val, OptiTrack
    on the test recording -- in the sensor's frame, and each frame's camera window, which stage 3 is trained and scored
    inside (owner, 2026-12-04). Stage 2 stays the crop-trained one, wrapped round the circle (`stamp_circular.py`)."""
    return SixthSense_Dataset(split=split, partition=mode, view="window", verbose=False)


def _sixth_sense_window_tracker_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The same, on the head camera's tracker on every split, test included: val's own setup."""
    return SixthSense_Dataset(split=split, partition=mode, view="window", verbose=False, labels="sensor")


def _sixth_sense_circle_gated_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The full circle with `one_sided` on the rays whose flicker over the recording exceeds `FLICKER_GATE` alone."""
    return SixthSense_Dataset(split=split, partition=mode, view="circle", verbose=False, denoise="one-sided-gated")


def _sixth_sense_one_sided_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The camera's crop through `one_sided`, every split: training and val read the same rule as the circle's test."""
    return SixthSense_Dataset(split=split, partition=mode, view="crop", verbose=False, denoise="one-sided")


def _sixth_sense_circle_one_sided_loader(split: str, missing_return_m: Optional[float], mode: str):
    """The same full circle, each scan through `one_sided` over its newest three: whether the fused scan's
    frame-to-frame flicker costs accuracy, read with no training."""
    return SixthSense_Dataset(split=split, partition=mode, view="circle", verbose=False, denoise="one-sided")


#: FROG, whose `rate_hz` is the corrected 40.01 Hz, not the 26.2 Hz median of its bunched stamps.
FROG = DatasetSpec(name="frog", source_beams=720, fov_deg=180.0, source_spacing_deg=0.25, rate_hz=40.01,
                   max_range_m=MAX_RANGE_M, rated_range_m=61.0, annotated_share=1.0, people_per_annotated_frame=3.06,
                   classes=("pedestrian",), other_detections=(), class_ids=(3,), label_radii_m=(LABEL_RADIUS_M,), dt_average_frames=32,
                   grid=frog_laser_angles, loader=_frog_loader, partitions=("official", "transferred", "balanced"))
#: DROW at its own sensor limit, the owner's call: a 10 m model cannot represent the 7.3% of its labels past 10 m.
DROW = DatasetSpec(name="drow", source_beams=450, fov_deg=224.5, source_spacing_deg=0.5, rate_hz=12.70,
                   max_range_m=29.99, rated_range_m=30.0, annotated_share=0.05, people_per_annotated_frame=0.81,
                   classes=("pedestrian", "wheelchair", "walker"), other_detections=("det_wc", "det_wa"),
                   class_ids=(3, 1, 2), label_radii_m=(0.35, 0.6, 0.4), dt_average_frames=32, grid=drow_laser_angles,
                   loader=_drow_loader, partitions=("official", "geometry-balanced", "geometry-shifted", "balanced", "official-places-50",
                               "official-places-25", *DENSIFIED_FROM))
#: JRDB's merged laser, read as DR-SPAAM reads it (owner, 2026-11-14): `scan_multi` on DR-SPAAM's full-circle grid, at the
#: driver's own 25 m. Measured on the extracted files: 14.99 Hz, 96% of scans labelled, and 7.53 labels the laser sees per
#: labelled test frame -- of 20.8 labelled within 25 m. The label radius is the visibility radius, 0.4 m: in a crowd
#: FROG's 0.6 m disk reaches the next person. `knee-slice` is the same split from the Velodynes' knee-height band, on the
#: same grid and limits; its frames come at the Velodynes' 14.8 Hz, which the spec's 14.99 Hz does not separate.
JRDB = DatasetSpec(name="jrdb", source_beams=1091, fov_deg=360.0, source_spacing_deg=360.0 / 1090, rate_hz=14.99,
                   max_range_m=25.0, rated_range_m=25.0, annotated_share=0.96, people_per_annotated_frame=7.53,
                   classes=("pedestrian",), other_detections=(), class_ids=(3,), label_radii_m=(0.4,), dt_average_frames=32,
                   grid=jrdb_laser_angles, loader=_jrdb_loader, partitions=("official", "knee-slice"))
#: Sixth-Sense (Arreghini et al., ARSO 2026): the fused 360-ray scan of a 95 mm and a 329 mm laser, read as the camera's
#: 64-ray crop -- training, val and the headline test -- and, as a second dataset for scoring only, as the full circle
#: of its OptiTrack test recording. People per frame are the test's: 0.35 inside the camera's view, 2.38 round the circle.
#: The label radius is JRDB's 0.4 m, its recipe being JRDB's (owner, 2026-11-26). Its partitions are `official`, the
#: released model's, `balanced`, where no session -- a room on a day -- crosses a split (owner, 2026-12-04), and
#: `geometry-balanced`; each also `-sanitized` and `-stall-unscored`, for the stalled laser of its test (2026-12-05).
SIXTH_SENSE = DatasetSpec(name="sixth-sense", source_beams=64, fov_deg=64.0, source_spacing_deg=1.0, rate_hz=10.0,
                          max_range_m=10.0, rated_range_m=10.0, annotated_share=1.0, people_per_annotated_frame=0.35,
                          classes=("pedestrian",), other_detections=(), class_ids=(3,), label_radii_m=(0.4,),
                          dt_average_frames=32, grid=crop_angles, loader=_sixth_sense_loader,
                          partitions=SIXTH_SENSE_PARTITION_NAMES)
SIXTH_SENSE_CIRCLE = replace(SIXTH_SENSE, name="sixth-sense-circle", source_beams=360, fov_deg=360.0,
                             people_per_annotated_frame=2.38, grid=circle_angles, loader=_sixth_sense_circle_loader)
SIXTH_SENSE_CIRCLE_ONE_SIDED = replace(SIXTH_SENSE_CIRCLE, name="sixth-sense-circle-one-sided", loader=_sixth_sense_circle_one_sided_loader)
SIXTH_SENSE_ONE_SIDED = replace(SIXTH_SENSE, name="sixth-sense-one-sided", loader=_sixth_sense_one_sided_loader)
SIXTH_SENSE_CIRCLE_GATED = replace(SIXTH_SENSE_CIRCLE, name="sixth-sense-circle-one-sided-gated", loader=_sixth_sense_circle_gated_loader)
SIXTH_SENSE_TRACKER = replace(SIXTH_SENSE, name="sixth-sense-tracker", loader=_sixth_sense_tracker_loader)
#: The full circle as stage 3's input, its loss and its AP inside the camera's window (`in_window`): the crop's people
#: per frame, on the circle's grid.
SIXTH_SENSE_WINDOW = replace(SIXTH_SENSE_CIRCLE, name="sixth-sense-window", people_per_annotated_frame=0.35, loader=_sixth_sense_window_loader)
SIXTH_SENSE_WINDOW_TRACKER = replace(SIXTH_SENSE_WINDOW, name="sixth-sense-window-tracker", loader=_sixth_sense_window_tracker_loader)
DATASETS = {spec.name: spec for spec in (FROG, DROW, JRDB, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, SIXTH_SENSE_CIRCLE_ONE_SIDED,
                                         SIXTH_SENSE_ONE_SIDED, SIXTH_SENSE_CIRCLE_GATED, SIXTH_SENSE_TRACKER, SIXTH_SENSE_WINDOW,
                                         SIXTH_SENSE_WINDOW_TRACKER)}
#: Every partition `--frog-mode` accepts; each dataset refuses the others' (`DatasetSpec.load`).
PARTITIONS = tuple(dict.fromkeys(p for spec in DATASETS.values() for p in spec.partitions))
DEFAULT_DATASET = "frog"        # so every command and every number measured before this flag existed is unchanged


def parameter_table(spec: DatasetSpec, max_range_m: Optional[float] = None) -> str:
    """`spec` as one printable block: what a run is reading, printed where its log begins.

    `max_range_m` overrides the dataset's own where a run was given `--max-range-m`, because the limit a model
    was trained at is the one that has to be reported beside its number.
    """
    rows = [("dataset", spec.name),
            ("beams", f"{spec.beams}" + (f" (every {spec.decimate} of {spec.source_beams})" if spec.decimate > 1 else "")),
            ("field of view", f"{spec.fov_deg:g} deg"),
            ("spacing", f"{spec.spacing_deg:g} deg per beam"),
            ("sectors", f"{spec.sectors} of {SECTOR_BEAMS} beams"),
            ("rate", f"{spec.rate_hz:g} Hz"),
            ("annotated scans", f"{100 * spec.annotated_share:g}%"),
            ("people per annotated frame", f"{spec.people_per_annotated_frame:g}"),
            ("classes", ", ".join(spec.classes)),
            ("range limit", f"{spec.max_range_m if max_range_m is None else max_range_m:g} m"),
            ("sensor rated to", f"{spec.rated_range_m:g} m, past which a label is corrupt"),
            ("dt average", f"{spec.dt_average_frames} intervals")]
    width = max(len(key) for key, _ in rows)
    return "\n".join(f"  {key.ljust(width)}  {value}" for key, value in rows)


def unlearnable_labels(people_polar: Sequence[np.ndarray], max_range_m: float) -> Optional[str]:
    """One line naming the labels `max_range_m` cannot represent, or `None` when there are none.

    `sanitize_ranges` maps every reading at or past the limit onto it, so a person at 12 m reaches a 10 m model
    as a beam reporting empty space at 10 m -- while the target is still placed, which asks the loss for a
    detection the input cannot support. On DROW at FROG's default 10 m that is 8% of the test labels, and
    nothing about the run would otherwise say so.

    It reports rather than refuses, because item 74 runs this configuration deliberately: a FROG-trained model
    carries FROG's 10 m onto DROW, and the restricted-label column is what it is scored against.
    """
    ranges = np.concatenate([np.asarray(p, np.float64).reshape(-1, 2)[:, 0] for p in people_polar]) \
        if len(people_polar) else np.zeros(0)
    past = ranges >= max_range_m
    if not past.any():
        return None
    return (f"  ** {int(past.sum())} of {len(ranges)} labels ({100 * past.mean():.1f}%) lie at or past the "
            f"{max_range_m:g} m range limit, out to {ranges.max():.1f} m: sanitize_ranges() flattens their beams "
            f"to the limit, so these are targets the input cannot support.")


def dataset_spec(args) -> DatasetSpec:
    """The dataset a run reads, with `--beam-stride` applied. Every subcommand resolves it the same way."""
    return DATASETS[getattr(args, "dataset", DEFAULT_DATASET)].decimated(getattr(args, "beam_stride", 1))


def laser_angles(device, spec: DatasetSpec = FROG) -> torch.Tensor:
    """`spec`'s beam grid on `device`, cached: `ObjectMemory` needs it to map a slot's bearing to a sector."""
    key = (spec.name, spec.decimate, str(device))
    if key not in _ANGLES:
        _ANGLES[key] = torch.from_numpy(spec.angles()).to(device)
    return _ANGLES[key]


def build_candidates(ds, candidates_of, top_p: int, radius: float, recordings: int = 0,
                     spec: DatasetSpec = FROG) -> List[SequenceCandidates]:
    """Candidates for every recording of `ds`: `candidates_of(s)` gives recording `s`'s per-frame candidates `(score, x, y)` `[K, 3]`
    with the detector's features `[K, C]`, and for an inclusive memory each candidate's class `[K]` as a third element; the
    `top_p` best per frame are kept, with annotations attached. A candidate is a target for a label of its own class only."""
    def xy_of(polar) -> np.ndarray:
        return np.array([project_cartesian_from_polar(r, phi) for r, phi in spec.real_people(polar)], dtype=np.float64).reshape(-1, 2)

    out = []
    windows = getattr(ds, "windows", None)
    for s in range(min(recordings, len(ds.scans)) if recordings else len(ds.scans)):
        scans = spec.thin(np.asarray(ds.scans[s], np.float32))
        n = len(scans)
        annotated = np.zeros(n, dtype=bool)
        people = [np.empty((0, 2))] * n
        others: List[Tuple[np.ndarray, ...]] = [tuple(np.empty((0, 2)) for _ in spec.other_detections)] * n
        for d in range(len(ds.det_id[s])):
            i = int(ds.idet2iscan[s][d])
            annotated[i] = True
            people[i] = xy_of(ds.det_wp[s][d])
            others[i] = tuple(xy_of(getattr(ds, name)[s][d]) for name in spec.other_detections)
        g = max(1, max(len(p) for p in people))
        g2 = max(1, max(sum(len(o) for o in frame) for frame in others))
        frames = candidates_of(s)
        seq = SequenceCandidates(
            xy=np.zeros((n, top_p, 2), np.float32), score=np.zeros((n, top_p), np.float32), valid=np.zeros((n, top_p), bool),
            target=np.zeros((n, top_p), bool), pose=np.asarray(ds.odoms[s]["xya"], np.float32), time=np.asarray(ds.scan_time[s], np.float64),
            annotated=annotated, gt_xy=np.zeros((n, g, 2), np.float32), gt_valid=np.zeros((n, g), bool), gt_covered=np.zeros((n, g), bool),
            features=np.zeros((n, top_p, frames[0][1].shape[1] if frames else 0), np.float16),
            free_range=free_range_profile(torch.from_numpy(scans), spec.sectors, spec.max_range_m).numpy().astype(np.float16),
            cls=np.zeros((n, top_p), np.int8), other_xy=np.zeros((n, g2, 2), np.float32), other_cls=np.full((n, g2), -1, np.int8),
            window=None if windows is None else np.asarray(windows[s], np.float32),
        )
        for i, (c, f, *k) in enumerate(frames):
            k = np.asarray(k[0] if k else np.zeros(len(c)), np.int8)
            order = np.argsort(-c[:, 0], kind="stable")[:top_p]
            c, f, k = c[order], f[order], k[order]
            seq.xy[i, :len(c)], seq.score[i, :len(c)], seq.valid[i, :len(c)], seq.features[i, :len(c)] = c[:, 1:], c[:, 0], True, f
            seq.cls[i, :len(c)] = k
            m = len(people[i])
            seq.gt_xy[i, :m], seq.gt_valid[i, :m] = people[i], True
            labelled = [(cc, xy) for cc, objects in enumerate(others[i], start=1) for xy in objects]
            if labelled:
                seq.other_cls[i, :len(labelled)] = [cc for cc, _ in labelled]
                seq.other_xy[i, :len(labelled)] = [xy for _, xy in labelled]
            if annotated[i]:
                seq.target[i], seq.gt_covered[i, :m] = candidate_targets(seq.xy[i], seq.valid[i] & (seq.cls[i] == 0), people[i], radius)
                for cc, objects in enumerate(others[i], start=1):
                    seq.target[i] |= candidate_targets(seq.xy[i], seq.valid[i] & (seq.cls[i] == cc), objects, radius)[0]
        out.append(seq)
    return out


@dataclass
class Split:
    """Every recording of a split packed end to end: `SequenceCandidates` fields concatenated over frames, people padded to
    one width, with each recording's first frame offset and length."""
    data: SequenceCandidates
    offsets: np.ndarray
    lengths: np.ndarray
    dt: np.ndarray


def without_odometry(split: Split) -> Split:
    """`split` as if the robot never moved: every pose `(0, 0, 0)`, so the memory's world frame is the sensor's own.
    A trained stage 3 scored on it shows what the odometry it was given is worth to it, with no retraining."""
    return replace(split, data=replace(split.data, pose=np.zeros_like(split.data.pose)))


def without_features(split: Split) -> Split:
    """`split` with no decoder features on its candidates (the default memory since 2026-11-25): the memory then reads each
    candidate's score and place alone, so it is not tied to the stage 2 whose features it trained on."""
    return replace(split, data=replace(split.data, features=split.data.features[..., :0]))


def with_class_features(split: Split, classes: int) -> Split:
    """`split` with each candidate's class as its only feature, one-hot over `classes` (`step3a --inclusive`): what the
    inclusive memory reads beside score and place."""
    return replace(split, data=replace(split.data, features=np.eye(classes, dtype=np.float16)[split.data.cls.astype(np.int64)]))


def frame_periods(time: np.ndarray, offsets: np.ndarray, lengths: np.ndarray, frames: int) -> np.ndarray:
    """Stage 3's time step for every frame `[F]` of recordings packed end to end: a causal running average of the stamped intervals, the
    plain mean until `frames` intervals have passed and an exponential average with rate `1 / frames` after, clipped to
    `[MIN_DT_S, MAX_DT_S]`. One stamped interval is never trusted: FROG stamps 40 Hz scans in bunches of 38 ms, 38 ms and under 0.1 ms,
    and a division by one of those sent slot velocities to several m/s. A recording's first frame has no elapsed time."""
    out = np.full(len(time), MIN_DT_S)
    for offset, n in zip(offsets, lengths):
        average = 0.0
        for t in range(1, n):
            interval = min(max(time[offset + t] - time[offset + t - 1], 0.0), MAX_DT_S)
            average += max(1.0 / t, 1.0 / frames) * (interval - average)
            out[offset + t] = min(max(average, MIN_DT_S), MAX_DT_S)
    return out


def mean_frame_period(time: np.ndarray, offsets: np.ndarray, lengths: np.ndarray) -> float:
    """Seconds per frame of recordings packed end to end: the shared `frame_period_s`, which is robust to bunched stamps, unlike
    any single interval or their median. Turns durations in seconds into frame counts."""
    return frame_period_s([time[int(o):int(o) + int(n)] for o, n in zip(offsets, lengths)])


def pack(seqs: Sequence[SequenceCandidates], spec: DatasetSpec = FROG) -> Split:
    g = max(s.gt_xy.shape[1] for s in seqs)
    g2 = max(s.other_xy.shape[1] for s in seqs)
    widened = []
    for s in seqs:
        pad, pad2 = g - s.gt_xy.shape[1], g2 - s.other_xy.shape[1]
        widened.append(replace(
            s, gt_xy=np.pad(s.gt_xy, ((0, 0), (0, pad), (0, 0))), gt_valid=np.pad(s.gt_valid, ((0, 0), (0, pad))),
            gt_covered=np.pad(s.gt_covered, ((0, 0), (0, pad))), other_xy=np.pad(s.other_xy, ((0, 0), (0, pad2), (0, 0))),
            other_cls=np.pad(s.other_cls, ((0, 0), (0, pad2)), constant_values=-1),
        ))
    data = SequenceCandidates(**{f.name: np.concatenate([getattr(s, f.name) for s in widened]) for f in fields(SequenceCandidates)})
    lengths = np.array([len(s.time) for s in seqs])
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return Split(data, offsets, lengths, frame_periods(data.time, offsets, lengths, spec.dt_average_frames))


def decimate(split: Split, keep: np.ndarray, dt_mode: str = "exact", spec: DatasetSpec = FROG) -> Split:
    """`split` with only the frames `keep` marks, as if the sensor had stalled.

    The recurrence comparison found the three recurrences tie, and this is the experiment that asks whether the adopted rule's one
    distinguishing property -- decaying over **real elapsed time** -- is worth anything. It cannot be asked on FROG as
    recorded: `frame_periods` averages the stamped intervals over the dataset's window, rightly, so at a
    near-constant 40.01 Hz the model has only ever seen a constant step and `exp(-dt * rate)` has been a fixed per-slot
    decay factor by construction. Dropping frames creates the gaps; `dt_mode` decides what the model is told about them.

        "exact"     the gap reaches `dt` as `(k+1) x` the local averaged rate. Legitimate precisely because the drops
                    are synthesised here, so `k` is known rather than read off one of FROG's bunched stamps -- the
                    robust averaged rate is kept and only an exact integer multiplier is applied. Asks whether the
                    mechanism is worth anything **when it actually gets `dt`**.
        "averaged"  the surviving stamps go back through `frame_periods`, which is what the shipped pipeline does. Asks
                    whether **today's pipeline** rides out dropouts better with the adopted rule. A single drop moves a
                    32-interval average by under a millisecond, so this mode is expected to be nearly blind to light
                    decimation -- and the gap between the two modes prices what the averaging discards.

    Gaps are measured inside a recording, never across the boundary between two: recordings are packed end to end and
    their stamps are far apart. A recording's first surviving frame carries `MIN_DT_S`, as its original first frame
    does, and a recording that loses every frame is dropped rather than kept empty, which would hand `evaluate` a stream
    with nothing in it. Keeping every frame reproduces `split` exactly in both modes, so a severity sweep's zero point
    is the baseline rather than a near-miss of it.
    """
    if dt_mode not in DT_MODES:
        raise ValueError(f"dt_mode must be one of {list(DT_MODES)}, not {dt_mode!r}")
    keep = np.asarray(keep, bool)
    if keep.shape != (len(split.data.time),):
        raise ValueError(f"keep must carry one flag per packed frame ({len(split.data.time)}), not {keep.shape}")

    lengths, survivors, steps = [], [], []
    for offset, n in zip(split.offsets, split.lengths):
        inside = np.flatnonzero(keep[int(offset):int(offset) + int(n)])
        if not len(inside):
            continue
        lengths.append(len(inside))
        survivors.append(int(offset) + inside)
        gaps = np.diff(inside)
        steps.append(np.concatenate([[MIN_DT_S], np.minimum(gaps * split.dt[int(offset) + inside[1:]], MAX_DT_S)]))

    index = np.concatenate(survivors)
    data = SequenceCandidates(**{f.name: getattr(split.data, f.name)[index] for f in fields(SequenceCandidates)})
    lengths = np.array(lengths)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    dt = np.concatenate(steps) if dt_mode == "exact" else frame_periods(data.time, offsets, lengths, spec.dt_average_frames)
    return Split(data, offsets, lengths, dt)


class StreamSampler:
    """Streams through whole recordings for truncated backpropagation. Each of `batch` streams plays a recording from its first
    frame, then takes the next one from a shared shuffled queue, so every recording is played once per pass."""

    def __init__(self, lengths: Sequence[int], batch: int, rng: np.random.Generator):
        self.lengths, self.rng = list(lengths), rng
        self.queue: List[int] = []
        self.current = [self._next_recording() for _ in range(batch)]
        self.position = [0] * batch

    def _next_recording(self) -> int:
        if not self.queue:
            self.queue = [int(i) for i in self.rng.permutation(len(self.lengths))]
        return self.queue.pop()

    def next_chunk(self, frames: int, reset_prob: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`[batch, frames]` recording index, frame index, and whether memory starts empty at that frame: at every recording's
        first frame, and at a chunk's first frame with probability `reset_prob`."""
        b = len(self.current)
        seq, frame, reset = np.zeros((b, frames), np.int64), np.zeros((b, frames), np.int64), np.zeros((b, frames), bool)
        for s in range(b):
            chunk_reset = self.rng.random() < reset_prob
            for t in range(frames):
                if self.position[s] >= self.lengths[self.current[s]]:
                    self.current[s], self.position[s] = self._next_recording(), 0
                seq[s, t], frame[s, t] = self.current[s], self.position[s]
                reset[s, t] = self.position[s] == 0 or (t == 0 and chunk_reset)
                self.position[s] += 1
        return seq, frame, reset


class EarlyStopping:
    """Stop once `patience_evals` evaluations pass without a new best, never before `min_epochs`, always at `max_epochs`.

    There is no time budget: epochs and patience bound a run, and a wall-clock cap only ever truncated a healthy one (the DR-SPAAM
    reproduction, and the slot study's first full-curriculum run, which died inside its first chunk-length stage at 6 h)."""

    def __init__(self, patience_evals: int, min_epochs: float, max_epochs: float):
        self.patience_evals, self.min_epochs, self.max_epochs = patience_evals, min_epochs, max_epochs
        self.best = -math.inf
        self.since_best = 0

    def state(self) -> Dict[str, float]:
        """What a resumed run has to restore: the bar and how many evaluations have missed it."""
        return dict(best=self.best, since_best=self.since_best)

    def update(self, metric: float) -> bool:
        """Record one evaluation; True if it is a new best."""
        if metric > self.best:
            self.best, self.since_best = metric, 0
            return True
        self.since_best += 1
        return False

    def should_stop(self, epoch: float) -> bool:
        return epoch >= self.max_epochs or (epoch >= self.min_epochs and self.since_best >= self.patience_evals)


class BestCheckpoint:
    """The best checkpoint of a whole run, whatever epoch or chunk-length stage produced it: `offer` saves only a strictly better,
    defined metric, so an optimizer restart or a worse later stage can never overwrite a better model."""

    def __init__(self, path: Path):
        self.path = path
        self.best = -math.inf
        self.saved = False

    def state(self) -> Dict[str, object]:
        """What a resumed run has to restore, so a worse epoch after a crash cannot overwrite a better saved model."""
        return dict(best=self.best, saved=self.saved)

    def offer(self, metric: float, checkpoint: dict) -> bool:
        if not metric > self.best:
            return False
        self.best = metric
        torch.save(checkpoint, self.path)
        self.saved = True
        return True


class PeriodicCheckpoint:
    """Checkpoints kept every `epochs` of training whatever they score, alongside `BestCheckpoint`'s single best, so test AP can be
    measured against training duration instead of only at the run's best. `epochs` of 0 keeps none.
    An evaluation landing a little early still counts, within `EPOCH_TOLERANCE` of the interval, because iterations rarely divide an
    epoch exactly -- step 2's land at 0.2499, 0.4998 and so on."""

    def __init__(self, directory: Path, stem: str, epochs: float):
        self.directory, self.stem, self.epochs = directory, stem, epochs
        self.due = epochs
        self.saved: List[Path] = []

    def state(self) -> Dict[str, object]:
        """What a resumed run has to restore: when the next periodic checkpoint is due, and the ones already written."""
        return dict(due=self.due, saved=list(self.saved))

    def offer(self, epoch: float, checkpoint: dict) -> Optional[Path]:
        """Save `checkpoint` when this evaluation reaches the next multiple of `epochs`; the path written, or None. Intervals that
        pass together save once, not once each."""
        if not self.epochs or epoch < self.due - self.epochs * EPOCH_TOLERANCE:
            return None
        path = self.directory / f"{self.stem}.epoch{epoch:.2f}.pth"
        torch.save(checkpoint, path)
        self.saved.append(path)
        self.due = (math.floor(epoch / self.epochs + EPOCH_TOLERANCE) + 1) * self.epochs
        return path


def plateau_schedule(optimizer: torch.optim.Optimizer, factor: float, patience_evals: int, min_lr: float) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Cut the learning rate by `factor` once `patience_evals` evaluations in a row fail to improve val AP, never below `min_lr`;
    step it with each evaluation's AP."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=factor, patience=patience_evals, min_lr=min_lr)


def exponential_schedule(optimizer: torch.optim.Optimizer, min_lr: float, iterations: int) -> torch.optim.lr_scheduler.LambdaLR:
    """DR-SPAAM's learning rate (its `_ExpDecayScheduler`), stepped every iteration: geometric from the optimizer's rate down to
    `min_lr` over `iterations` steps, then held there: DR-SPAAM's own schedule, adopted for stage 2."""
    ratio = min_lr / optimizer.param_groups[0]["lr"]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: ratio ** min(1.0, step / iterations))


def gradient_verdict(loss: float, grad_norm: float, skipped: int, limit: int = GRAD_SKIP_LIMIT) -> str:
    """What to do with this iteration: `take` it, `skip` it, or `stop` the run.

    A gradient norm that overflows float32 is survivable: `clip_grad_norm_` divides by it, so the update is zeroed and the next
    iteration continues from the same weights. Treating that as fatal once ended a healthy run at its best epoch.
    A non-finite loss means the model itself is gone, and a stream of overflowing steps means it is going.
    """
    if not math.isfinite(loss):
        return "stop"
    if math.isfinite(grad_norm):
        return "take"
    return "stop" if skipped >= limit else "skip"


def clip_state_grad(grad: torch.Tensor, bound: float, counter: Optional[List[int]] = None) -> torch.Tensor:
    """Bound one frame's gradient at the carried slot state, so a long chunk cannot compound.

    `GRAD_CLIP` acts on the parameters once `backward` has already finished, which is far too late: the Slot-Attention arm
    overflowed *inside* the backward pass, where the gradient reaching the carried state grew 2.1x per frame and was
    infinite some 60 frames before the chunk's end. Bounding each frame's gradient as it is produced removes the
    compounding and **touches nothing in the forward pass**, so the function being trained is unchanged and only the
    estimator differs -- which is why this is a flag on the recurrence that needs it rather than a change to the model.
    A non-finite gradient is zeroed **entirely**, not component-wise: if any one component overflowed, the direction the
    rest describes is not trustworthy either, and propagating it turns the whole remaining chunk into NaN.
    `counter` records `[bitten, seen]` so an arm can report
    how often the bound actually fired; an arm it fires on constantly is an arm whose number needs that caveat.
    """
    if counter is not None:
        counter[1] += 1
    norm = grad.norm()
    if not bool(torch.isfinite(norm)):
        if counter is not None:
            counter[0] += 1
        return torch.zeros_like(grad)
    if counter is not None and bool(norm > bound):
        counter[0] += 1
    return grad * (bound / norm).clamp(max=1.0)


def non_finite_summary(named: Dict[str, torch.Tensor]) -> str:
    """Which of these tensors hold a NaN or an infinity, and how many. The epoch-level guard fires up to 151 iterations after a run
    breaks and its traceback points at the guard itself, so this names what was already broken at the iteration that did it."""
    parts = []
    for name, tensor in named.items():
        if tensor is None or tensor.numel() == 0 or not tensor.dtype.is_floating_point:
            continue
        nans, infs = int(torch.isnan(tensor).sum()), int(torch.isinf(tensor).sum())
        if nans or infs:
            parts.append(f"{name} ({nans} NaN, {infs} inf of {tensor.numel()})")
    return ", ".join(parts)


def nan_diagnosis(model: ObjectMemory, out, loss: float, grad_norm: float) -> str:
    """Everything worth knowing at the first iteration whose loss or gradient is not finite: which outputs, which slot state, which
    parameters and which gradients had already gone bad."""
    outputs = {"candidate_logit": out.candidate_logit, "slot_logit": out.slot_logit, "slot_xy": out.slot_xy,
               "slots.state": out.slots.state, "slots.value": out.slots.value, "slots.position": out.slots.position,
               "slots.velocity": out.slots.velocity}
    parameters = {name: p.detach() for name, p in model.named_parameters()}
    gradients = {f"grad {name}": p.grad for name, p in model.named_parameters() if p.grad is not None}
    worst = sorted(((float(p.detach().abs().max()), name) for name, p in model.named_parameters()), reverse=True)[:3]
    return (f"loss {loss}, gradient norm {grad_norm}\n"
            f"  outputs not finite: {non_finite_summary(outputs) or 'none'}\n"
            f"  parameters not finite: {non_finite_summary(parameters) or 'none'}\n"
            f"  gradients not finite: {non_finite_summary(gradients) or 'none'}\n"
            f"  largest parameters: " + ", ".join(f"{name} max|w| {value:.3f}" for value, name in worst))


def training_fault(first_candidate_ap: float, candidate_ap: float, loss: float, tolerance: float = CANDIDATE_AP_TOLERANCE) -> Optional[str]:
    """Why this run should stop now, or None. The candidates' validation AP is read from the cache and cannot depend on the model,
    so it moving means the data on the device has gone bad; a loss of exactly zero or a non-finite one means the model has. Both
    have happened here mid-run, and six epochs were burned before the process died (`memory/gotchas.md`)."""
    if math.isfinite(first_candidate_ap) and math.isfinite(candidate_ap) and abs(candidate_ap - first_candidate_ap) > tolerance:
        return (f"the candidates' val AP moved from {first_candidate_ap:.2%} to {candidate_ap:.2%}, but it is read from the cache and "
                "cannot depend on the model: the data on the device is corrupt")
    if not math.isfinite(loss) or loss == 0.0:
        return f"the training loss is {loss}, so the model is no longer learning anything"
    return None


def rng_snapshot(rng: np.random.Generator) -> Dict[str, object]:
    """Both random streams a run draws from, for `rng_restore`."""
    return dict(torch=torch.get_rng_state(), numpy=rng.bit_generator.state)


def rng_restore(snapshot: Dict[str, object], rng: np.random.Generator) -> None:
    torch.set_rng_state(snapshot["torch"])
    rng.bit_generator.state = snapshot["numpy"]


def save_resume(path: Path, **state) -> None:
    """Write a run's state so a crash costs the time since the last evaluation instead of the whole run (`memory/gotchas.md`: a
    driver bugcheck took a healthy 3.5 h run on 2026-09-22). Written beside the target and renamed, so a crash during the save
    itself cannot leave a half-written file in its place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_resume(path: Path, resume: bool, frog_mode: Optional[str] = None) -> Optional[Dict[str, object]]:
    """The state `save_resume` wrote, or None when not resuming, when there is nothing to resume from, or when the file cannot be
    read -- a run that has to start over is better than one that starts from rubble.

    `frog_mode` is refused rather than ignored when it disagrees with what the resume file was written under. Every
    queued job passes `--resume`, so a chain relaunched with a different partition would otherwise carry on from the
    other partition's weights and optimiser and report the result under this partition's name. A file written before
    the field existed says nothing and is allowed, because it can only be an `official` run.
    """
    if not resume or not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        print(f"ignoring {path}: {error}", flush=True)
        return None
    stored = state.get("frog_mode")
    if frog_mode is not None and stored is not None and stored != frog_mode:
        raise SystemExit(f"{path} was written under FROG '{stored}' and this run is '{frog_mode}'. Resuming would "
                         f"continue the other partition's run under this one's name. Delete it, or point --out-dir "
                         f"somewhere else.")
    return state


def periodic_reset(since_s: np.ndarray, dt: np.ndarray, interval_s: Optional[float]):
    """Which streams `[B]` empty their memory this frame, and the updated time since each last did. With no
    interval nothing resets, which is how a run is scored normally."""
    elapsed = since_s + dt
    if not interval_s:
        return np.zeros(len(elapsed), dtype=bool), elapsed
    due = elapsed >= interval_s
    return due, np.where(due, 0.0, elapsed)


def sample_drift(rng: np.random.Generator, streams: int, max_drift_m_per_s: float, max_heading_deg_per_s: float):
    """One odometry drift rate per stream, uniform over `[0, max]`. Redrawn each chunk, so a stream is not tied to one
    rate for a whole run and the model sees the band E2 measured -- wheel odometry at FROG's speeds drifts 0.005-0.025 m/s, and
    the room frame's advantage inverts somewhere inside it."""
    return rng.uniform(0.0, max_drift_m_per_s, streams), rng.uniform(0.0, max_heading_deg_per_s, streams)


def chunk_elapsed(dt: np.ndarray, reset: np.ndarray, carry: np.ndarray):
    """Seconds each stream has run since its memory was last emptied, per frame of a chunk `[B, T]`, plus the value to carry
    into the next chunk. Drift accumulates from the frame the slots were created in, so the clock restarts wherever memory does."""
    elapsed = np.zeros_like(dt, dtype=np.float64)
    running = np.asarray(carry, dtype=np.float64).copy()
    for t in range(dt.shape[1]):
        running = np.where(reset[:, t], 0.0, running + dt[:, t])
        elapsed[:, t] = running
    return elapsed, running


DRIFT_TURN_S = 60.0     # the drift's slow wander: its direction turns, and the heading error's sign moves, a radian a minute


def perturb_poses(pose: np.ndarray, elapsed_s: np.ndarray, drift_m_per_s, heading_deg_per_s) -> np.ndarray:
    """Odometry as a drifting estimate rather than ground truth, a deterministic function of how long each stream has run.

    The translation error moves at exactly `drift_m_per_s` along a direction turning a radian every `DRIFT_TURN_S`, and the
    heading error turns at up to `heading_deg_per_s` with a sign that wanders on the same time constant. So the pose's
    frame-to-frame inconsistency -- what a slot keyed on room coordinates suffers between the scans that wrote and read it
    -- is the labelled rate at every elapsed time, and over a span short against a minute the error is the rate times the
    time, as real odometry drifts. The model this replaces scaled a fast wander by the elapsed time, so its rate grew with
    the clock and a sweep's severity followed the recordings' length (`CHANGELOG.md`, 2026-11-28).

    Either rate may be a scalar, as evaluation uses it, or one rate per stream `[B]`, as training does: domain
    randomisation needs every stream on its own rate, so the model sees the whole band rather than one point in it.
    """
    if not np.any(drift_m_per_s) and not np.any(heading_deg_per_s):
        return pose
    out = np.array(pose, dtype=np.float32, copy=True)
    turn = np.asarray(elapsed_s, np.float64) / DRIFT_TURN_S
    out[:, 0] += (drift_m_per_s * DRIFT_TURN_S * np.sin(turn)).astype(np.float32)
    out[:, 1] += (drift_m_per_s * DRIFT_TURN_S * (1.0 - np.cos(turn))).astype(np.float32)
    out[:, 2] += np.radians(heading_deg_per_s * DRIFT_TURN_S * np.sin(turn)).astype(np.float32)
    return out


def memory_schedule(optimizer: torch.optim.Optimizer, schedule: str, max_epochs: float, iterations: int, factor: float, patience: int,
                    min_lr: float) -> Tuple[object, bool]:
    """Stage 3's learning-rate schedule and whether it steps every iteration. The cosine schedule spans
    `max_epochs` per chunk length, so it hardly decays in the 9-37 epochs a stage runs; the plateau schedule steps once per
    evaluation on val AP, as step 2 does."""
    if schedule == "plateau":
        return plateau_schedule(optimizer, factor, patience, min_lr), False
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs * iterations), True


def coast_targets(slot_xy: torch.Tensor, coasting: torch.Tensor, gt_xy: torch.Tensor, gt_missed: torch.Tensor, radius: float) -> torch.Tensor:
    """Which coasting slots `[B, K]` should report a person: mutual nearest pairs with annotated people no candidate covers,
    within `radius`."""
    if gt_xy.shape[1] == 0:
        return torch.zeros_like(coasting)
    dist = torch.cdist(slot_xy, gt_xy).masked_fill(~(coasting[:, :, None] & gt_missed[:, None, :]), float("inf"))
    nearest_gt = dist.argmin(dim=2)
    mutual = dist.argmin(dim=1).gather(1, nearest_gt) == torch.arange(slot_xy.shape[1], device=slot_xy.device)[None]
    return coasting & mutual & (dist.gather(2, nearest_gt[..., None])[..., 0] <= radius)


def exchange_rate(fp_base: float, fn_base: float, fp_new: float, fn_new: float) -> float:
    """False positives removed per false negative added, against a baseline (`docs/PAPER.md`); unbounded if none are added."""
    added = fn_new - fn_base
    return math.inf if added <= 0 else (fp_base - fp_new) / added


def candidate_pooling_weights(det_xy: np.ndarray, vote_xy: np.ndarray, prob: np.ndarray, radius: float) -> np.ndarray:
    """Weights `[D, N]` that turn per-beam features `[N, C]` into each detection's features: the probability-weighted mean over the
    beams whose votes `[N, 2]` land within `radius` of it; a zero row where no beam with a non-zero probability does."""
    weight = (np.linalg.norm(det_xy[:, None, :] - vote_xy[None, :, :], axis=-1) <= radius) * prob[None, :]
    total = weight.sum(axis=1, keepdims=True)
    return weight / np.where(total > 0, total, 1.0)


def voting_beams(scan: np.ndarray, prob: np.ndarray, max_range_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """A frame's ranges as the network read them, and its per-beam probabilities with every beam at the range limit silenced: with
    nothing within range there is no surface for a person to stand on (+0.28 to +0.39 pp test AP on all six
    seed-matched checkpoints, 2026-09-17)."""
    anchored = anchor_ranges(scan, max_range_m)
    return anchored, np.where(anchored < max_range_m, prob, 0.0)


def beam_votes(scan: np.ndarray, angles: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """Where each beam `[N]` votes the person's centre `[N, 2]`, from its (across, along) offset `[N, 2]` (`make_targets`)."""
    r, phi = _win2global(scan, angles, votes[:, 0], votes[:, 1])
    return np.stack([r * -np.sin(phi), r * np.cos(phi)], axis=1)


def beam_frame_votes(votes: np.ndarray, angles: np.ndarray, frame: str) -> np.ndarray:
    """Stage 2's head output `[..., N, 2]` as the beam-frame `(across, along)` offsets every decoder here reads.

    A network trained with `--vote-frame sensor` regresses the offset in the sensor's own Cartesian frame instead
. The two name the same point, so one rotation puts either on the decoders' convention and
    nothing downstream -- `nms_decode`, the vote grid, the probe's eight decoders -- has to know which arm produced it.
    The loss is the one place that must *not* convert: it is taken in the frame the head regresses.
    """
    return votes if frame == "beam" else swap_vote_frame(votes, angles)


def nms_decode(scan: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray, min_dist: float = NMS_DIST_M, average: bool = False,
               near_m: float = 0.0, near_radius_m: float = 0.0) -> np.ndarray:
    """The official DR-SPAAM repository's `nms_predicted_center`: beams in order of probability, each kept beam's vote a detection
    scored by that beam alone, and every vote within `min_dist` of it suppressed. Beams under the vote grid's floor cast nothing.
    `average` places each detection at the probability-weighted mean of the votes it suppresses, itself included.
    A kept vote nearer the sensor than `near_m` suppresses within `near_radius_m` instead (`DecodeSettings`); 0, off."""
    voters = np.nonzero(prob > VOTE_FLOOR)[0]
    voters = voters[np.argsort(-prob[voters], kind="stable")]
    p, xy = prob[voters], beam_votes(scan[voters], angles[voters], votes[voters])
    # The loop walks only the beams still alive -- a frame offers ~314 voters and keeps ~22, so iterating all of them spent
    # 93% of the decode deciding to do nothing. `alive` stays sorted and ascending, which is what makes
    # this identical rather than merely equivalent: `members` is drawn in the same order, so the weighted means agree bit for
    # bit with the decoder every number on disk was produced under (`tests/test_stage2_probe.py::_reference_nms`).
    alive = np.arange(len(voters))
    kept, centres = [], []
    while len(alive):
        i = alive[0]
        radius = near_radius_m if near_m > 0 and np.linalg.norm(xy[i]) < near_m else min_dist
        near = np.linalg.norm(xy[alive] - xy[i], axis=-1) < radius
        members = alive[near]
        kept.append(i)
        centres.append(np.average(xy[members], axis=0, weights=p[members]) if average else xy[i])
        alive = alive[~near]
    return np.column_stack([p[kept], np.array(centres).reshape(-1, 2)])


def decode_frame(scan: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """Stage 2's decoder (owner's call 2026-10-06): `nms-mean`, detections `(score, x, y)` `[K, 3]`. It beat DROW's vote
    grid on all six checkpoints, +2.6 to +3.2 pp test AP, chosen on val; the vote grid merged people standing side by side."""
    return nms_decode(scan, angles, prob, votes, NMS_DIST_M, average=True)


@dataclass(frozen=True)
class DecodeSettings:
    """Stage 2's decode: a merge radius per class, in `DatasetSpec.classes` order with the person first (one value serves
    every class, none is `NMS_DIST_M`), and the radius within which a detection suppresses weaker ones of **other**
    classes, 0 for none. The default is the decoder every number on file was produced with.

    DROW's own detectors kept one detection per place across classes (DROW 2016, DROW3 2018); a person pushing a
    wheelchair stands 0.5-0.8 m from it, so whether that helps is measured, not assumed (`merge_radius_sweep.py`).

    `near_m` and `near_radius_m` widen the person's radius near the robot: a kept person vote nearer the sensor than
    `near_m` suppresses within `near_radius_m`. On JRDB a near person was being decoded twice (`CHANGELOG.md`,
    2026-11-28). The person alone, since that is the class the reading was made on; `near_m` 0 is off.

    `decoder` is the person's decoder: `nms-mean`, or DROW's `vote-grid`, which read 5.9 pp more AP at stage 2 on
    Sixth-Sense's full circle (2026-11-29) and is chosen per dataset on val."""
    radii_m: Tuple[float, ...] = ()
    cross_class_m: float = 0.0
    near_m: float = 0.0
    near_radius_m: float = 0.0
    decoder: str = "nms-mean"

    def radius(self, c: int) -> float:
        if not self.radii_m:
            return NMS_DIST_M
        return self.radii_m[c] if len(self.radii_m) > 1 else self.radii_m[0]

    @property
    def is_default(self) -> bool:
        return all(r == NMS_DIST_M for r in self.radii_m) and self.cross_class_m == 0.0 and self.near_m <= 0 and self.decoder == "nms-mean"

    @property
    def tag(self) -> str:
        radii = "-".join(f"{r:g}" for r in self.radii_m) or f"{NMS_DIST_M:g}"
        near = f"-near{self.near_m:g}-{self.near_radius_m:g}" if self.near_m > 0 else ""
        grid = "-grid" if self.decoder == "vote-grid" else ""
        return f"merge-{radii}-x{self.cross_class_m:g}{near}{grid}"


def decode_settings(args: Dict[str, str]) -> DecodeSettings:
    """A stage-2 checkpoint's decode, from its stored `args` (strings); a checkpoint stamped by none decodes as always."""
    radii = args.get("merge_radii_m")
    near = args.get("near_merge_m")
    near_m, near_radius_m = (0.0, 0.0) if near in (None, "None") else (float(v) for v in literal_eval(near))
    return DecodeSettings(() if radii in (None, "None") else tuple(float(r) for r in literal_eval(radii)),
                          float(args.get("cross_class_m", 0.0)), near_m, near_radius_m, args.get("decoder", "nms-mean"))


def stamp_decode(source: Path, settings: DecodeSettings) -> Path:
    """A copy of the stage-2 checkpoint at `source` that decodes with `settings`, beside it, and its path.

    The decode travels with the checkpoint rather than with a flag, because every reader of candidates -- stage 3, `score`,
    the calibration, the latency sweep -- reaches them through a stage-2 checkpoint, whose name and write time also key the
    candidate cache. Weights and every other key are the source's."""
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint["args"] = {**checkpoint.get("args", {}), "merge_radii_m": str(list(settings.radii_m)),
                          "cross_class_m": str(settings.cross_class_m),
                          "near_merge_m": str([settings.near_m, settings.near_radius_m]), "decoder": settings.decoder}
    target = source.with_name(f"{source.stem}.{settings.tag}.pth")
    torch.save(checkpoint, target)
    return target


def stamp_circular(source: Path) -> Path:
    """A copy of the stage-2 checkpoint at `source` read round a full circle (`CalibrationNetwork(circular=True)`), beside
    it as `<stem>.circular.pth`, and its path: the same weights with the wrap on, for a network trained without a seam --
    Sixth-Sense's camera crop -- scored on a full circle. It travels with the checkpoint, as `stamp_decode`'s merge radius
    does, so every reader sees it and the candidate cache keys it apart."""
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint["args"] = {**checkpoint.get("args", {}), "circular": "True"}
    target = source.with_name(f"{source.stem}.circular.pth")
    torch.save(checkpoint, target)
    return target


def refuse_open_circle(checkpoint: dict, spec: "DatasetSpec") -> None:
    """Stop before anything loads when a circular stage 2 would read a scan that is not a full circle: its wrap would
    join the two ends of a sector, which are not neighbours."""
    if network_shape(checkpoint.get("args", {}))["circular"] and spec.fov_deg < 359.0:
        raise SystemExit(f"this stage 2 reads a full circle (circular); {spec.name}'s scan covers {spec.fov_deg:g} deg")


def joint_decode(scan: np.ndarray, angles: np.ndarray, probs: np.ndarray, votes: np.ndarray, settings: DecodeSettings) -> np.ndarray:
    """Every class's detections `(class, score, x, y)` `[K, 4]`, strongest first, from per-beam class probabilities `[N, C]`.

    Each class is decoded alone by `nms-mean` at its own radius -- so at the default settings the person rows are
    `decode_frame`'s exactly -- and then, strongest first, a detection removes every weaker one of another class within
    `settings.cross_class_m`."""
    rows = [np.column_stack([np.full(len(d), c, np.float64), d]).reshape(-1, 4)
            for c in range(probs.shape[1])
            for d in [nms_decode(scan, angles, probs[:, c], votes, settings.radius(c), average=True,
                                 near_m=settings.near_m if c == 0 else 0.0, near_radius_m=settings.near_radius_m)]]
    rows = np.concatenate(rows) if rows else np.zeros((0, 4))
    rows = rows[np.argsort(-rows[:, 1], kind="stable")]
    if settings.cross_class_m <= 0 or probs.shape[1] < 2:
        return rows
    keep = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        if keep[i]:
            weaker = np.arange(len(rows)) > i
            near = np.linalg.norm(rows[:, 2:] - rows[i, 2:], axis=1) < settings.cross_class_m
            keep[weaker & near & (rows[:, 0] != rows[i, 0])] = False
    return rows[keep]


def agnostic_decode(scan: np.ndarray, angles: np.ndarray, probs: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """DROW's "any object" detections `(score, x, y)` (DROW 2016, DROW3 2018): each beam's summed class probability --
    the chance it is any annotated object -- decoded by `nms-mean` at the default radius."""
    return nms_decode(scan, angles, probs.sum(axis=1), votes, NMS_DIST_M, average=True)


def score_agnostic(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]]) -> Dict[str, float]:
    """`score_detections` of "any object" detections `(score, x, y)` per frame against every label of every class: DROW's
    agnostic AP. It is reported beside person AP and never in its place -- the one column swap this project made once
    inflated DROW by 15-20 pp (`AGENTS.md` rule 2b)."""
    return score_detections([(f[:, 0], f[:, 1:], np.concatenate([np.asarray(x, np.float64).reshape(-1, 2) for x in lab]))
                             for f, lab in zip(frames, labels, strict=True)])


def class_probabilities(head: str, class_norm: str, logits: torch.Tensor) -> torch.Tensor:
    """Per-beam probabilities of each class the head says `[..., N, C]`, person first: the binary head's one column, a
    `sigmoid` head's own columns, or a `softmax` head's with the background column dropped. Column 0 is the probability
    every person decoder reads, `sigmoid(person_logit)`."""
    if head == "binary" or logits.dim() == 2:
        return torch.sigmoid(logits)[..., None]
    return torch.softmax(logits, dim=-1)[..., 1:] if class_norm == "softmax" else torch.sigmoid(logits)


def score_classes(frames: Sequence[np.ndarray], labels: Sequence[Sequence[np.ndarray]]) -> Dict[int, Dict[str, float]]:
    """`score_detections` per class: detections `(class, score, x, y)` per frame against that frame's labels, one `[M, 2]`
    array per class in `DatasetSpec.classes` order. A detection is matched to labels of its own class only, as DROW scores."""
    classes = len(labels[0]) if len(labels) else 0
    return {c: score_detections([(f[f[:, 0] == c][:, 1], f[f[:, 0] == c][:, 2:], lab[c]) for f, lab in zip(frames, labels, strict=True)])
            for c in range(classes)}


CANDIDATE_MERGE_M = 0.30        # below the 0.5 m match radius, so collapsing a coincident pair cannot swallow a second person


def union_decode(scan: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray,
                 merge_m: float = CANDIDATE_MERGE_M) -> np.ndarray:
    """Both candidate decoders at once -- `nms-mean` and DROW's vote grid -- deduplicated, strongest first.

    **Why both.** Measured 2026-10-15 at matched false positives over three seeds: each decoder covers about **900 people of
    30,283 that the other misses**, so their union reaches 91.8-92.5% where the better alone reaches 88.9-89.7%. Neither is
    better everywhere -- the grid aggregates weak votes and wins at 8-10 m, `nms-mean` separates close pairs -- and the union
    is the only way to put both sets of people in front of the memory, whose rescoring head then weighs them.

    **Why deduplicated.** Both decoders usually fire on the same person. Two candidates for one person break the memory's
    one-to-one slot matching: the second spawns a duplicate slot. Coincident pairs therefore collapse to the higher-scoring
    one, at a radius **below** the 0.5 m match radius, so a collapse can never swallow a genuinely separate person and give
    back the headroom this exists for.
    """
    grid = np.asarray(decode_votes(scan, angles, prob, votes), dtype=np.float64).reshape(-1, 3)
    pooled = np.concatenate([decode_frame(scan, angles, prob, votes), grid]).reshape(-1, 3)
    if not len(pooled):
        return pooled
    pooled = pooled[np.argsort(-pooled[:, 0], kind="stable")]
    kept = []
    for row in pooled:
        if not kept or np.min(np.linalg.norm(np.asarray(kept)[:, 1:] - row[1:], axis=1)) > merge_m:
            kept.append(row)
    return np.asarray(kept).reshape(-1, 3)


def person_detections(clean: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray, max_range_m: float,
                      probs: Optional[np.ndarray] = None, settings: DecodeSettings = DecodeSettings()) -> np.ndarray:
    """Stage 2's person detections `(score, x, y)` from `voting_beams`' ranges and silenced probabilities: `decode_frame`'s at
    the default settings, `joint_decode`'s person rows at stamped ones. Without class columns `probs`, the person's own
    probability is the one column, so a binary head decodes at its stamped settings too."""
    if settings.is_default:
        return decode_frame(clean, angles, prob, votes)
    if settings.decoder == "vote-grid":
        return np.asarray(decode_votes(clean, angles, prob, votes), np.float64).reshape(-1, 3)
    probs = prob[:, None] if probs is None else np.where(clean[:, None] < max_range_m, probs, 0.0)
    rows = joint_decode(clean, angles, probs, votes, settings)
    return rows[rows[:, 0] == 0][:, 1:]


def decode_candidates(scan: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray, top_p: int, max_range_m: float,
                      probs: Optional[np.ndarray] = None, settings: DecodeSettings = DecodeSettings()) -> Tuple[np.ndarray, np.ndarray]:
    """One frame's best `top_p` candidates `(score, x, y)` `[K, 3]` from raw ranges `[N]`, per-beam probabilities and votes `[N, 2]`,
    through `decode_frame`, with each candidate's pooling weights over the beams `[K, N]`; beams at the range limit cast no votes.
    With every class's probabilities `probs` `[N, C]` and non-default `settings`, the candidates are `joint_decode`'s person rows."""
    clean, prob = voting_beams(scan, prob, max_range_m)
    candidates = person_detections(clean, angles, prob, votes, max_range_m, probs, settings)
    candidates = candidates[np.argsort(-candidates[:, 0], kind="stable")[:top_p]]
    r, phi = _win2global(clean, angles, votes[:, 0], votes[:, 1])
    vote_xy = np.stack([r * -np.sin(phi), r * np.cos(phi)], axis=1)
    return candidates, candidate_pooling_weights(candidates[:, 1:], vote_xy, prob, VOTE_DECODING["vote_collect_radius"])


def decode_classes(scan: np.ndarray, angles: np.ndarray, probs: np.ndarray, votes: np.ndarray, top_p: int, max_range_m: float,
                   settings: DecodeSettings) -> Tuple[np.ndarray, np.ndarray]:
    """An inclusive memory's candidates: the best `top_p` of every class, `joint_decode`'s rows `(class, score, x, y)` `[K, 4]`,
    with each one's pooling weights over the beams `[K, N]`; beams at the range limit cast no votes, as in `decode_candidates`."""
    clean = anchor_ranges(scan, max_range_m)
    probs = np.where(clean[:, None] < max_range_m, probs, 0.0)
    rows = joint_decode(clean, angles, probs, votes, settings)[:top_p]
    r, phi = _win2global(clean, angles, votes[:, 0], votes[:, 1])
    vote_xy = np.stack([r * -np.sin(phi), r * np.cos(phi)], axis=1)
    return rows, candidate_pooling_weights(rows[:, 2:], vote_xy, probs.sum(axis=1), VOTE_DECODING["vote_collect_radius"])


def network_shape(args: Dict[str, str]) -> Dict[str, object]:
    """The `CalibrationNetwork` arguments a stage-2 run's `args` (stored as strings) fix, because they change what the input means
    or which weights exist: the range limit, the input (`--input-features`), the widths (`--channels`), the metric gather
    (`--gather-width-m`, `--gather-samples`), the decision head (`--head`, `--class-norm` and the dataset's class
    count), the head's target frame (`--vote-frame`), the block (`--block`), the
    whole-scan aggregator (`--aggregator`) and the four flat shape knobs (`--kernel-size`, `--expansion`,
    `--blocks`, `--bottleneck-blocks`) -- the widths and input for the attribution arms F1 and W, then
    the sweeps that found them flat. A flag left unset, or written before it
    existed, falls back to the constructor's own default rather than to a second copy of it here."""
    parameters = signature(CalibrationNetwork).parameters
    unset = (None, "None")
    return {"max_range_m": parameters["max_range_m"].default if args.get("max_range_m") in unset else float(args["max_range_m"]),
            "input_features": parameters["input_features"].default if args.get("input_features") in unset else args["input_features"],
            "channels": parameters["channels"].default if args.get("channels") in unset else tuple(literal_eval(args["channels"])),
            "gather_width_m": parameters["gather_width_m"].default if args.get("gather_width_m") in unset else float(args["gather_width_m"]),
            "gather_samples": parameters["gather_samples"].default if args.get("gather_samples") in unset else int(args["gather_samples"]),
            "vote_frame": parameters["vote_frame"].default if args.get("vote_frame") in unset else args["vote_frame"],
            "block": parameters["block"].default if args.get("block") in unset else args["block"],
            "aggregator": parameters["aggregator"].default if args.get("aggregator") in unset else literal_eval(args["aggregator"]),
            "kernel_size": parameters["kernel_size"].default if args.get("kernel_size") in unset else int(args["kernel_size"]),
            "expansion": parameters["expansion"].default if args.get("expansion") in unset else int(args["expansion"]),
            "blocks": parameters["blocks"].default if args.get("blocks") in unset else tuple(literal_eval(args["blocks"])),
            "bottleneck_blocks": parameters["bottleneck_blocks"].default if args.get("bottleneck_blocks") in unset
            else int(args["bottleneck_blocks"]),
            # The head's three keys. A multi-class checkpoint rebuilt as binary would load a 6-channel head into a
            # 3-channel one and, where the shapes happened to agree, score a different column -- so these are shape
            # keys like `channels`, not options like `dropout`.
            "head": parameters["head"].default if args.get("head") in unset else args["head"],
            "class_norm": parameters["class_norm"].default if args.get("class_norm") in unset else args["class_norm"],
            "classes": parameters["classes"].default if args.get("classes") in unset else int(args["classes"]),
            # Item 104's arm L adds weights, so it is a shape key; a checkpoint written before it existed has none.
            "local_level": parameters["local_level"].default if args.get("local_level") in unset else literal_eval(args["local_level"]),
            # Item 107 (f): the same weights under different arithmetic, so a shape key like `head`.
            "norm": parameters["norm"].default if args.get("norm") in unset else args["norm"],
            # The field in metres gates the same weights by range, so a shape key like `norm`.
            "field_m": parameters["field_m"].default if args.get("field_m") in unset else float(args["field_m"]),
            # The temporal convolution's lags add weights and decide which frames a pass reads, so a shape key.
            "temporal_lags": parameters["temporal_lags"].default if args.get("temporal_lags") in unset
            else tuple(literal_eval(args["temporal_lags"])),
            # The same weights read round a circle rather than along a line, so a shape key like `norm`.
            "circular": parameters["circular"].default if args.get("circular") in unset else literal_eval(args["circular"]),
            # Each extra median window is one more stem input, so a shape key like `channels`.
            "extra_median_deg": parameters["extra_median_deg"].default if args.get("extra_median_deg") in unset
            else tuple(float(w) for w in literal_eval(args["extra_median_deg"]))}


def stage2_training(args: Dict[str, str]) -> Dict[str, object]:
    """What a stage-2 run's `args` say it was *trained against*, for anything that fine-tunes those weights further.

    Separate from `network_shape` because none of this changes which parameters exist: the beam target's assignment
    and radius and the soft Gaussian's width shape the **objective**, and `dropout` only acts in training mode. They
    matter to one caller, `train_joint`, which continues training stage 2 and must do it against the objective stage 2
    already minimised -- otherwise the feedback contribution it measures carries a target change inside it.

    **The fallbacks are history, not today's defaults.** A flag written before it existed arrives missing or as the
    text `"None"`, and the honest reconstruction is the behaviour of its own time: the last-listed assignment and a
    0.6 m radius, which are `make_targets`' defaults, and **no soft target at all**. `--label-sigma-m` defaults to 0.3
    for a *new* run, so reading that default back would hand a Gaussian to weights trained on a hard label.
    """
    unset = (None, "None", "")
    # One value, or a list of one per class with the person's first: step 3b's stage-2 term is person-only, so the
    # person's radius is all it reads.
    radius = LABEL_RADIUS_M if args.get("label_radius") in unset else literal_eval(args["label_radius"])
    return {"vote_collect_radius": float(radius[0] if isinstance(radius, list) else radius),
            "nearest": args.get("label_assign") == "nearest",
            "sigma_m": 0.0 if args.get("label_sigma_m") in unset else float(args["label_sigma_m"]),
            "dropout": 0.0 if args.get("dropout") in unset else float(args["dropout"])}


def calibration_network(checkpoint: dict, angles: np.ndarray, **overrides) -> CalibrationNetwork:
    """The checkpoint's weights in a network shaped the way they were trained (`network_shape`); `overrides` (e.g.
    `prior_channels`) go straight to the constructor and win. Weights load through `load_calibration_weights`, which folds
    checkpoints of earlier architectures and refuses those whose temporal convolutions read past frames.

    **`dropout` is deliberately not restored here**, even though stage 2 may have trained with it. It changes no
    parameter and `eval()` disables it, so every caller that scores a checkpoint wants it off and would be made
    stochastic by restoring it. The one caller that continues *training* these weights, `train_joint`, asks for it
    explicitly through `overrides` from `stage2_training`.
    """
    net = CalibrationNetwork(torch.from_numpy(angles), **{**network_shape(checkpoint.get("args", {})), **overrides})
    load_calibration_weights(net, checkpoint["model"])
    return net


def reads_candidate_features(args: Dict[str, str]) -> bool:
    """Whether a stage-3 checkpoint's memory reads stage 2's decoder features, from its stored `args`. Since 2026-11-25
    `--candidate-features` says so, off by default; before, `--no-candidate-features` said the opposite, off by default,
    so a checkpoint carrying neither key predates both flags and was trained with the features."""
    if "candidate_features" in args:
        return literal_eval(args["candidate_features"])
    return args.get("no_candidate_features") != "True"


def is_inclusive(args: Dict[str, str]) -> bool:
    """Whether a stage-3 checkpoint's memory is inclusive (`step3a --inclusive`): it read every class's candidates, each
    one's class one-hot as its features (`with_class_features`), `memory_classes` wide."""
    return args.get("inclusive") == "True"


def object_memory(checkpoint: dict, feature_dim: int, capacity: Optional[int] = None, **overrides) -> ObjectMemory:
    """A stage-3 checkpoint's memory, shaped the way it was trained.

    The slot capacity and the rescoring arms (the scalar gate, and the correction's limit) change what parameters
    exist, so they are read from the checkpoint's `args` (stored as strings); a checkpoint written before a flag existed falls back
    to the constructor's own default. `capacity` replays the memory at another slot count while keeping every other rule the
    checkpoint was trained with; `overrides` go straight to the constructor and win over what the checkpoint recorded.
    `feature_dim` is the width the caller's candidates carry; a memory trained without them is built at width 0 whatever
    it is offered, and then ignores any features handed to it.
    """
    args = checkpoint.get("args", {})
    parameters = signature(ObjectMemory).parameters
    shape = {"rescore_gate": parameters["rescore_gate"].default if args.get("rescore_gate") is None else literal_eval(args["rescore_gate"]),
             "rescore_limit": parameters["rescore_limit"].default if args.get("rescore_limit") is None else float(args["rescore_limit"]),
             "room_frame": parameters["room_frame"].default if args.get("room_frame") is None else literal_eval(args["room_frame"]),
             # The one shape a checkpoint's own weights settle rather than the constructor default: the head was removed on
             # 2026-10-16, and every checkpoint written before the flag existed carries `coast.*` while saying nothing about
             # it, so defaulting would build a head-free model and then refuse the adopted model's own weights.
             "coast": ("coast.weight" in checkpoint.get("model", {})) if args.get("coast") is None else literal_eval(args["coast"]),
             "recurrence": parameters["recurrence"].default if args.get("recurrence") is None else args["recurrence"],
             "global_state": parameters["global_state"].default if args.get("global_state") is None else literal_eval(args["global_state"]),
             "refine": parameters["refine"].default if args.get("refine") is None else literal_eval(args["refine"]),
             "iterations": parameters["iterations"].default if args.get("iterations") is None else int(args["iterations"]),
             # A shape key, not an option: a resumed `--dim 64` arm that rebuilt at 128 would refuse its
             # own weights, and a checkpoint predating the flags has to keep loading at the adopted 128/4.
             "dim": parameters["dim"].default if args.get("dim") is None else int(args["dim"]),
             "heads": parameters["heads"].default if args.get("heads") is None else int(args["heads"]),
             "fixed_decay_s": parameters["fixed_decay_s"].default if args.get("fixed_decay_s") is None else float(args["fixed_decay_s"]),
             "learn_value": parameters["learn_value"].default if args.get("learn_value") is None else literal_eval(args["learn_value"]),
             "exchange": parameters["exchange"].default if args.get("exchange") is None else literal_eval(args["exchange"]),
             "learned_match": parameters["learned_match"].default if args.get("learned_match") is None else literal_eval(args["learned_match"]),
             "recurrent": parameters["recurrent"].default if args.get("recurrent") is None else literal_eval(args["recurrent"]),
             "rescore": parameters["rescore"].default if args.get("rescore") is None else literal_eval(args["rescore"]),
             "visibility": parameters["visibility"].default if args.get("visibility") is None else literal_eval(args["visibility"])}
    slots = capacity if capacity else (parameters["rules"].default.capacity if args.get("slots") is None else int(args["slots"]))
    rules = SlotRules(capacity=slots,
                      latest_value=SlotRules().latest_value if args.get("latest_value") is None else literal_eval(args["latest_value"]),
                      association=SlotRules().association if args.get("association") is None else args["association"],
                      cell_m=SlotRules().cell_m if args.get("cell_m") is None else float(args["cell_m"]))
    # The post-hoc score calibration. A top-level key, not an entry in `args`: the pair is fitted on val *after* training by
    # `calibrate_rescore.py`, so recording it as a training argument would claim something that never happened. Absent,
    # the constructor's identity default applies and the checkpoint scores exactly as it did before the key existed.
    fitted = checkpoint.get("calibration")
    if fitted is not None:
        shape["calibration"] = (float(fitted["temperature"]), float(fitted["bias"]))
    width = int(args["memory_classes"]) if is_inclusive(args) else feature_dim if reads_candidate_features(args) else 0
    memory = ObjectMemory(rules, feature_dim=width, **{**shape, **overrides})
    state = checkpoint["model"]
    if memory.rescore is None:                           # the no-rescore arm drops the head, so its trained weights have nowhere to go
        state = {k: v for k, v in state.items() if not k.startswith("rescore")}
    memory.load_state_dict(state)
    return memory


def near_weights(people_polar: Sequence[np.ndarray], near_m: float, weight: float) -> np.ndarray:
    """Each annotated scan's draw weight: `weight` when it holds a person (range, bearing) nearer than `near_m`, else 1."""
    return np.array([weight if len(p) and float(np.asarray(p, np.float64).reshape(-1, 2)[:, 0].min()) < near_m else 1.0
                     for p in people_polar])


def epoch_order(rng: np.random.Generator, n: int, weights: Optional[np.ndarray]) -> np.ndarray:
    """One epoch's annotated scans: the permutation every run on file trained on, or with `weights` (`near_weights`), `n`
    draws with replacement in proportion to them, so the epoch keeps its length and its batches their size."""
    return rng.permutation(n) if weights is None else rng.choice(n, size=n, replace=True, p=weights / weights.sum())


def mirror_people(people_polar: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """People `(range, bearing)` `[G, 2]` as the beam-reversed scan sees them: bearing `a -> angles[0] + angles[-1] - a`, which sends
    beam `i`'s bearing exactly onto beam `N - 1 - i`'s on any uniform grid, FROG's one-beam asymmetry included."""
    mirrored = np.array(people_polar, dtype=np.float64).reshape(-1, 2)
    mirrored[:, 1] = angles[0] + angles[-1] - mirrored[:, 1]
    return mirrored


def mirror_scans(ranges: torch.Tensor, flip: np.ndarray) -> torch.Tensor:
    """Scans `[B, N]` mirrored left to right, beam for beam, where `flip` `[B]` is set."""
    mask = torch.from_numpy(np.asarray(flip)).to(ranges.device)
    return torch.where(mask[:, None], ranges.flip(-1), ranges)


def context_windows(beams: int, batch: int, probability: float, rng: np.random.Generator) -> List[Optional[Tuple[int, int]]]:
    """For each of `batch` scans, with `probability`, a contiguous window of beams `(lo, hi)` spanning a uniformly drawn
    `CONTEXT_KEEP` share of the scan; None for the rest. Off, it draws nothing, so the run's other draws stay put."""
    if not probability:
        return [None] * batch
    out = []
    for keep in rng.random(batch) < probability:
        if not keep:
            out.append(None)
            continue
        width = max(1, round(rng.uniform(*CONTEXT_KEEP) * beams))
        lo = int(rng.integers(0, beams - width + 1))
        out.append((lo, lo + width))
    return out


def keep_window(scan: np.ndarray, people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray,
                window: Tuple[int, int], max_range_m: float) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    """`scan` (a copy) with every beam outside `window` read as no return, and the people and objects whose bearing falls
    outside it removed: they are not in the scan any more, so they cannot be targets (`step2 --context-dropout`)."""
    lo, hi = window
    kept = np.array(scan, copy=True)
    kept[:lo] = max_range_m
    kept[hi:] = max_range_m

    def inside(polar):
        polar = np.asarray(polar, np.float64).reshape(-1, 2)
        if not len(polar):
            return polar
        beam = np.abs(angles[None, :] - polar[:, 1:2]).argmin(axis=1)
        return polar[(beam >= lo) & (beam < hi)]
    return kept, inside(people_polar), tuple(inside(o) for o in others)


def roll_scan(scan: np.ndarray, people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray, shift: int,
              max_range_m: float, full_circle: bool) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    """`scan` (a copy) as a sensor yawed `shift` beams sees it, with its people and objects (`step2 --roll-deg`):
    every return and label moves `shift` beams up the grid. On a scan that is not a full circle the beams it opens read
    as no return and the labels it carries past an edge are removed -- they are not in the scan any more; a full circle
    (JRDB) wraps both."""
    n = len(scan)
    step = float(angles[1] - angles[0])
    if full_circle:
        rolled = np.roll(np.asarray(scan), shift)
    else:
        rolled = np.full_like(np.asarray(scan), max_range_m)
        if shift >= 0:
            rolled[shift:] = scan[:n - shift]
        else:
            rolled[:n + shift] = scan[-shift:]

    def move(polar):
        polar = np.array(polar, dtype=np.float64).reshape(-1, 2)
        if not len(polar):
            return polar
        polar[:, 1] += shift * step
        if full_circle:
            polar[:, 1] = angles[0] + np.mod(polar[:, 1] - angles[0], n * step)
            return polar
        return polar[(polar[:, 1] >= angles[0] - step / 2) & (polar[:, 1] <= angles[-1] + step / 2)]
    return rolled, move(people_polar), tuple(move(o) for o in others)


#: A donor's median return is under this quantile of the training split's annotated scans': an enclosed scan.
TRANSPLANT_ENCLOSED_QUANTILE = 0.25


def transplant_donors(split: "FrameSplit", quantile: float = TRANSPLANT_ENCLOSED_QUANTILE) -> np.ndarray:
    """The scans of `split` that can lend their background to `step2 --transplant`: annotated, with no person and no
    object labelled in them -- an unlabelled person would be transplanted as background -- and enclosed, their median
    return under `quantile` of the split's annotated scans'."""
    annotated = np.asarray(split.annotated)
    medians = np.median(split.scans[annotated], axis=1)
    threshold = np.quantile(medians, quantile)
    empty = np.array([not len(g) and not any(len(o) for o in objects) for g, objects in zip(split.people_polar, split.other_by_class)])
    return annotated[empty & (medians < threshold)]


def transplant(scan: np.ndarray, people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray,
               donor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """`scan` (a copy) with a real enclosed background laid over it (`step2 --transplant`, an alternative to the
    room): each beam reads the nearer of its own return and `transplant_background`'s, so no label is hidden or moved,
    and the person in front of a wall is what gets trained."""
    behind = transplant_background(people_polar, others, angles, donor, rng)
    return np.minimum(np.asarray(scan, np.float64), behind).astype(np.asarray(scan).dtype)


def transplant_background(people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray, donor: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
    """The background `transplant` lays over a scan: `donor` pushed behind every labelled object, to a drawn margin past its
    range over the bearings within `ENCLOSE_PROTECT_M` of it. Kept apart so a temporal clip can re-project the same
    background into its past frames (`reproject_background`)."""
    behind = np.array(donor, dtype=np.float64)
    margin = rng.uniform(*ENCLOSE_MARGIN_M)
    objects = np.concatenate([np.asarray(people_polar, np.float64).reshape(-1, 2), *(np.asarray(o, np.float64).reshape(-1, 2) for o in others)])
    for r, phi in objects:
        near = np.abs(angles - phi) <= np.arctan2(ENCLOSE_PROTECT_M, max(r, 1e-3))
        behind[near] = np.maximum(behind[near], r + margin)
    return behind


@dataclass(frozen=True)
class PasteSource:
    """One object `step2 --paste` lends, in the sensor frame of the scan it was recorded in: the returns its labels' radii
    take in `[M, 2]` (x, y); its labels as `(class index, (x, y))`, the person 0 and the k-th of `spec.other_detections`
    k; the lending label's class and the point whose range the paste draws, that label's own."""
    points: np.ndarray
    labels: Tuple[Tuple[int, np.ndarray], ...]
    kind: int
    anchor: np.ndarray


def _polar_xy(polar) -> np.ndarray:
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack([polar[:, 0] * np.cos(polar[:, 1]), polar[:, 0] * np.sin(polar[:, 1])], axis=-1)


def _class_labels(classes: Sequence[np.ndarray]) -> List[Tuple[int, np.ndarray]]:
    """Every label of a frame's per-class (range, bearing) arrays as `(class index, (x, y))`."""
    return [(k, xy) for k, polar in enumerate(classes) for xy in _polar_xy(polar)]


def paste_sources(split: "FrameSplit", angles: np.ndarray, radii: Sequence[float], max_range_m: float) -> List[PasteSource]:
    """The objects `split`'s annotated scans lend `step2 --paste`: every label within `PASTE_SOURCE_M`, with every label
    within `PASTE_GROUP_M` of it, and the returns those labels' radii take in (`radii` by class index, the person first).
    A label with no return near it lends nothing."""
    sources = []
    for c, f in enumerate(split.annotated):
        labels = _class_labels([split.people_polar[c], *split.other_by_class[c]])
        near = [(k, xy) for k, xy in labels if np.hypot(*xy) < PASTE_SOURCE_M]
        if not near:
            continue
        ranges = anchor_ranges(split.scans[f], max_range_m)
        ends = np.stack([ranges * np.cos(angles), ranges * np.sin(angles)], axis=-1)[ranges < max_range_m]
        for k, xy in near:
            group = tuple((j, other) for j, other in labels if np.hypot(*(other - xy)) <= PASTE_GROUP_M)
            taken = np.zeros(len(ends), bool)
            for j, member in group:
                taken |= np.hypot(*(ends - member).T) <= radii[j]
            if taken.any():
                sources.append(PasteSource(ends[taken], group, k, xy))
    return sources


def _moved(source: PasteSource, bearing: float, target_m: float) -> Tuple[np.ndarray, List[Tuple[int, np.ndarray]]]:
    """`source`'s returns and labels turned about the sensor until its anchor lies on `bearing`, then pushed out along
    that bearing until the anchor lies at `target_m`: the side the sensor saw stays the side it sees."""
    turn = bearing - np.arctan2(source.anchor[1], source.anchor[0])
    c, s = np.cos(turn), np.sin(turn)
    shift = (target_m - np.hypot(*source.anchor)) * np.array([np.cos(bearing), np.sin(bearing)])

    def move(xy):
        xy = np.asarray(xy, np.float64)
        return np.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], axis=-1) + shift
    return move(source.points), [(k, move(xy)) for k, xy in source.labels]


def paste(scan: np.ndarray, people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray,
          sources: Sequence[PasteSource], rng: np.random.Generator, max_range_m: float) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    """`scan` (a copy) with `PASTE_OBJECTS` of `sources` laid into it, and its labels with theirs (`step2 --paste`).

    Each object is turned to a bearing drawn over the scan and pushed out until its anchor lies at a range drawn in
    `PASTE_TARGET_M` (`_moved`), and its returns are resampled onto the beam grid there: each beam reads the nearest of
    the returns that fall in it, so a farther object takes in fewer beams, as the laser would see it. It is kept only
    where every beam it lands on reads `PASTE_CLEAR_M` beyond it -- it is seen, in front of whatever stood there -- no
    label lies within `PASTE_GROUP_M` of its own, and none of its beams is one a label stands on (within
    `ENCLOSE_PROTECT_M` of it, `transplant_background`'s rule), so nothing labelled is hidden; an object with no such
    place in `PASTE_TRIES` draws is given up. `others` may hold one array more than the sources' classes (JRDB's unseen
    labels, `--ignore-unseen-m`): it is kept clear like any label and never pasted into."""
    out = np.array(scan, copy=True)
    seen = anchor_ranges(out, max_range_m).astype(np.float64)
    classes = [np.asarray(people_polar, np.float64).reshape(-1, 2), *(np.asarray(o, np.float64).reshape(-1, 2) for o in others)]
    step = float(angles[1] - angles[0])
    full_circle = step * len(angles) >= 2 * np.pi - 1e-6
    for _ in range(rng.integers(PASTE_OBJECTS[0], PASTE_OBJECTS[1] + 1)):
        source = sources[rng.integers(len(sources))]
        for _ in range(PASTE_TRIES):
            bearing, target = rng.uniform(angles[0], angles[-1]), rng.uniform(*PASTE_TARGET_M)
            points, labels = _moved(source, bearing, target)
            r, phi = np.hypot(points[:, 0], points[:, 1]), np.arctan2(points[:, 1], points[:, 0])
            beam = np.rint(np.mod(phi - angles[0], 2 * np.pi) / step).astype(int)
            if full_circle:
                beam %= len(angles)
            elif beam.max() >= len(angles):
                continue
            beams, which = np.unique(beam, return_inverse=True)
            nearest = np.full(len(beams), np.inf)
            np.minimum.at(nearest, which, r)
            if nearest.max() >= max_range_m or (seen[beams] < nearest + PASTE_CLEAR_M).any():
                continue
            standing = _class_labels(classes)
            mine = np.array([xy for _, xy in labels])
            if standing:
                there = np.array([xy for _, xy in standing])
                if (np.linalg.norm(mine[:, None] - there[None], axis=-1) <= PASTE_GROUP_M).any():
                    continue
                r_l, phi_l = np.hypot(there[:, 0], there[:, 1]), np.arctan2(there[:, 1], there[:, 0])
                gap = np.abs(np.angle(np.exp(1j * (angles[beams][None, :] - phi_l[:, None]))))
                if (gap <= np.arctan2(ENCLOSE_PROTECT_M, np.maximum(r_l, 1e-3))[:, None]).any():
                    continue
            out[beams] = nearest.astype(out.dtype)
            seen[beams] = nearest
            for k, xy in labels:
                classes[k] = np.concatenate([classes[k], [[np.hypot(*xy), np.arctan2(xy[1], xy[0])]]])
            break
    return out, classes[0], tuple(classes[1:])


def room_distances(bearings: np.ndarray, center: np.ndarray, heading: float, half_extents: Tuple[float, float]) -> np.ndarray:
    """How far the sensor, at the origin and inside the rectangle, sees along each bearing before it meets a wall.

    The rectangle has its centre at `center` (x, y), its axes turned by `heading`, and half-extents `(a, b)`; points are
    `(r cos bearing, r sin bearing)`, the same convention for beams and labels. The slab method in the room's own frame:
    along each axis the ray leaves at the wall it is heading for, and it leaves the room at the nearer of the two."""
    c, s = np.cos(heading), np.sin(heading)
    rays = np.stack([np.cos(bearings), np.sin(bearings)], axis=-1)
    ray = np.stack([c * rays[:, 0] + s * rays[:, 1], -s * rays[:, 0] + c * rays[:, 1]], axis=-1)   # into the room's frame
    origin = np.array([-(c * center[0] + s * center[1]), s * center[0] - c * center[1]])
    half = np.asarray(half_extents, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        exits = np.where(ray > 0, (half - origin) / ray, np.where(ray < 0, (-half - origin) / ray, np.inf))
    return exits.min(axis=1)


def enclose(scan: np.ndarray, people_polar: np.ndarray, others: Tuple[np.ndarray, ...], angles: np.ndarray,
            rng: np.random.Generator, shape: str = "room") -> np.ndarray:
    """`scan` (a copy) inside a synthetic room: each beam reads the nearer of its own return and the room's wall
    (`step2 --enclose`), so an open training scan is also seen enclosed.

    The room is a random rectangle around the sensor (`ENCLOSE_HALF_EXTENT_M`, any heading, the sensor anywhere in its
    inner seven tenths) **whose sides are pushed out, each only as far as it must, until every labelled person,
    wheelchair and walker, and every beam within `ENCLOSE_PROTECT_M` of one, lies a drawn margin inside it** -- so those
    beams keep their recorded ranges, no label is removed or moved, and the person-in-front-of-a-wall case is trained.
    Each side moves on its own, so a person far down one axis lengthens the room rather than widening it: a corridor
    stays a corridor. Nothing ever gets longer, and a missing return becomes a wall. The labels are not touched: the
    targets are built from the new scan afterwards, as they are after `--mirror`.

    `shape` "corridor" draws two parallel walls `ENCLOSE_CORRIDOR_WALL_M` from the sensor on either side, the sensor
    midway along a corridor `ENCLOSE_CORRIDOR_LENGTH_M` long each way -- open along its axis, as official DROW's enclosed
    test scans are; the labels grow it the same way."""
    ranges = np.asarray(scan, np.float64)
    heading = rng.uniform(0.0, np.pi)
    c, s = np.cos(heading), np.sin(heading)
    if shape == "corridor":
        sides = rng.uniform(*ENCLOSE_CORRIDOR_WALL_M, size=2)
        half = np.array([rng.uniform(*ENCLOSE_CORRIDOR_LENGTH_M), sides.mean()])
        offset = np.array([0.0, (sides[1] - sides[0]) / 2])
    else:
        half = rng.uniform(*ENCLOSE_HALF_EXTENT_M, size=2)
        offset = rng.uniform(-0.7, 0.7, size=2) * half
    center = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
    margin = rng.uniform(*ENCLOSE_MARGIN_M)
    objects = np.concatenate([np.asarray(people_polar, np.float64).reshape(-1, 2),
                              *(np.asarray(o, np.float64).reshape(-1, 2) for o in others)])
    if len(objects):
        ox, oy = objects[:, 0] * np.cos(objects[:, 1]), objects[:, 0] * np.sin(objects[:, 1])
        bx, by = ranges * np.cos(angles), ranges * np.sin(angles)
        on = (np.hypot(bx[:, None] - ox, by[:, None] - oy) <= ENCLOSE_PROTECT_M).any(axis=1)
        keep_x, keep_y = np.concatenate([ox, bx[on]]) - center[0], np.concatenate([oy, by[on]]) - center[1]
        inside = np.stack([np.abs(c * keep_x + s * keep_y), np.abs(-s * keep_x + c * keep_y)], axis=1)   # room frame
        half = np.maximum(half, inside.max(axis=0) + margin)
    walled = room_distances(angles, center, heading, half) + rng.normal(0.0, ENCLOSE_NOISE_M, size=len(angles))
    return np.minimum(ranges, walled).astype(np.asarray(scan).dtype)


def frame_batch(split: "FrameSplit", frames: np.ndarray, device) -> torch.Tensor:
    """The scans `[B, N]` of global `frames`."""
    return torch.from_numpy(split.scans[frames]).to(device)


def network_inputs(net: CalibrationNetwork, split: "FrameSplit", frames: np.ndarray, device) -> Tuple[torch.Tensor, ...]:
    """What `net` reads for global `frames`: their scans, and for a temporal network the scans its lags point at and those
    frames' poses seen from each current one, as `forward`'s positional arguments after the prior."""
    ranges = frame_batch(split, frames, device)
    if not net.temporal_lags:
        return (ranges,)
    back = past_frames(split, frames, net.temporal_lags)
    return (ranges, None, torch.from_numpy(split.scans[back]).to(device),
            torch.from_numpy(relative_poses(split.poses, frames, back).astype(np.float32)).to(device))


def temporal_lags(span_s: float, taps: int, rate_hz: float) -> Tuple[int, ...]:
    """`step2 --temporal-span-s`'s lags in frames: `taps - 1` past taps evenly spaced over `span_s` seconds at the dataset's
    rate, so one setting means the same time on every laser (eight frames apart spans 0.8 s at FROG's 40 Hz, 2.52 s at
    DROW's 12.7 Hz). Zero is no temporal convolution."""
    if not span_s:
        return ()
    lags = tuple(max(1, round(k * span_s / (taps - 1) * rate_hz)) for k in range(1, taps))
    if len(set(lags)) != len(lags):
        raise ValueError(f"--temporal-span-s {span_s} with {taps} taps at {rate_hz} Hz puts two taps on one frame {lags}")
    return lags


def past_frames(split: "FrameSplit", frames: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """The global frames `[B, L]` each lag reads back from `frames`, never before its recording's first frame."""
    return np.maximum(np.asarray(frames)[:, None] - np.asarray(lags)[None], split.start[frames][:, None])


def relative_poses(poses: np.ndarray, frames: np.ndarray, past: np.ndarray) -> np.ndarray:
    """Each past frame's odometry pose seen from its current frame, `[B, L, 3]` `(forward, left, heading change)` --
    `relative_pose` in numpy, for the clips the trainer builds and augments."""
    to, fr = poses[frames][:, None, :].astype(np.float64), poses[past].astype(np.float64)
    dx, dy, tt = fr[..., 0] - to[..., 0], fr[..., 1] - to[..., 1], to[..., 2]
    turn = np.arctan2(np.sin(fr[..., 2] - tt), np.cos(fr[..., 2] - tt))
    return np.stack([dx * np.cos(tt) + dy * np.sin(tt), -dx * np.sin(tt) + dy * np.cos(tt), turn], axis=-1)


def mirror_past_poses(rel: np.ndarray) -> np.ndarray:
    """Past poses `[..., 3]` of a mirrored clip: bearings change sign, so the left offset and the heading change do."""
    return rel * np.array([1.0, -1.0, -1.0])


def roll_past_poses(rel: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Past poses `[B, L, 3]` of clips rolled by `theta` `[B]` radians: every bearing grows by it, so each past sensor's place
    turns with them; heading changes, being differences of headings, stay."""
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    out = np.array(rel, dtype=np.float64)
    out[..., 0], out[..., 1] = c * rel[..., 0] - s * rel[..., 1], s * rel[..., 0] + c * rel[..., 1]
    return out


def reproject_background(background: np.ndarray, angles: np.ndarray, rel_pose: np.ndarray, max_range_m: float) -> np.ndarray:
    """A background `[N]` drawn in the current frame, as the past frame at `rel_pose` (its place in the current frame) sees it:
    each return becomes a point, the gaps between neighbouring returns are filled at four points a beam so a wall seen from
    nearer stays solid, the points move into the past frame and each beam keeps its nearest. Beams nothing lands on read
    `max_range_m`, no return, so laying the result over a scan by `min` leaves them as they were."""
    r = np.asarray(background, np.float64)
    hit = np.isfinite(r) & (r < max_range_m)
    fwd, left = r * np.cos(angles), r * np.sin(angles)
    pts = [np.stack([fwd[hit], left[hit]], 1)]
    pair = hit[:-1] & hit[1:]
    for t in (0.25, 0.5, 0.75):
        pts.append(np.stack([fwd[:-1][pair] * (1 - t) + fwd[1:][pair] * t, left[:-1][pair] * (1 - t) + left[1:][pair] * t], 1))
    p = np.concatenate(pts) - rel_pose[:2]
    c, s = np.cos(rel_pose[2]), np.sin(rel_pose[2])
    qf, ql = c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]
    step, n = float(angles[1] - angles[0]), len(angles)
    full_circle = step * n >= 2 * np.pi - 1e-6
    idx = np.round((np.arctan2(ql, qf) - angles[0]) / step).astype(int)
    if full_circle:
        idx %= n
    keep = (idx >= 0) & (idx < n)
    out = np.full(n, np.inf)
    np.minimum.at(out, idx[keep], np.hypot(qf, ql)[keep])
    return np.where(np.isfinite(out), out, max_range_m)


def ignore_beams(scan: np.ndarray, angles: np.ndarray, objects, radius: float, max_range_m: float,
                 positives: Optional[np.ndarray] = None) -> np.ndarray:
    """The beams `[N]` an annotated non-person object covers: the ignore region a wheelchair or a walker earns.

    **Built by `make_targets` itself**, with the same radius and the same geometry, so a beam is ignored exactly
    where it would have been a positive had the object been labelled a person. A second implementation of that
    neighbourhood would drift from the one the targets use, and these two agreeing is the whole point.

    `positives` subtracts the person beams, and the precedence has to run that way round: a wheelchair standing
    beside a person must not silence the person. `make_targets`' own class ordering already does this when both
    classes are passed to it at once -- the person class sorts last and takes the beam -- so this keeps that
    behaviour while leaving the person targets to their own untouched call.
    """
    objects = np.asarray(objects, np.float64).reshape(-1, 2)
    if not len(objects):
        return np.zeros(len(scan), bool)
    labels, _ = make_targets(anchor_ranges(scan, max_range_m), angles, {3: [tuple(o) for o in objects]},
                             vote_collect_radius=radius)
    mask = labels > 0
    return mask if positives is None else mask & ~np.asarray(positives, bool)


def ignore_near_labels(scan: np.ndarray, angles: np.ndarray, seen, unseen, beyond_m: float, positives: np.ndarray) -> np.ndarray:
    """DR-SPAAM's JRDB targets as an ignore mask (`step2 --ignore-unseen-m`): the beams `[N]` whose endpoint
    lies within `beyond_m` of a label, seen or not, and that are not a seen person's positive. `utils/train.py`'s
    `jrdb_targets` calls exactly these beams -1 -- neither person nor background -- so a person the laser does not see,
    and the ring around every person, stop being taught as background."""
    labels = np.concatenate([np.asarray(seen, np.float64).reshape(-1, 2), np.asarray(unseen, np.float64).reshape(-1, 2)])
    if not len(labels):
        return np.zeros(len(scan), bool)
    scan, angles = np.asarray(scan, np.float64), np.asarray(angles, np.float64)
    distance = np.hypot(labels[:, 0] * -np.sin(labels[:, 1]) - (scan * -np.sin(angles))[:, None],
                        labels[:, 0] * np.cos(labels[:, 1]) - (scan * np.cos(angles))[:, None])
    return (distance.min(axis=1) <= beyond_m) & ~np.asarray(positives, bool)


def head_class_count(head: str, spec: DatasetSpec) -> int:
    """How many classes the head is built to say: the dataset's for `multiclass`, one for `binary`.

    Not a flag. A head as wide as a dataset it was not trained on would carry columns nothing ever supervised,
    and one narrower would drop a class the dataset annotates -- so the width is the spec's and the checkpoint
    stores it (`network_shape`).
    """
    return len(spec.classes) if head == "multiclass" else 1


def class_annotations(spec: DatasetSpec, people, others, head: str) -> Dict[int, list]:
    """`make_targets`' `{label id: [(range, bearing), ...]}` for one frame.

    A `binary` head gets the people alone, which is what every run before this one trained against. A
    `multiclass` head gets every class the spec annotates, each under the id `class_ids` gives it, so DROW's
    wheelchairs and walkers become their own targets instead of background. `others` arrives in
    `spec.other_detections` order, which is the order `class_ids` after the person follows.
    """
    gt: Dict[int, list] = {spec.class_ids[0]: [tuple(p) for p in np.asarray(people, np.float64).reshape(-1, 2)]}
    if head == "binary":
        return gt
    for class_id, objects in zip(spec.class_ids[1:], others, strict=True):
        gt[class_id] = [tuple(o) for o in np.asarray(objects, np.float64).reshape(-1, 2)]
    return gt


def default_radii(spec: DatasetSpec, radii: Optional[Sequence[float]]) -> List[float]:
    """`--label-radius` as given, or `spec`'s recommended radii when it was not. The trainer stores this list, never the
    unset flag, which would read back as `stage2_training`'s historical 0.6 m."""
    return list(spec.label_radii_m if radii is None else radii)


def class_radii(spec: DatasetSpec, radii: Sequence[float]) -> Dict[int, float]:
    """`--label-radius` as `make_targets`' `{label id: radius}`: one value for every class the spec annotates, or one
    per class in `spec.classes` order, which is the order `class_ids` follows."""
    if len(radii) not in (1, len(spec.classes)):
        raise ValueError(f"--label-radius takes one value or one per class ({', '.join(spec.classes)}), not {len(radii)}")
    values = list(radii) * len(spec.classes) if len(radii) == 1 else list(radii)
    return {class_id: float(r) for class_id, r in zip(spec.class_ids, values, strict=True)}


def class_columns(labels: np.ndarray, class_ids: Tuple[int, ...]) -> np.ndarray:
    """`make_targets`' per-beam label ids `[N]` as the head's column indices: background 0, then one column per
    entry of `DatasetSpec.classes`, in that order.

    Two numbering schemes meet here and both are deliberate. The **ids** are DROW's, which `make_targets` has
    always worked in (`DatasetSpec.class_ids` says how it resolves a beam two classes cover). The **columns** follow
    `classes`, which lists the person first on every dataset, so the person's column is a property of the head
    rather than of the dataset.

    An id the spec does not list becomes background rather than some other class's column: the honest reading
    when a caller passed fewer classes than the dataset annotates, where the alternative mislabels it silently.
    """
    labels = np.asarray(labels)
    columns = np.zeros(labels.shape, dtype=np.int64)
    for column, class_id in enumerate(class_ids, start=1):
        columns[labels == class_id] = column
    return columns


def anchor_ranges(scans: np.ndarray, max_range_m: float) -> np.ndarray:
    """Ranges as the network read them (`sanitize_ranges`), for everything that anchors on a beam's endpoint -- vote decoding and
    training targets. Raw scans there would put a missing return's votes at infinity, or at FROG train/val's 61.0 m, while the
    network saw the range limit."""
    return sanitize_ranges(torch.from_numpy(np.asarray(scans, np.float32)), max_range_m).numpy()


@torch.no_grad()
def network_candidates(net: CalibrationNetwork, scans: np.ndarray, device, poses: Optional[np.ndarray] = None,
                       settings: DecodeSettings = DecodeSettings(), inclusive: bool = False) -> List[Tuple[np.ndarray, ...]]:
    """One recording `[T, N]` through the calibration network a frame at a time, each frame's candidates `(score, x, y)` decoded by
    `decode_frame`, each with the decoder features pooled from the beams whose votes land near it. A temporal network streams
    through its cache (`CalibrationNetwork.step`) and needs the recording's odometry `poses` `[T, 3]`. Non-default decode
    `settings`, which a stage-2 checkpoint carries once stamped, decode every class jointly and keep the person rows;
    `inclusive` keeps every class's, each frame then also giving its candidates' classes."""
    if net.temporal_lags and poses is None:
        raise ValueError(f"a temporal stage 2 (lags {net.temporal_lags}) needs the recording's poses to make its candidates")
    net.eval()
    angles = net.angles.cpu().numpy()
    out, cache = [], None
    for t, scan in enumerate(scans):
        ranges = torch.from_numpy(np.asarray(scan, np.float32)[None]).to(device)
        if net.temporal_lags:
            logit, votes, features, cache = net.step(ranges, torch.from_numpy(np.asarray(poses[t], np.float32)[None]).to(device), cache)
        else:
            logit, votes, features = net(ranges)
        offsets = beam_frame_votes(votes[0].cpu().numpy(), angles, net.vote_frame)
        probs = None if settings.is_default and not inclusive else class_probabilities(net.head_kind, net.class_norm, logit)[0].cpu().numpy()
        if inclusive:
            rows, weights = decode_classes(np.asarray(scan), angles, probs, offsets, TOP_P, net.max_range_m, settings)
            out.append((rows[:, 1:], weights @ features[0].T.cpu().numpy(), rows[:, 0].astype(np.int8)))
            continue
        candidates, weights = decode_candidates(np.asarray(scan), angles, torch.sigmoid(net.person_logit(logit))[0].cpu().numpy(), offsets, TOP_P,
                                                net.max_range_m, probs=probs, settings=settings)
        out.append((candidates, weights @ features[0].T.cpu().numpy()))
    return out


def decode_votes(scan: np.ndarray, angles: np.ndarray, prob: np.ndarray, votes: np.ndarray, weighted_avg: bool = False) -> List[Tuple[float, float, float]]:
    """Per-beam person probabilities and votes -> detections `(score, x, y)` in the detection frame, through DROW's vote grid
    with `train.evaluate_auc`'s settings; `weighted_avg` weights each detection's voters by their probability, in its position and
    its score, instead of averaging them plainly (`utils/stage2_probe.py`)."""
    r, phi = _win2global(scan[None], angles[None], votes[None, :, 0], votes[None, :, 1])
    probas = np.zeros((1, len(scan), 4), np.float32)
    probas[0, :, 3] = prob
    detections = votes_to_detections(r * -np.sin(phi), r * np.cos(phi), probas, weighted_avg=weighted_avg, **VOTE_DECODING)[0]
    return [(float(p[3]), float(x), float(y)) for x, y, p in detections]


# ---------------------------------------------------------------- data on the device

def gather(split: Split, seq: np.ndarray, frame: np.ndarray, device) -> Dict[str, torch.Tensor]:
    """Frames `[B, L]` of `split` as tensors, with each frame's time step (`frame_periods`)."""
    flat = split.offsets[seq] + frame
    d = split.data
    dt = split.dt[flat]
    arrays = dict(xy=d.xy[flat], score=d.score[flat], valid=d.valid[flat], target=d.target[flat], pose=d.pose[flat],
                  annotated=d.annotated[flat], gt_xy=d.gt_xy[flat], gt_valid=d.gt_valid[flat], gt_covered=d.gt_covered[flat],
                  features=d.features[flat].astype(np.float32), free_range=d.free_range[flat].astype(np.float32),
                  dt=dt.astype(np.float32), cls=d.cls[flat].astype(np.int64), other_xy=d.other_xy[flat], other_cls=d.other_cls[flat].astype(np.int64),
                  window=d.window[flat].astype(np.float32))
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in arrays.items()}


def detach(slots: Slots) -> Slots:
    return Slots(**{f.name: getattr(slots, f.name).detach() for f in fields(Slots)})


def refinement_loss(candidate_xy: torch.Tensor, cand_xy: torch.Tensor, cand_valid: torch.Tensor,
                    gt_xy: torch.Tensor, gt_valid: torch.Tensor, annotated: torch.Tensor, radius: float) -> torch.Tensor:
    """L1 from each candidate's refined position to the person it matched, averaged over matched candidates.

    **Computed here rather than cached.** `batch["target"]` is precomputed into the candidate cache by
    `frames_from_dataset`, which would be the natural home for this too -- but adding a field to `SequenceCandidates`
    changes the cache format and forces a rebuild that cost over 1,000 s for val alone. The batch already carries
    `gt_xy` and `gt_valid`, so one gated Hungarian per frame buys the target with no rebuild, and it only runs when the
    head exists.

    **Matched on the candidate's own position**, not its refined one (`matched_person_xy`): the target must be a fixed
    anchor, or the head drifts towards whichever person it has already moved closest to and the loss chases itself.
    """
    anchors = cand_xy.detach().cpu().numpy()
    valid = (cand_valid & annotated).cpu().numpy()
    people = gt_xy.detach().cpu().numpy()
    present = gt_valid.cpu().numpy()
    targets = np.stack([matched_person_xy(anchors[i], valid[i], people[i][present[i]], radius) for i in range(len(anchors))])
    matched = ~np.isnan(targets[..., 0])
    if not matched.any():
        return torch.zeros((), device=candidate_xy.device)
    target = torch.from_numpy(np.nan_to_num(targets)).to(candidate_xy.device, candidate_xy.dtype)
    keep = torch.from_numpy(matched).to(candidate_xy.device)
    return ((candidate_xy - target).abs().sum(-1) * keep).sum() / keep.sum()


def focal_loss(logit: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    ce = binary_cross_entropy_with_logits(logit, target.float(), reduction="none")
    p = torch.sigmoid(logit)
    return (ce * (1.0 - torch.where(target, p, 1.0 - p)) ** FOCAL_GAMMA * mask).sum()


# ---------------------------------------------------------------- scoring

def peak_f1(recs, precs) -> float:
    """The best harmonic mean of precision and recall along a curve -- DROW's `_peakf1` (`plot_utils.py`), mirrored so
    the scorer does not import matplotlib; `tests/test_peak_f1_eer.py` holds the two copies together."""
    recs, precs = np.asarray(recs, np.float64), np.asarray(precs, np.float64)
    return float(np.max(2 * precs * recs / np.clip(precs + recs, 1e-16, 2 + 1e-16))) if len(recs) else 0.0


def equal_error_rate(recs, precs) -> float:
    """Where precision and recall meet along a curve, averaged where they do not quite -- DROW's `_eer`, mirrored."""
    recs, precs = np.asarray(recs, np.float64), np.asarray(precs, np.float64)
    if not (precs != 0).any() or not (recs != 0).any():
        return 0.0
    p1, r1 = int(np.nonzero(precs != 0)[0][0]), int(np.nonzero(recs != 0)[0][0])
    idx = int(np.argmin(np.abs(precs[p1:] - recs[r1:])))
    return float((precs[p1 + idx] + recs[r1 + idx]) / 2)


def score_detections(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius: float = MATCH_RADIUS_M, fp_budget: Optional[float] = None) -> Dict[str, float]:
    """AP at `radius` over frames of (scores, xy, annotated people), plus precision, recall and false positives and negatives per frame
    at 0.3, read off the same precision-recall curve (`tracker_sweep.score_populated`). With `fp_budget`, also the model's own operating
    point: the lowest threshold whose false positives per frame stay within the budget, with its recall and errors (`own_*`). No frames
    -- a window with nothing annotated -- gives undefined metrics."""
    if not frames:
        return dict(ap=float("nan"), precision=float("nan"), recall=float("nan"), fp_per_frame=float("nan"), fn_per_frame=float("nan"), frames=0, people=0)
    d_s, d_xy, d_f, g_xy, g_f = [], [], [], [], []
    for f, (scores, xy, gt) in enumerate(frames):
        d_s.append(scores), d_xy.append(xy), d_f.append(np.full(len(scores), f)), g_xy.append(gt), g_f.append(np.full(len(gt), f))
    g_f = np.concatenate(g_f)
    n_gt, n = len(g_f), len(frames)
    if not sum(len(s) for s in d_s):    # nothing detected anywhere -- a rare class can do that -- is no precision-recall curve
        return dict(ap=0.0 if n_gt else float("nan"), precision=float("nan"), recall=0.0 if n_gt else float("nan"),
                    fp_per_frame=0.0, fn_per_frame=n_gt / n, frames=n, people=n_gt, peak_f1=0.0, eer=0.0)
    recs, precs, threshs = _prec_rec_2d(np.concatenate(d_s).astype(np.float32), np.concatenate(d_xy).astype(np.float32), np.concatenate(d_f),
                                         np.concatenate(g_xy).astype(np.float32), g_f, np.full(len(g_f), radius, np.float32))
    idx = np.nonzero(np.asarray(threshs) >= OPERATING_THRESHOLD)[0]
    i = int(idx[-1]) if len(idx) else 0
    tp = float(recs[i]) * n_gt
    fp = tp * (1 - float(precs[i])) / float(precs[i]) if precs[i] > 0 else float("nan")
    result = dict(ap=_safe_auc(recs, precs), precision=float(precs[i]), recall=float(recs[i]), fp_per_frame=fp / n, fn_per_frame=(n_gt - tp) / n,
                  frames=n, people=n_gt, peak_f1=peak_f1(recs, precs), eer=equal_error_rate(recs, precs))
    if fp_budget is not None:
        recs, precs = np.asarray(recs, np.float64), np.asarray(precs, np.float64)
        tps = recs * n_gt
        fps = np.where(precs > 0, tps * (1 - precs) / np.where(precs > 0, precs, 1.0), np.inf) / n
        within = np.nonzero(fps <= fp_budget + FP_BUDGET_TOLERANCE)[0]
        j = int(within[-1]) if len(within) else None
        result.update(own_threshold=float(threshs[j]) if j is not None else float("nan"), own_recall=float(recs[j]) if j is not None else float("nan"),
                      own_fp_per_frame=float(fps[j]) if j is not None else float("nan"), own_fn_per_frame=(n_gt - float(tps[j])) / n if j is not None else float("nan"))
    return result


def peak_f1_threshold(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius: float = MATCH_RADIUS_M) -> float:
    """The score threshold at the peak F1 of `score_detections`' own precision-recall curve over `frames`."""
    d_s = np.concatenate([np.asarray(s, np.float32).reshape(-1) for s, _, _ in frames])
    d_xy = np.concatenate([np.asarray(xy, np.float32).reshape(-1, 2) for _, xy, _ in frames])
    d_f = np.concatenate([np.full(len(np.asarray(s).reshape(-1)), f) for f, (s, _, _) in enumerate(frames)])
    gt = [np.asarray(g, np.float32).reshape(-1, 2) for _, _, g in frames]
    g_f = np.concatenate([np.full(len(g), f) for f, g in enumerate(gt)])
    recs, precs, threshs = (np.asarray(a, np.float64) for a in _prec_rec_2d(d_s, d_xy, d_f, np.concatenate(gt), g_f,
                                                                             np.full(len(g_f), radius, np.float32)))
    f1 = np.where(recs + precs > 0, 2 * recs * precs / np.where(recs + precs > 0, recs + precs, 1.0), 0.0)
    return float(threshs[int(np.nanargmax(f1))])


BESIDE_M = 1.0      # an unmatched detection this near a label is a duplicate or a displaced vote, not one on no one


def range_bands(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], edges: Sequence[float], radius: float = MATCH_RADIUS_M,
                threshold: float = OPERATING_THRESHOLD) -> Dict[str, Dict[str, float]]:
    """`frames` scored band by band of range from the sensor, `[0, e1)`, `[e1, e2)`, ..., `[ek, inf)`: each band's labels
    and detections cut alike and scored by `score_detections`, beside its errors at `threshold` per frame -- people found
    and missed (one to one inside `radius`), and unmatched detections split into those within `BESIDE_M` of any label of
    the frame (a duplicate or a displaced vote) and those on no one. A band's AP is not a share of the whole's; a
    detection and its person on opposite sides of an edge fall apart, which touches only the people within `radius` of it.

    Each error is also given its cause. A missed person's detection was **taken** by a neighbour (one at or above
    `threshold` lies within `radius`, matched to someone else), ranked **below the threshold** (only weaker ones lie
    within `radius`), **displaced** (none within `radius`, one within `BESIDE_M`), or is **absent** (nothing within
    `BESIDE_M` at any score). A false positive beside a person is a **duplicate** (within `radius` of someone found), the
    **displaced** half of a miss (within `BESIDE_M` of someone missed), a second detection **beside someone found**, or
    beside a label only **across the band's edge**."""
    bounds = [0.0, *map(float, edges), np.inf]
    out: Dict[str, Dict[str, float]] = {}
    causes = ("fn_taken", "fn_below_threshold", "fn_displaced", "fn_absent",
              "fp_duplicate", "fp_displaced", "fp_beside_found", "fp_beside_across_edge")
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        cut, count = [], dict(tp=0, fn=0, beside=0, no_one=0, kept=0, **{c: 0 for c in causes})
        for scores, xy, gt in frames:
            scores, xy = np.asarray(scores, np.float64).reshape(-1), np.asarray(xy, np.float64).reshape(-1, 2)
            gt = np.asarray(gt, np.float64).reshape(-1, 2)
            d_in = (np.linalg.norm(xy, axis=1) >= lo) & (np.linalg.norm(xy, axis=1) < hi)
            g_in = (np.linalg.norm(gt, axis=1) >= lo) & (np.linalg.norm(gt, axis=1) < hi)
            cut.append((scores[d_in], xy[d_in], gt[g_in]))
            kept = scores[d_in] >= threshold
            det, people = xy[d_in][kept], gt[g_in]
            matched, found = np.zeros(len(det), bool), np.zeros(len(people), bool)
            if len(det) and len(people):
                distance = np.linalg.norm(det[:, None] - people[None], axis=-1)
                rows, cols = linear_sum_assignment(np.where(distance <= radius, distance, 1e6))
                hit = distance[rows, cols] <= radius
                matched[rows[hit]], found[cols[hit]] = True, True
            near_label = (np.linalg.norm(det[:, None] - gt[None], axis=-1).min(1) <= BESIDE_M) if len(gt) else np.zeros(len(det), bool)
            count["tp"] += int(matched.sum())
            count["fn"] += len(people) - int(matched.sum())
            count["beside"] += int((~matched & near_label).sum())
            count["no_one"] += int((~matched & ~near_label).sum())
            count["kept"] += len(det)
            band_xy = xy[d_in]
            to_band = np.linalg.norm(people[:, None] - band_xy[None], axis=-1) if len(band_xy) else np.full((len(people), 0), np.inf)
            for p in np.nonzero(~found)[0]:
                within = to_band[p] <= radius
                cause = ("taken" if (within & kept).any() else "below_threshold" if within.any()
                         else "displaced" if (to_band[p] <= BESIDE_M).any() else "absent")
                count[f"fn_{cause}"] += 1
            to_people = np.linalg.norm(det[:, None] - people[None], axis=-1) if len(people) else np.full((len(det), 0), np.inf)
            for d in np.nonzero(~matched & near_label)[0]:
                cause = ("duplicate" if (to_people[d][found] <= radius).any() else "displaced" if (to_people[d][~found] <= BESIDE_M).any()
                         else "beside_found" if (to_people[d][found] <= BESIDE_M).any() else "beside_across_edge")
                count[f"fp_{cause}"] += 1
        n = len(frames)
        row = score_detections(cut, radius) if sum(len(g) for _, _, g in cut) else dict(ap=float("nan"), people=0)
        out[f"{lo:g}-{hi:g}"] = dict(ap=float(row["ap"]), people=int(row["people"]), tp_per_frame=count["tp"] / n,
                                     fn_per_frame=count["fn"] / n, fp_beside_a_person_per_frame=count["beside"] / n,
                                     fp_on_no_one_per_frame=count["no_one"] / n, detections_per_frame=count["kept"] / n,
                                     **{f"{c}_per_frame": count[c] / n for c in causes})
    return out


def sector_bands(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], n_sectors: int = 12,
                 radius: float = MATCH_RADIUS_M) -> Dict[str, Dict[str, float]]:
    """`frames` scored sector by sector of bearing (phi = atan2(-x, y)), `n_sectors` equal ones from -180 deg: each
    sector's labels and detections cut alike and scored by `score_detections`, as `range_bands` cuts by range."""
    edges = np.linspace(-np.pi, np.pi, n_sectors + 1)
    out: Dict[str, Dict[str, float]] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        cut = []
        for scores, xy, gt in frames:
            scores, xy = np.asarray(scores, np.float64).reshape(-1), np.asarray(xy, np.float64).reshape(-1, 2)
            gt = np.asarray(gt, np.float64).reshape(-1, 2)
            d_phi, g_phi = np.arctan2(-xy[:, 0], xy[:, 1]), np.arctan2(-gt[:, 0], gt[:, 1])
            d_in, g_in = (d_phi >= lo) & (d_phi < hi), (g_phi >= lo) & (g_phi < hi)
            cut.append((scores[d_in], xy[d_in], gt[g_in]))
        row = score_detections(cut, radius) if sum(len(g) for _, _, g in cut) else dict(ap=float("nan"), people=0)
        out[f"{np.degrees(lo):g}-{np.degrees(hi):g}"] = dict(ap=float(row["ap"]), people=int(row["people"]))
    return out


def band_columns(played: Dict[str, list], edges: Sequence[float]) -> Dict[str, Dict[str, object]]:
    """Each side of one pass scored by `range_bands`, its errors read at that side's own whole-range peak F1."""
    columns = {}
    for side, frames in played.items():
        threshold = peak_f1_threshold(frames)
        bands = range_bands(frames, edges, threshold=threshold)
        columns[side] = dict(threshold=threshold, bands=bands)
        print(f"  by range, {side} (errors at its peak-F1 threshold {threshold:.3f}): " + "; ".join(
            f"{name} m AP {b['ap']:.2%} over {b['people']} people, missed {b['fn_per_frame']:.2f} beside {b['fp_beside_a_person_per_frame']:.2f} "
            f"on no one {b['fp_on_no_one_per_frame']:.2f} a frame" for name, b in bands.items()), flush=True)
    return columns


def restrict_to_range(frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], radius_m: float,
                     detections: bool = False) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """`evaluate`'s scored frames with everything past `radius_m` of the sensor removed, for item 82's column.

    **A scoring pass, not a run.** The memory must play every candidate it was trained to see -- dropping the far
    ones before the replay would change what competes for a slot, which is a different detector rather than a
    restricted score of this one. So this takes the frames the replay already produced and scores them again.

    `detections` chooses between the two readings of the owner's decision, and both are reported because the
    decision does not pick one. Left off, only the **labels** are truncated, which is what "ground truth
    truncated at 10 m" says and charges this detector for every vote it places further out. Turned on, the
    detections go too, which is what a 10 m-trained baseline does by construction, since it cannot represent a
    position past its own limit. The gap between the two is the price of training at 29.99 m.

    Frames are kept even when nothing survives in them: a frame is the denominator of false positives per frame,
    so dropping it would deflate that rate rather than restrict it.
    """
    out = []
    for scores, xy, gt in frames:
        gt = np.asarray(gt, np.float64).reshape(-1, 2)
        gt = gt[np.linalg.norm(gt, axis=1) <= radius_m] if len(gt) else gt
        scores, xy = np.asarray(scores), np.asarray(xy).reshape(-1, 2)
        if detections and len(scores):
            near = np.linalg.norm(xy.astype(np.float64), axis=1) <= radius_m
            scores, xy = scores[near], xy[near]
        out.append((scores, xy, gt))
    return out


def restricted_columns(played: Dict[str, list], radius_m: float) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Item 82's columns: one pass's frames scored again under both readings of a restricted label set.

    Every side the caller hands over is scored, in the order it hands them: stage 3 has two, `candidates` and
    `memory`, and stage 2 has one. The sides were literals here until a stage-2 run needed the same column,
    which is the same mistake as a helper hardcoding its dataset ([`gotchas.md`](../memory/gotchas.md)).
    """
    columns = {}
    for reading, detections in (("labels", False), ("labels_and_detections", True)):
        key = f"within_{radius_m:g}m_{reading}"
        columns[key] = {side: score_detections(restrict_to_range(frames, radius_m, detections))
                        for side, frames in played.items()}
        for side, row in columns[key].items():
            print(f"  within {radius_m:g} m, {reading}, {side}: AP {row['ap']:.2%} P {row['precision']:.1%} "
                  f"R {row['recall']:.1%} FP {row['fp_per_frame']:.3f} over {row['people']} people", flush=True)
    return columns


def coasting_hits(report_xy: np.ndarray, kept_xy: np.ndarray, gt_xy: np.ndarray, radius: float) -> int:
    """How many annotated people `[G, 2]` that no kept candidate `[C, 2]` covers are covered by a coasting report `[R, 2]`, one to one."""
    if not len(report_xy) or not len(gt_xy):
        return 0
    _, covered = candidate_targets(kept_xy, np.ones(len(kept_xy), bool), gt_xy, radius)
    target, _ = candidate_targets(report_xy, np.ones(len(report_xy), bool), gt_xy[~covered], radius)
    return int(target.sum())


@torch.no_grad()
def memory_ms_per_frame(model: ObjectMemory, split: Split, device, frames: int = TIMED_FRAMES,
                        spec: DatasetSpec = FROG) -> float:
    """Milliseconds per `ObjectMemory.step` for one stream, as on the robot, over the first recording's first `frames` frames after one
    untimed warm-up step."""
    model.eval()
    n = min(frames + 1, int(split.lengths[0]))
    batch = gather(split, np.zeros((1, n), dtype=int), np.arange(n)[None], device)
    slots = model.initial_state(1, device)
    synchronise = str(device).startswith("cuda")        # `detect_device` hands back a string, or a DirectML device object
    elapsed = 0.0
    for t in range(n):
        if synchronise:
            torch.cuda.synchronize()
        start = time.perf_counter()
        slots = model.step(batch["xy"][:, t], batch["score"][:, t], batch["valid"][:, t], batch["pose"][:, t], batch["dt"][:, t], slots,
                           cand_features=batch["features"][:, t], free_range=batch["free_range"][:, t],
                           angles=laser_angles(batch["xy"].device, spec)).slots
        if synchronise:
            torch.cuda.synchronize()
        elapsed += (time.perf_counter() - start) if t else 0.0
    model.train()
    return 1000.0 * elapsed / max(n - 1, 1)


def annotated_starts(annotated: np.ndarray, room: int, warmup_frames: int, span: int) -> np.ndarray:
    """The window starts `0..room` whose scored span holds at least one annotated frame, so the window returns something."""
    counted = np.concatenate([[0], np.cumsum(annotated.astype(np.int64))])
    starts = np.arange(room + 1)
    return starts[counted[starts + span] - counted[starts + warmup_frames] > 0]


def evaluation_segments(split, windows: int, window_frames: int, warmup_frames: int) -> List[Tuple[int, int, int, int]]:
    """(recording, first frame, frames, warm-up frames before scoring): whole recordings when `windows` is 0, otherwise about
    `windows` evenly spaced windows of warm-up plus `window_frames`, shared among the recordings long enough to hold one in
    proportion to how much of each is placeable.

    A window is placeable where its scored span holds an annotated frame; evenly spaced over the whole recording, 6 of 64 held
    none on the 2026-10-09 val cache and cost their warm-up for no signal. Where nothing is
    annotated at all the whole range is used, so a smoke run still gets its windows."""
    span = warmup_frames + window_frames
    room = {s: int(n) - span for s, n in enumerate(split.lengths) if n >= span}
    if not windows or not room:
        return [(s, 0, int(n), 0) for s, n in enumerate(split.lengths)]
    placeable = {s: annotated_starts(split.data.annotated[split.offsets[s]:split.offsets[s] + int(split.lengths[s])], r, warmup_frames, span)
                 for s, r in room.items()}
    placeable = {s: starts for s, starts in placeable.items() if len(starts)} or {s: np.arange(r + 1) for s, r in room.items()}
    total = sum(len(starts) for starts in placeable.values())
    return [(s, int(starts[i]), span, warmup_frames) for s, starts in placeable.items()
            for i in np.unique(np.linspace(0, len(starts) - 1, max(1, round(windows * len(starts) / total))).astype(int))]


def frame_identities(stream: str, generation: np.ndarray, match_index: np.ndarray, matched: np.ndarray, source: np.ndarray,
                     person: np.ndarray, report: np.ndarray, frame: int) -> List[str]:
    """The identity of each person `evaluate` reports in one frame, in its order: the kept candidates, then the coasting
    slots. A candidate is the slot that matched it or was filled from it, written `stream:slot:generation`, where
    `generation` `[K]` counts the slot's fillings, so a slot retired and reused is a new identity. A candidate no slot
    backs is an identity of its own for this frame alone, since nothing carries it to the next."""
    backing = np.full(len(person), -1)
    backing[match_index[matched]] = np.flatnonzero(matched)
    filled = source >= 0
    backing[source[filled]] = np.flatnonzero(filled)
    ids = [f"{stream}:{k}:{generation[k]}" if k >= 0 else f"{stream}:free:{frame}:{p}"
           for p, k in enumerate(backing) if person[p]]
    return ids + [f"{stream}:{k}:{generation[k]}" for k in np.flatnonzero(report)]


@torch.no_grad()
def evaluate(model: ObjectMemory, split: Split, device, stride: int, streams: int, segments: List[Tuple[int, int, int, int]],
             # 256, not 512, since 2026-10-25. `gather` fancy-indexes `d.features[flat]`, which copies a fresh
    # `eval_batch x slice_frames x TOP_P x feature_dim` array -- 128 MiB at 512 frames, and the site of **three** of
    # this sweep's five out-of-memory failures (`memory/gotchas.md`). Halving it halves that peak and **cannot change
    # any number**: the loop below carries `slots` across slices, so this is purely how evaluation is chunked. Verified
    # by reading the loop rather than assumed -- an earlier guess that the `.astype` was the culprit was wrong.
    slice_frames: int = 256, extra_radii: Sequence[float] = (), reset_every_s: Optional[float] = None,
             drift_m_per_s: float = 0.0, heading_deg_per_s: float = 0.0, frames_out: Optional[Dict[str, list]] = None,
             compute_metrics: bool = True, spec: DatasetSpec = FROG, identities_out: Optional[list] = None) -> Dict[str, Dict[str, float]]:
    """Play each segment (recording, first frame, frames, warm-up) from empty memory, `streams` at a time, and score every
    `stride`-th annotated frame after its warm-up: the candidates alone, and the candidates rescored plus coasting slots.
    Frames are gathered `slice_frames` at a time, so memory is bounded by streams x slice rather than by the longest recording.

    The memory's scores also carry its own operating point at the candidates' false positives per frame, coasting reports at 0.3 per
    frame with the share landing on people no kept candidate covers, and the median rescoring shift in logits on candidates that are a
    person and on the rest; `extra_radii` adds AP at further match radii to both, as `ap_<radius>m`.

    `reset_every_s` empties every stream's memory on that period, which measures how long a memory the model actually uses; `drift_m_per_s` and `heading_deg_per_s` corrupt the odometry the slots are keyed on, which prices the room-frame design
    against a robot whose odometry drifts. `frames_out`, when given, receives the scored frames as `candidates` and
    `memory` lists of (scores, xy, annotated people), with each frame's packed index in `index`; `compute_metrics=False` then skips
    the metrics, which on every annotated test frame cost far more than the replay. `identities_out`, when given,
    receives beside each `memory` frame the identity of every person it reports (`frame_identities`)."""
    model.eval()
    raw, memory, index, rescored, slot_age = [], [], [], [], []
    shift_person, shift_other = [], []
    coast_reports, coast_hits = 0, 0
    # An inclusive split carries every class's candidates: person metrics read the person's alone, and each other class is
    # scored against its own labels beside them. A split of person candidates -- every split before -- takes neither branch.
    others = range(1, len(spec.classes)) if bool((split.data.cls > 0).any()) else range(0)
    class_raw, class_memory = {c: [] for c in others}, {c: [] for c in others}
    segments = sorted(segments, key=lambda seg: -seg[2])
    for group in [segments[i:i + streams] for i in range(0, len(segments), streams)]:
        length = max(seg[2] for seg in group)
        recording = np.array([seg[0] for seg in group])[:, None]
        frame = np.array([seg[1] for seg in group])[:, None] + np.minimum(np.arange(length)[None], np.array([seg[2] for seg in group])[:, None] - 1)
        chosen = np.zeros(frame.shape, dtype=bool)
        for b, (s, first, frames, warmup) in enumerate(group):
            scored = np.nonzero(split.data.annotated[split.offsets[s] + first + warmup:split.offsets[s] + first + frames])[0] + warmup
            chosen[b, scored[::stride]] = True
        slots = model.initial_state(len(group), device)
        generation = np.zeros(tuple(slots.alive.shape), np.int64)
        since_reset, since_start = np.zeros(len(group)), np.zeros(len(group))
        for t0 in range(0, length, slice_frames):
            t1 = min(t0 + slice_frames, length)
            batch = gather(split, recording.repeat(t1 - t0, 1), frame[:, t0:t1], device)
            for t in range(t0, t1):
                i = t - t0
                step_s = batch["dt"][:, i].cpu().numpy()
                due, since_reset = periodic_reset(since_reset, step_s, reset_every_s)
                since_start = since_start + step_s
                pose = batch["pose"][:, i]
                if drift_m_per_s or heading_deg_per_s:
                    pose = torch.from_numpy(perturb_poses(pose.cpu().numpy(), since_start, drift_m_per_s, heading_deg_per_s)).to(device)
                out = model.step(batch["xy"][:, i], batch["score"][:, i], batch["valid"][:, i], pose, batch["dt"][:, i], slots,
                                 reset=torch.from_numpy(due | (t == 0)).to(device), cand_features=batch["features"][:, i],
                                 free_range=batch["free_range"][:, i], angles=laser_angles(device, spec))
                slots = out.slots
                if identities_out is not None:
                    generation += (out.events.source >= 0).cpu().numpy()
                rows = np.nonzero(chosen[:, t])[0]
                if not len(rows):
                    continue
                cand_p = torch.sigmoid(out.candidate_logit)[rows].cpu().numpy()
                slot_p = torch.sigmoid(out.slot_logit)[rows].cpu().numpy()
                valid, xy, coasting = batch["valid"][rows, i].cpu().numpy(), batch["xy"][rows, i].cpu().numpy(), out.coasting[rows].cpu().numpy()
                # Scored inside each frame's camera window alone, where the labels are; everything without one.
                seen = in_window(batch["xy"][rows, i], batch["window"][rows, i]).cpu().numpy()
                slot_seen = in_window(out.slot_xy[rows], batch["window"][rows, i]).cpu().numpy()
                # Where the memory reports each candidate. Identical to `xy` unless the memory has
                # a refinement head, and the `raw` row below keeps `xy` either way -- the candidates baseline has to
                # keep its own positions or the comparison measures the arm against itself.
                refined = out.candidate_xy[rows].cpu().numpy()
                slot_xy, score = out.slot_xy[rows].cpu().numpy(), batch["score"][rows, i].cpu().numpy()
                match_index, matched_slot = out.events.match_index[rows].cpu().numpy(), out.events.matched[rows].cpu().numpy()
                age_s = out.slots.age_s[rows].cpu().numpy()
                shift = (out.candidate_logit - torch.logit(batch["score"][:, i].clamp(PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)))[rows].cpu().numpy()
                target = batch["target"][rows, i].cpu().numpy()
                gt = [batch["gt_xy"][r, i][batch["gt_valid"][r, i]].cpu().numpy() for r in rows]
                cls = batch["cls"][rows, i].cpu().numpy()
                other_xy, other_cls = batch["other_xy"][rows, i].cpu().numpy(), batch["other_cls"][rows, i].cpu().numpy()
                for j in range(len(rows)):
                    person = valid[j] & (cls[j] == 0) & seen[j]
                    report = coasting[j] & (slot_p[j] >= MIN_REPORTED_SCORE) & slot_seen[j]
                    index.append(int(split.offsets[recording[rows[j], 0]] + frame[rows[j], t]))
                    raw.append((score[j][person], xy[j][person], gt[j]))
                    # Where the rescored candidates end and the coasting reports begin in the frame built below: the one
                    # number that separates "the memory scored this wrong" from "the memory invented it".
                    rescored.append(int(person.sum()))
                    # Each reported candidate's backing slot age, scattered from the slot that matched it: the quantity a
                    # creation or confirmation rule acts on. NaN where no slot matched the candidate.
                    backing = np.full(len(valid[j]), np.nan)
                    taken = matched_slot[j]
                    backing[match_index[j][taken]] = age_s[j][taken]
                    slot_age.append(backing[person])
                    memory.append((np.concatenate([cand_p[j][person], slot_p[j][report]]), np.concatenate([refined[j][person], slot_xy[j][report]]), gt[j]))
                    if identities_out is not None:
                        s, first = group[rows[j]][:2]
                        identities_out.append(frame_identities(f"{s}-{first}", generation[rows[j]], match_index[j], matched_slot[j],
                                                               out.events.source[rows[j]].cpu().numpy(), person, report, index[-1]))
                    shift_person.append(shift[j][person & target[j]]), shift_other.append(shift[j][person & ~target[j]])
                    for c in others:
                        mine, labels = valid[j] & (cls[j] == c) & seen[j], other_xy[j][other_cls[j] == c]
                        class_raw[c].append((score[j][mine], xy[j][mine], labels))
                        class_memory[c].append((cand_p[j][mine], refined[j][mine], labels))
                    confident = coasting[j] & (slot_p[j] >= OPERATING_THRESHOLD) & slot_seen[j]
                    coast_reports += int(confident.sum())
                    coast_hits += coasting_hits(slot_xy[j][confident], xy[j][person & (cand_p[j] >= OPERATING_THRESHOLD)], gt[j], MATCH_RADIUS_M)
    model.train()
    if frames_out is not None:
        frames_out.update(candidates=raw, memory=memory, index=index, rescored=rescored, slot_age=slot_age)
    if not compute_metrics:
        return dict(candidates={}, memory={})
    base, new = score_detections(raw), score_detections(memory)
    new.update(score_detections(memory, fp_budget=base["fp_per_frame"]) if memory else {})
    new["exchange_rate"] = exchange_rate(base["fp_per_frame"], base["fn_per_frame"], new["fp_per_frame"], new["fn_per_frame"])
    shift_person, shift_other = np.concatenate(shift_person or [np.zeros(0)]), np.concatenate(shift_other or [np.zeros(0)])
    new.update(rescore_shift_person=float(np.median(shift_person)) if len(shift_person) else float("nan"),
               rescore_shift_other=float(np.median(shift_other)) if len(shift_other) else float("nan"),
               coast_per_frame=coast_reports / max(len(memory), 1), coast_precision=coast_hits / coast_reports if coast_reports else float("nan"))
    for radius in extra_radii:
        base[f"ap_{radius:g}m"], new[f"ap_{radius:g}m"] = score_detections(raw, radius=radius)["ap"], score_detections(memory, radius=radius)["ap"]
    if others:
        base["class_ap"] = {spec.classes[c]: score_detections(class_raw[c])["ap"] for c in others}
        new["class_ap"] = {spec.classes[c]: score_detections(class_memory[c])["ap"] for c in others}
    return dict(candidates=base, memory=new)


# ---------------------------------------------------------------- training

def partition_tag(spec: DatasetSpec, mode: str) -> str:
    """What fills the cache key's partition slot: FROG's partition, or the dataset's own name where it has none.

    A decimated chain is tagged too. Its sector count already separates it, and saying it twice costs nothing
    and reads plainly in a directory listing of 64 cache files.
    """
    tag = mode if spec.name == "frog" else spec.name if mode == spec.partitions[0] else f"{spec.name}-{mode}"
    return tag if spec.decimate == 1 else f"{tag}-d{spec.decimate}"


def candidate_cache_path(name: str, limit: int, stage2: Optional[Path], mode: str = DEFAULT_MODE,
                         spec: DatasetSpec = FROG, inclusive: bool = False) -> Path:
    """Where split `name`'s candidates are cached: LFE-Peaks' when `stage2` is None, otherwise those of the checkpoint at `stage2`,
    keyed by its run directory, file name and write time, and by the decoder, so a new checkpoint or decoder never reads stale ones.

    `transferred`'s test split is `official`'s person-free complement under the same split name, so the partition is part of the
    key; so is the sector count, which is what carries the dataset's beam grid into the name. An inclusive memory's
    candidates, every class's, are cached apart from the person's."""
    source = "lfe-peaks" if stage2 is None else f"network-{stage2.parent.name}-{stage2.stem}-{int(stage2.stat().st_mtime)}-nms-mean"
    source += "-classes" if inclusive else ""
    return CACHE_DIR / (f"{source}_{partition_tag(spec, mode)}_{name}_f{CANDIDATE_FLOOR}_p{TOP_P}_s{spec.sectors}"
                        f"{f'_first{limit}' if limit else ''}.pkl")


def candidate_cache_payload(seqs: Sequence["SequenceCandidates"]) -> List[Dict[str, np.ndarray]]:
    """`seqs` as plain dicts of arrays, so a cache loads from any module rather than only from this script run as `__main__`."""
    return [{f.name: getattr(s, f.name) for f in fields(SequenceCandidates)} for s in seqs]


def write_candidate_cache(path: Path, seqs: Sequence["SequenceCandidates"]) -> None:
    """Write `seqs` to `path`, **streamed**, because the cache is too big to hold twice.

    `pickle.dumps` builds the entire byte string beside the object graph it is encoding, so writing that way
    needs about twice the cache. DROW's train split is 341,147 frames at roughly 5 KB each -- some 1.7 GB -- and
    on 2026-11-05 the second copy raised `MemoryError` after 56 minutes of decoding, with the raw scans and
    torch already resident. `pickle.dump` to an open file encodes through a 64 KB frame buffer instead.

    The protocol is left at the default, which is what `pickle.dumps` used, so the bytes are unchanged: caches
    written before this still load, and caches written here load under the old code.
    """
    with path.open("wb") as stream:
        pickle.dump(candidate_cache_payload(seqs), stream)


def read_candidate_cache(path: Path) -> List["SequenceCandidates"]:
    """`path`'s cache, **streamed**, for the same reason `write_candidate_cache` streams: `pickle.loads` needs
    the whole file as a `bytes` beside the arrays it decodes into."""
    with path.open("rb") as stream:
        return [SequenceCandidates(**fields_of) for fields_of in pickle.load(stream)]


def decode_split_candidates(name: str, limit: int, stage2: Optional[Path], device, mode: str,
                            spec: DatasetSpec, inclusive: bool = False) -> List[SequenceCandidates]:
    """`spec`'s `name` split decoded into per-recording candidates: LFE-Peaks' when `stage2` is None, otherwise the trained
    calibration network's at `stage2`, with its decoder features.

    **This is a separate function so that its locals die before `pack` runs**, which is a memory decision rather than a
    structural one. The raw dataset is ~614 MB of scans on DROW and the closure holds the network beside it, while `pack`
    concatenates every field across recordings and therefore needs a second full copy of the candidates -- 1.7 GB on DROW's
    train split. Holding the dataset across that peak costs 0.8 GB for nothing, and `load_split` used to.
    """
    checkpoint = None if stage2 is None else torch.load(stage2, map_location="cpu")
    if checkpoint is not None:
        refuse_open_circle(checkpoint, spec)
    # LFE-Peaks keeps the loader's legacy clamp it was always run with; the network reads raw scans and sanitises them itself
    ds = spec.load(name, LFE_MISSING_RETURN_M if stage2 is None else None, mode)
    angles = spec.angles()
    if stage2 is None:
        detector = LFEPeaksDetector(peak_height=CANDIDATE_FLOOR)

        def candidates_of(s):
            return [(c := np.asarray(detector.detect(scan, angles), dtype=np.float64).reshape(-1, 3), np.zeros((len(c), 0)))
                    for scan in spec.thin(np.asarray(ds.scans[s], np.float32))]
    else:
        net = calibration_network(checkpoint, angles).to(device)
        settings = decode_settings(checkpoint.get("args", {}))
        if not settings.is_default:
            print(f"decoding {stage2.name} as stamped: {settings.tag}", flush=True)

        def candidates_of(s):
            return network_candidates(net, spec.thin(np.asarray(ds.scans[s], np.float32)), device,
                                      poses=np.asarray(ds.odoms[s]["xya"], np.float32) if net.temporal_lags else None, settings=settings,
                                      inclusive=inclusive)
    return build_candidates(ds, candidates_of, TOP_P, MATCH_RADIUS_M, recordings=limit, spec=spec)


def load_sequences(name: str, limit: int, stage2: Optional[Path], device, mode: str = DEFAULT_MODE,
                   spec: DatasetSpec = FROG, inclusive: bool = False) -> List[SequenceCandidates]:
    """Cached candidates of every recording of `spec`'s `name` split, one `SequenceCandidates` per recording: the person's, or
    with `inclusive` every class's."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = candidate_cache_path(name, limit, stage2, mode, spec, inclusive)
    if path.exists():
        return read_candidate_cache(path)
    t0 = time.time()
    seqs = decode_split_candidates(name, limit, stage2, device, mode, spec, inclusive)
    write_candidate_cache(path, seqs)
    print(f"built {path.name}: {len(seqs)} recordings, {sum(len(s.time) for s in seqs)} frames, {time.time() - t0:.0f} s", flush=True)
    return seqs


def load_split(name: str, limit: int, stage2: Optional[Path], device, mode: str = DEFAULT_MODE,
               spec: DatasetSpec = FROG, inclusive: bool = False) -> Split:
    """Cached candidates of every recording of `spec`'s `name` split, packed into one `Split`."""
    return pack(load_sequences(name, limit, stage2, device, mode, spec, inclusive), spec)


def out_of_fold_sequences(per_network: Sequence[Callable[[], Sequence]], assign: Optional[Callable[[Sequence], np.ndarray]] = None,
                          hold_out: bool = False) -> list:
    """Each recording's candidates from a network that never trained on it. `per_network[k]()` loads every recording's
    candidates from the stage 2 of fold `k` (`step2 --fold k`); `assign`, given the first network's recordings, returns
    each one's fold (`fold_assignment`; alternate recordings when None). A recording of fold `j` takes the network that
    held fold `j` out (`--hold-out`), or else the next fold's, which trained on that fold alone.

    One network's candidates are alive at a time -- each is cut to the recordings it serves before the next loads --
    because DROW's training candidates are 1.7 GB a copy, and `pack` makes another."""
    folds, chosen, serves = len(per_network), None, None
    for k, load in enumerate(per_network):
        seqs = load()
        if chosen is None:
            chosen = [None] * len(seqs)
            fold = np.asarray(assign(seqs)) if assign else np.arange(len(seqs)) % folds
            serves = fold if hold_out else (fold + 1) % folds
        elif len(seqs) != len(chosen):
            raise ValueError(f"the fold networks' candidates cover different recordings: {len(chosen)} and {len(seqs)} of them")
        for i in np.flatnonzero(serves == k):
            chosen[i] = seqs[i]
        del seqs
    return chosen


def fold_order_problem(stored: Sequence[Dict[str, str]]) -> Optional[str]:
    """Why the stage-2 checkpoints whose stored `args` are `stored` are not folds 0..N-1 of N in that order, drawn the
    same way, or None. A checkpoint from before `--fold-by` and `--hold-out` reads as by index, on its own fold."""
    for k, args in enumerate(stored):
        if args.get("folds") != str(len(stored)) or args.get("fold") != str(k):
            return (f"--fold-stage2's checkpoint {k} was trained with --fold {args.get('fold')} --folds {args.get('folds')}, "
                    f"not --fold {k} --folds {len(stored)}: give the fold checkpoints in fold order")
    drawn = {(args.get("fold_by", "index"), args.get("hold_out", "False")) for args in stored}
    if len(drawn) > 1:
        return f"--fold-stage2's checkpoints draw their folds differently (--fold-by, --hold-out): {sorted(drawn)}"
    return None


def fold_reading(stored: Sequence[Dict[str, str]]) -> Tuple[str, bool]:
    """How the fold checkpoints drew their folds, from the first one's stored `args` (`fold_order_problem` has checked
    the rest agree): `--fold-by`, and whether each held its fold out."""
    return stored[0].get("fold_by", "index"), stored[0].get("hold_out", "False") == "True"


def out_of_fold_train(fold_stage2: Sequence[Path], limit: int, device, mode: str, spec: DatasetSpec,
                      inclusive: bool) -> Tuple[Split, str, bool]:
    """The training split as `step3a --fold-stage2` trains on it -- each recording's candidates from the one of the fold
    networks `fold_stage2`, in fold order, that never saw it -- and how their folds were drawn (`--fold-by`, held out)."""
    stored = [torch.load(p, map_location="cpu").get("args", {}) for p in fold_stage2]
    problem = fold_order_problem(stored)
    if problem:
        raise SystemExit(problem)
    by, hold_out = fold_reading(stored)
    days = training_days(spec, mode) if by == "day" else None
    seqs = out_of_fold_sequences([lambda p=p: load_sequences("train", limit, p, device, mode, spec, inclusive) for p in fold_stage2],
                                 assign=lambda seqs: fold_assignment([s.time for s in seqs], [int(s.annotated.sum()) for s in seqs],
                                                                     len(stored), by, days), hold_out=hold_out)
    return pack(seqs, spec), by, hold_out


def train_memory(args) -> None:
    if args.fold_stage2 and args.candidate_features and args.stage2 not in args.fold_stage2:
        raise SystemExit("--stage2 must be one of --fold-stage2: with --candidate-features the memory reads stage 2's decoder "
                         "features, and it has only learned those of the fold networks (the featureless default lifts this)")
    if args.inclusive and args.candidate_features:
        raise SystemExit("--inclusive reads each candidate's class where --candidate-features would read decoder features: pick one")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device, _ = detect_device()
    spec = dataset_spec(args)
    if args.inclusive:
        head = torch.load(args.stage2, map_location="cpu", weights_only=False).get("args", {}).get("head")
        if head != "multiclass":
            raise SystemExit(f"--inclusive needs a stage 2 that says every class; {args.stage2.name} has a {head} head")
        args.memory_classes = len(spec.classes)
    print(parameter_table(spec), flush=True)
    splits = {name: load_split(name, args.limit_recordings, args.stage2, device, args.frog_mode, spec, args.inclusive)
              for name in ("train", "val") if not (name == "train" and args.fold_stage2)}
    if args.fold_stage2:
        train, by, hold_out = out_of_fold_train(args.fold_stage2, args.limit_recordings, device, args.frog_mode, spec, args.inclusive)
        splits = {"train": train, **splits}
        print(f"train: out-of-fold candidates, each recording's from the one of {len(args.fold_stage2)} fold networks that "
              f"never saw it (folds by {by}{', each held out' if hold_out else ''}); val and test from {args.stage2.parent.name}", flush=True)
    if not args.candidate_features:
        splits = {name: without_features(split) for name, split in splits.items()}
        print("candidates without stage 2's decoder features: the memory reads each one's score and place alone", flush=True)
    if args.inclusive:
        splits = {name: with_class_features(split, args.memory_classes) for name, split in splits.items()}
        print(f"inclusive: every class's candidates, each one's class read beside its score and place ({', '.join(spec.classes)})", flush=True)
    for name, split in splits.items():
        print(f"{name}: {len(split.lengths)} recordings, {split.lengths.sum()} frames, {int(split.data.annotated.sum())} annotated", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = BestCheckpoint(args.out_dir / f"{args.mode}_object_memory.best.pth")
    resume_path = args.out_dir / f"{args.mode}_resume.pth"
    resumed = load_resume(resume_path, args.resume, args.frog_mode)

    model = ObjectMemory(SlotRules(capacity=args.slots, latest_value=args.latest_value, association=args.association, cell_m=args.cell_m), feature_dim=splits["train"].data.features.shape[-1],
                         rescore_gate=args.rescore_gate, rescore_limit=args.rescore_limit, room_frame=args.room_frame, coast=args.coast,
                         recurrence=args.recurrence, global_state=args.global_state, refine=args.refine,
                         iterations=args.iterations, dim=args.dim, heads=args.heads,
                         fixed_decay_s=args.fixed_decay_s, learn_value=args.learn_value, exchange=args.exchange,
                         learned_match=args.learned_match, recurrent=args.recurrent, visibility=args.visibility).to(device)
    print(f"stage 3 parameters: {sum(p.numel() for p in model.parameters()):,}"
          f"{'; slot statistics carry the free space seen past each slot' if args.visibility else ''}; rescoring "
          f"{'through a scalar gate' if args.rescore_gate else 'from a zero-initialised head'}, "
          f"{f'limited to +-{args.rescore_limit:g} logits' if args.rescore_limit else 'unlimited'}; slots in "
          f"{'room' if args.room_frame else 'sensor'} coordinates, value by "
          f"{'the latest score' if args.latest_value else 'accumulation'}{' (learned)' if args.learn_value else ''}, decay "
          # The audit of 2026-10-28 caught this sentence lying: with `mingru` there is no decay at all, learned or
          # fixed, so "learned per slot" was false in every adopted run's log. `fixed_decay_s` is now refused outside
          # `selective`, so only the selective arm can say "fixed".
          f"{('fixed at %g s' % args.fixed_decay_s) if args.fixed_decay_s else ('learned per slot' if args.recurrence == 'selective' else 'no decay term')}"
          # Which recurrence ran, because selective and minGRU have *identical* parameter counts -- selective's
          # bias-free `decay` plus its own `decay_bias` is exactly minGRU's `gate` with bias -- so the count cannot
          # tell two arms apart and a sweep's logs have to say it outright.
          f", {args.recurrence} recurrence"
          # Every arm of the sweep has to be identifiable from its own log line. This print has now hidden three of
          # them -- the recurrence, the global state and this head -- and a reader should not have to subtract
          # parameter counts to tell an arm from its control.
          f"{f', position refinement at weight {args.refine_weight:g}' if args.refine else ''}"
          f"{f', SLOT ATTENTION at {args.iterations} iterations in place of the hand-coded update and the recall' if args.iterations else ''}"
          f"{'' if args.exchange else ', no slot exchange'}{'' if args.learned_match else ', no learned matching'}"
          f"{'' if args.recurrent else ', no slot state at all'}"
          f"{', ONE GLOBAL SCENE STATE and no addressable slots' if args.global_state else ''}", flush=True)
    start = time.time()
    history, done_hours, first_stage, first_epoch = [], 0.0, 0, 0
    if resumed:
        model.load_state_dict(resumed["model"])
        best.__dict__.update(resumed["best"])
        history, done_hours, first_stage, first_epoch = resumed["history"], resumed["hours"], resumed["stage"], resumed["epoch"]
        rng_restore(resumed["rng"], rng)
        print(f"resuming {resume_path.name}: chunk stage {first_stage}, {first_epoch} epochs done, {done_hours:.2f} h already spent", flush=True)
    frames_per_epoch = int(splits["train"].lengths.sum())

    train_period = mean_frame_period(splits["train"].data.time, splits["train"].offsets, splits["train"].lengths)
    val_period = mean_frame_period(splits["val"].data.time, splits["val"].offsets, splits["val"].lengths)
    print(f"mean frame period: train {train_period * 1000:.2f} ms, val {val_period * 1000:.2f} ms", flush=True)
    for stage, chunk_s in enumerate(args.chunk_s):
        if stage < first_stage:
            continue
        length = max(2, round(chunk_s / train_period))
        streams = min(args.max_streams, max(1, args.tokens // length))
        iterations = math.ceil(frames_per_epoch / (streams * length))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        schedule, step_every_iteration = memory_schedule(optimizer, args.schedule, args.max_epochs, iterations, args.lr_factor, args.lr_patience, args.min_lr)
        stopper = EarlyStopping(args.patience, args.min_epochs, args.max_epochs)
        sampler = StreamSampler(splits["train"].lengths, streams, rng)
        slots = model.initial_state(streams, device)
        drift_carry = np.zeros(streams)
        print(f"\n== chunks of {chunk_s:g} s: {length} frames x {streams} streams, {iterations} iterations per epoch"
              + (f", odometry drift up to {args.train_drift_m_per_s:g} m/s and {args.train_heading_deg_per_s:g} deg/s"
                 if args.train_drift_m_per_s or args.train_heading_deg_per_s else ""), flush=True)
        epoch = first_epoch if stage == first_stage else 0
        if resumed and stage == first_stage:
            optimizer.load_state_dict(resumed["optimizer"])
            schedule.load_state_dict(resumed["schedule"])
            stopper.__dict__.update(resumed["stopper"])
        while True:
            t_epoch, losses, skipped, clipped = time.time(), [], 0, [0, 0]
            for _ in range(iterations):
                seq, frame, reset = sampler.next_chunk(length, args.reset_prob)
                batch = gather(splits["train"], seq, frame, device)
                if args.train_drift_m_per_s or args.train_heading_deg_per_s:
                    elapsed, drift_carry = chunk_elapsed(batch["dt"].cpu().numpy(), reset, drift_carry)
                    drift, heading = sample_drift(rng, streams, args.train_drift_m_per_s, args.train_heading_deg_per_s)
                    poses = batch["pose"].cpu().numpy()
                    for t in range(length):
                        poses[:, t] = perturb_poses(poses[:, t], elapsed[:, t], drift, heading)
                    batch["pose"] = torch.from_numpy(poses).to(device)
                reset_t = torch.from_numpy(reset).to(device)
                slots = detach(slots)
                loss = torch.zeros((), device=device)
                for t in range(length):
                    out = model.step(batch["xy"][:, t], batch["score"][:, t], batch["valid"][:, t], batch["pose"][:, t], batch["dt"][:, t], slots, reset=reset_t[:, t],
                                     cand_features=batch["features"][:, t], free_range=batch["free_range"][:, t],
                                     angles=laser_angles(device, spec))
                    slots = out.slots
                    if args.state_grad_clip:
                        slots.state.register_hook(lambda g, b=args.state_grad_clip, c=clipped: clip_state_grad(g, b, c))
                    annotated = batch["annotated"][:, t, None]
                    missed = batch["gt_valid"][:, t] & ~batch["gt_covered"][:, t]
                    # Outside a frame's camera window nobody is labelled, so nothing there is a target or a negative: the
                    # memory has read those candidates, and the loss reads the window's alone (every candidate, without one).
                    seen = batch["valid"][:, t] & in_window(batch["xy"][:, t], batch["window"][:, t])
                    loss = loss + focal_loss(out.candidate_logit, batch["target"][:, t], seen & annotated)
                    if model.refine is not None:          # the refinement head; no cost at all when it is absent
                        loss = loss + args.refine_weight * refinement_loss(
                            out.candidate_xy, batch["xy"][:, t], seen, batch["gt_xy"][:, t],
                            batch["gt_valid"][:, t], annotated, MATCH_RADIUS_M)
                    coast = coast_targets(out.slot_xy, out.coasting, batch["gt_xy"][:, t], missed, MATCH_RADIUS_M)
                    loss = loss + args.coast_weight * focal_loss(out.slot_logit, coast,
                                                                 out.coasting & annotated & in_window(out.slot_xy, batch["window"][:, t]))
                loss = loss / batch["annotated"].sum().clamp(min=1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
                value = loss.item()
                verdict = gradient_verdict(value, grad_norm, skipped)
                if verdict != "take":
                    # the epoch-level guard would fire up to `iterations` steps later, pointing at itself; report where it broke
                    where = f"chunk {chunk_s:g} s, epoch {epoch + 1}, iteration {len(losses) + 1} of {iterations}"
                    diagnosis = nan_diagnosis(model, out, value, grad_norm)
                    if verdict == "skip":
                        skipped += 1
                        print(f"  skipped a step at {where} ({skipped} of {GRAD_SKIP_LIMIT} allowed this epoch): {diagnosis}", flush=True)
                        continue
                    path = args.out_dir / f"{args.mode}_nan.pth"
                    torch.save(dict(model=model.state_dict(), chunk_s=chunk_s, epoch=epoch + 1, seq=seq, frame=frame, reset=reset, frog_mode=args.frog_mode,
                                    dataset=spec.name, beam_stride=spec.decimate,
                                    args={k: str(v) for k, v in vars(args).items()}), path)
                    raise RuntimeError(f"not finite at {where}: {diagnosis}\n  chunk and weights saved to {path}")
                optimizer.step()
                if step_every_iteration:
                    schedule.step()
                losses.append(value)
            epoch += 1
            train_s = time.time() - t_epoch
            val = evaluate(model, splits["val"], device, args.val_stride, args.max_streams,
                           evaluation_segments(splits["val"], args.val_windows, round(args.val_window_s / val_period), round(args.val_warmup_s / val_period)), spec=spec)
            first_candidate_ap = history[0]["val_ap_candidates"] if history else val["candidates"]["ap"]
            fault = training_fault(first_candidate_ap, val["candidates"]["ap"], float(np.mean(losses)))
            if fault is not None:
                raise RuntimeError(f"stopping at chunk {chunk_s:g} s epoch {epoch}: {fault}")
            if not step_every_iteration:
                schedule.step(val["memory"]["ap"])
            improved = stopper.update(val["memory"]["ap"])      # patience restarts with every chunk length
            checkpoint = dict(model=model.state_dict(), chunk_s=chunk_s, epoch=epoch, val=val, frog_mode=args.frog_mode,
                              dataset=spec.name, beam_stride=spec.decimate, args={k: str(v) for k, v in vars(args).items()})
            if improved:
                torch.save(checkpoint, args.out_dir / f"{args.mode}_object_memory.{chunk_s:g}s.best.pth")
            overall = best.offer(val["memory"]["ap"], checkpoint)   # the run's best does not
            hours = done_hours + (time.time() - start) / 3600
            row = dict(chunk_s=chunk_s, epoch=epoch, loss=float(np.mean(losses)), val_ap=val["memory"]["ap"], val_ap_candidates=val["candidates"]["ap"],
                       val_fp=val["memory"]["fp_per_frame"], val_fn=val["memory"]["fn_per_frame"], gate=model.rescore_gate.item() if model.rescore_gate is not None else float("nan"), train_s=train_s,
                       eval_s=time.time() - t_epoch - train_s, hours=hours, stage_best=improved, best=overall,
                       gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan"))
            history.append(row)
            save_resume(resume_path, frog_mode=args.frog_mode, model=model.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        stopper=stopper.state(), best=best.state(), history=history, hours=hours, stage=stage, epoch=epoch,
                        rng=rng_snapshot(rng), args={k: str(v) for k, v in vars(args).items()})
            marker = "  best" if overall else ("  stage best" if improved else "")
            clip_note = f"  clipped {clipped[0]}/{clipped[1]} frames" if args.state_grad_clip else ""
            print(f"  epoch {epoch:>3}  loss {row['loss']:.4f}  val AP {row['val_ap']:.2%} (candidates {row['val_ap_candidates']:.2%})  "
                  f"FP {row['val_fp']:.3f} FN {row['val_fn']:.3f}  gate {row['gate']:+.3f}  train {train_s:.0f} s  eval {row['eval_s']:.0f} s  "
                  f"{hours:.2f} h  GPU {row['gpu_gb']:.1f} GB{clip_note}{marker}", flush=True)
            if stopper.should_stop(epoch):
                break
        if best.saved:
            model.load_state_dict(torch.load(best.path, map_location=device)["model"])     # the next stage resumes from the run's best
    del splits["train"], splits["val"]                  # the test candidates are only needed now, and three splits at once exhaust a 16 GB host
    splits["test"] = load_split("test", args.limit_recordings, args.stage2, device, args.frog_mode, spec, args.inclusive)
    if not args.candidate_features:
        splits["test"] = without_features(splits["test"])
    if args.inclusive:
        splits["test"] = with_class_features(splits["test"], args.memory_classes)
    print(f"test: {len(splits['test'].lengths)} recordings, {splits['test'].lengths.sum()} frames, "
          f"{int(splits['test'].data.annotated.sum())} annotated", flush=True)
    results = dict(history=history, test={}, memory_ms_per_frame=memory_ms_per_frame(model, splits["test"], device))
    print(f"\nstage 3 alone, one stream: {results['memory_ms_per_frame']:.2f} ms per frame", flush=True)
    for stride in args.test_strides:
        results["test"][f"stride_{stride}"] = evaluate(model, splits["test"], device, stride, args.max_streams, evaluation_segments(splits["test"], 0, 0, 0),
                                                       extra_radii=EXTRA_TEST_RADII_M, spec=spec)
        r = results["test"][f"stride_{stride}"]
        c, m = r["candidates"], r["memory"]
        print(f"\ntest, every {stride} annotated frame: candidates AP {c['ap']:.2%} (0.3 m {c['ap_0.3m']:.2%}) P {c['precision']:.1%} R {c['recall']:.1%} "
              f"FP {c['fp_per_frame']:.3f} FN {c['fn_per_frame']:.3f}"
              f"  |  memory AP {m['ap']:.2%} (0.3 m {m['ap_0.3m']:.2%}) P {m['precision']:.1%} R {m['recall']:.1%} "
              f"FP {m['fp_per_frame']:.3f} FN {m['fn_per_frame']:.3f}  exchange rate {m['exchange_rate']:.2f}"
              f"\n  memory at its own threshold {m['own_threshold']:.3f}: R {m['own_recall']:.1%} FP {m['own_fp_per_frame']:.3f} FN {m['own_fn_per_frame']:.3f}"
              f"  |  rescoring shift person {m['rescore_shift_person']:+.3f} other {m['rescore_shift_other']:+.3f} logits"
              f"  |  coasting {m['coast_per_frame']:.3f} per frame, precision {m['coast_precision']:.1%}", flush=True)
    (args.out_dir / f"{args.mode}_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out_dir / f'{args.mode}_results.json'}", flush=True)


# ---------------------------------------------------------------- phase A: stages 1-2 on clips

@dataclass
class FrameSplit:
    """Every frame of a split end to end: ranges `[F, N]`, pose `[F, 3]`, the first frame of its recording `[F]`, and the
    annotated frames with their people as (range, bearing) and as detection-frame xy, plus whatever else that frame
    annotates that is not a person."""
    scans: np.ndarray
    poses: np.ndarray
    start: np.ndarray
    annotated: np.ndarray
    people_polar: List[np.ndarray]
    people_xy: List[np.ndarray]
    #: Per annotated frame, the annotated objects of every class **but** the person class, as (range, bearing), one
    #: array per `spec.other_detections` entry in that order: kept apart because each class has its own label radius,
    #: for the ignore mask and for a head that scores them. An empty tuple on a one-class dataset, so the training
    #: loop indexes it without asking which dataset it is on.
    other_by_class: List[Tuple[np.ndarray, ...]]
    time: np.ndarray
    #: Per annotated frame, the labels the dataset keeps but the laser does not see -- JRDB's visibility rule drops them
    #: as ground truth (`det_hidden`) -- for `step2 --ignore-unseen-m`; None where the dataset has no such labels.
    unseen: Optional[List[np.ndarray]] = None
    #: Per annotated frame, the axis of the camera's window in the sensor frame -- Sixth-Sense's `window` view, whose
    #: labels exist inside it alone -- so stage 2 is scored on its detections there (`calibration_frames`), as the memory
    #: is (`in_window`); None on every other dataset.
    window: Optional[np.ndarray] = None


def _kept(items, keep: np.ndarray):
    """`items` where `keep` is set, or None for a split that carries none: an optional per-annotation list or array, subset."""
    if items is None:
        return None
    return items[keep] if isinstance(items, np.ndarray) else [q for q, k in zip(items, keep) if k]


def load_frames(name: str, mode: str = DEFAULT_MODE, spec: DatasetSpec = FROG) -> FrameSplit:
    """Every recording of `spec`'s `name` split, packed end to end.

    Both the partition and the dataset are arguments because both used to be literals here, which quietly made
    every run an `official` FROG run whatever the caller intended. FROG `official` stays the default so every
    number measured before the flags existed is reproduced by the default command.
    """
    return frames_from_dataset(spec.load(name, None, mode), spec)


def frames_from_dataset(ds, spec: DatasetSpec = FROG) -> FrameSplit:
    """Pack every recording of `ds` end to end, annotations placed on their own scans through `idet2iscan`."""
    scans, poses, start, annotated, polar, by_class, times = [], [], [], [], [], [], []
    unseen = [] if hasattr(ds, "det_hidden") else None
    windows, window = getattr(ds, "windows", None), []
    offset = 0
    for s in range(len(ds.scans)):
        n = len(ds.scans[s])
        scans.append(spec.thin(np.asarray(ds.scans[s], np.float32)))
        times.append(np.asarray(ds.scan_time[s], np.float64))
        poses.append(np.asarray(ds.odoms[s]["xya"], np.float32))
        start.append(np.full(n, offset))
        for d in range(len(ds.det_id[s])):
            annotated.append(offset + int(ds.idet2iscan[s][d]))
            polar.append(spec.real_people(ds.det_wp[s][d]))
            by_class.append(tuple(spec.real_people(getattr(ds, name)[s][d]) for name in spec.other_detections))
            if unseen is not None:
                unseen.append(spec.real_people(ds.det_hidden[s][d]))
            if windows is not None:
                window.append(windows[s][int(ds.idet2iscan[s][d])])
        offset += n
    xy = [np.array([project_cartesian_from_polar(r, phi) for r, phi in p], dtype=np.float64).reshape(-1, 2) for p in polar]
    return FrameSplit(np.concatenate(scans), np.concatenate(poses), np.concatenate(start), np.array(annotated), polar, xy,
                      by_class, time=np.concatenate(times), unseen=unseen,
                      window=None if windows is None else np.asarray(window, np.float32))


@dataclass
class JointState:
    """What the whole detector carries between frames: stage 3's slots and the slots' last person logits; stage 2 carries nothing."""
    slots: Slots
    slot_logit: torch.Tensor


@dataclass
class JointOutput:
    """One frame of the whole detector: stage 2's per-beam logits `[B, N]` and votes, the decoded candidates `[B, P]` with their pooled
    features, the memory prior drawn into stage 2 `[B, 2, S]`, and stage 3's output."""
    logit: torch.Tensor
    votes: torch.Tensor
    cand_xy: torch.Tensor
    cand_score: torch.Tensor
    cand_valid: torch.Tensor
    cand_features: torch.Tensor
    prior: torch.Tensor
    memory: MemoryOutput


NO_PEOPLE = np.zeros((0, 2), np.float32)
PRIOR_MODES = ("slots", "oracle", "zero")       # what stage 2 is fed back: the memory's own, ground truth, or nothing


def oracle_prior(people: Sequence[np.ndarray], angles: torch.Tensor, sectors: int, device) -> torch.Tensor:
    """The prior a perfect memory would draw, `[B, 2, S]`: every annotated person marked in its sector at full value and full
    person probability, which bounds what any feedback design could buy.

    A frame with no annotation draws nothing rather than carrying the last one forward: stale positions would stop this being an
    upper bound, and it costs nothing here, because the oracle holds no state and every frame that is scored is annotated.
    """
    width = max((len(p) for p in people), default=0)
    xy = torch.zeros(len(people), max(width, 1), 2, device=device)
    alive = torch.zeros(len(people), max(width, 1), dtype=torch.bool, device=device)
    for b, p in enumerate(people):
        if len(p):
            xy[b, :len(p)] = torch.as_tensor(np.asarray(p, np.float32), device=device)
            alive[b, :len(p)] = True
    ones = torch.ones(xy.shape[:2], device=device)
    return render_prior(xy, ones, ones, alive, angles, sectors)


def joint_step(net: CalibrationNetwork, memory: ObjectMemory, ranges: torch.Tensor, pose: torch.Tensor, dt: torch.Tensor,
               state: Optional[JointState], prior: Optional[torch.Tensor] = None) -> Tuple[JointOutput, JointState]:
    """One frame `[B, N]` of the whole detector for streams that start together (`state` None starts all of them from empty memory):
    the slots' predicted positions drawn into stage 2's bottleneck, stage 2, candidates decoded by `decode_frame` and their
    features pooled from stage 2's decoder -- the path by which stage 3's loss reaches stage 2 -- and stage 3.

    `prior` `[B, 2, N/8]` replaces what the slots would have drawn and skips drawing it, which is how the oracle prior is fed in."""
    b, n = ranges.shape
    device = ranges.device
    sectors = n // 8
    if state is None:
        slots = memory.initial_state(b, device)
        if prior is None:
            prior = torch.zeros(b, 2, sectors, device=device)
    else:
        slots = state.slots
        if prior is None:
            predicted = world_to_sensor(slots.position + slots.velocity * dt[:, None, None], pose)
            prior = render_prior(predicted, slots.value, torch.sigmoid(state.slot_logit), slots.alive, net.angles, sectors)
    logit, votes, features = net(ranges, prior)
    angles = net.angles.cpu().numpy()
    prob, scans = torch.sigmoid(net.person_logit(logit)).detach().cpu().numpy(), ranges.cpu().numpy()
    votes_np = beam_frame_votes(votes.detach().cpu().numpy(), angles, net.vote_frame)
    xy, score = np.zeros((b, TOP_P, 2), np.float32), np.zeros((b, TOP_P), np.float32)
    valid, weights = np.zeros((b, TOP_P), bool), np.zeros((b, TOP_P, n), np.float32)
    for i in range(b):
        candidates, w = decode_candidates(scans[i], angles, prob[i], votes_np[i], TOP_P, net.max_range_m)
        k = len(candidates)
        xy[i, :k], score[i, :k], valid[i, :k], weights[i, :k] = candidates[:, 1:], candidates[:, 0], True, w
    cand_xy, cand_score, cand_valid = (torch.from_numpy(a).to(device) for a in (xy, score, valid))
    cand_features = torch.einsum("bpn,bcn->bpc", torch.from_numpy(weights).to(device), features)
    out = memory.step(cand_xy, cand_score, cand_valid, pose, dt, slots, cand_features=cand_features,
                      free_range=free_range_profile(ranges, sectors, net.max_range_m), angles=net.angles)
    return JointOutput(logit, votes, cand_xy, cand_score, cand_valid, cand_features, prior, out), JointState(out.slots, out.slot_logit)


@torch.no_grad()
def evaluate_calibration(net: CalibrationNetwork, split: FrameSplit, positions: np.ndarray, device, batch: int) -> Dict[str, float]:
    """AP and operating point of the network on annotated frames `positions` of `split`."""
    return score_detections(calibration_frames(net, split, positions, device, batch))


@torch.no_grad()
def calibration_frames(net: CalibrationNetwork, split: FrameSplit, positions: np.ndarray, device,
                       batch: int, settings: DecodeSettings = DecodeSettings()) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The `(scores, xy, people)` triples `evaluate_calibration` scores, kept so one pass can be scored twice --
    once whole and once inside a range limit (`restricted_columns`) -- without running the network again. `settings` is
    the decode a stamped checkpoint carries; training's own passes keep the default."""
    net.eval()
    angles = net.angles.cpu().numpy()
    frames = []
    for chunk in np.array_split(positions, math.ceil(len(positions) / batch)):
        logit, votes, _ = net(*network_inputs(net, split, split.annotated[chunk], device))
        prob = torch.sigmoid(net.person_logit(logit)).cpu().numpy()
        probs = None if settings.is_default else class_probabilities(net.head_kind, net.class_norm, logit).cpu().numpy()
        votes = beam_frame_votes(votes.cpu().numpy(), angles, net.vote_frame)
        for j, a in enumerate(chunk):
            scan, p = voting_beams(split.scans[split.annotated[a]], prob[j], net.max_range_m)
            dets = person_detections(scan, angles, p, votes[j], net.max_range_m, None if probs is None else probs[j], settings)
            if split.window is not None:
                dets = dets[in_window(torch.from_numpy(dets[:, 1:3]), torch.tensor(float(split.window[a]))).numpy()]
            frames.append((dets[:, 0], dets[:, 1:], split.people_xy[a]))
    net.train()
    return frames


def select_test_weights(net: CalibrationNetwork, best: BestCheckpoint, select: str, last: Dict[str, object], device) -> None:
    """Put into `net` the weights the test scores: the run's best on val, or with `select` "last" (DR-SPAAM's protocol, `TODO.md`
    DR-SPAAM's schedule) the weights training ended on, saved first as `step2_calibration.last.pth` beside the best so the probe can score
    both. `last` is the rest of that checkpoint: its epoch and args."""
    if select == "last":
        torch.save(dict(model=net.state_dict(), **last), best.path.with_name("step2_calibration.last.pth"))
    elif best.saved:
        net.load_state_dict(torch.load(best.path, map_location=device)["model"])
    else:
        print("no validation score was ever defined, so no checkpoint was selected: testing the last weights", flush=True)


def train_calibration(args) -> None:
    spec = dataset_spec(args)
    # Refused before anything loads: a scan that is not a full circle has no seam to wrap, and the batch stream runs
    # the single-frame decoder twice, which a temporal stage 2's clips do not fit.
    if args.circular and spec.fov_deg < 359.0:
        raise SystemExit(f"--circular reads a full-circle scan as a circle; {spec.name}'s covers {spec.fov_deg:g} deg")
    if args.batch_attention and args.temporal_span_s:
        raise SystemExit("--batch-attention with --temporal-span-s: the batch stream is built for a single-frame stage 2")
    if args.temporal_span_s and args.paste:
        raise SystemExit("--temporal-span-s with --paste: a pasted object is not re-projected into a clip's past frames yet")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device, _ = detect_device()
    print(parameter_table(spec, args.max_range_m), flush=True)
    splits = {name: load_frames(name, args.frog_mode, spec) for name in SPLITS}
    if args.folds:
        days = training_days(spec, args.frog_mode) if args.fold_by == "day" else None
        splits["train"] = fold_recordings(splits["train"], args.fold, args.folds, args.fold_by, args.hold_out, days)
        print(f"train: {'every fold but' if args.hold_out else 'fold'} {args.fold} of {args.folds}, folds drawn by {args.fold_by}; "
              "val and test whole", flush=True)
    if args.annotation_pattern == "drow":
        splits["train"] = drow_annotation_pattern(splits["train"])
        print("train annotations thinned to DROW's pattern: bursts of 20 at every 5th scan, one per 400 scans", flush=True)
    for name, split in splits.items():
        print(f"{name}: {len(split.scans)} frames, {len(split.annotated)} annotated", flush=True)
        note = unlearnable_labels(split.people_polar, args.max_range_m)
        if note:
            print(note, flush=True)
    angles = spec.angles()
    args.label_radius = default_radii(spec, args.label_radius)
    radii = class_radii(spec, args.label_radius)
    print("label radius " + ", ".join(f"{name} {radii[class_id]} m" for name, class_id in zip(spec.classes, spec.class_ids, strict=True)), flush=True)
    # A temporal stage 2 reads clips, and every augmentation has to draw once per clip and move its past frames with it:
    # the mirror and the roll do (`mirror_past_poses`, `roll_past_poses`) and the transplant re-projects its background
    # (`reproject_background`); the room and the context window do not yet, so they are refused rather than drawn per frame.
    if args.temporal_span_s and args.enclose:
        raise SystemExit("--temporal-span-s with --enclose: the room is not re-projected into a clip's past frames yet; use --transplant")
    if args.temporal_span_s and args.context_dropout:
        raise SystemExit("--temporal-span-s with --context-dropout: the kept window is not carried into a clip's past frames yet")
    args.temporal_lags = temporal_lags(args.temporal_span_s, args.temporal_taps, spec.rate_hz)
    if args.temporal_lags:
        print(f"temporal stage 2: lags {args.temporal_lags} frames, {args.temporal_span_s} s at {spec.rate_hz} Hz", flush=True)
    stored_args = {k: str(v) for k, v in vars(args).items()}
    # The head's width is the dataset's rather than a flag of its own, and it is stored so the checkpoint rebuilds
    # the head it was trained as -- a multi-class checkpoint reopened as binary would score the wrong column.
    stored_args["classes"] = str(head_class_count(args.head, spec))
    net = CalibrationNetwork(torch.from_numpy(angles), dropout=args.dropout, **network_shape(stored_args)).to(device)
    if args.init:
        load_calibration_weights(net, torch.load(args.init, map_location=device)["model"])
        print(f"starting from {args.init}", flush=True)
    print(f"stages 1-2 parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
    # BatchFormer's stream, training only: optimised with the network, saved in the resume file, never in a checkpoint.
    mix = BatchAttention(net.context.out_channels).to(device) if args.batch_attention else None
    trained = list(net.parameters()) + ([] if mix is None else list(mix.parameters()))
    # Li2Former's adaptive focusing on the vote term, the paper's version; its moving average is carried and resumed.
    focus = AdaptiveFocus() if args.afm else None
    if mix is not None:
        print(f"--batch-attention: {sum(p.numel() for p in mix.parameters()):,} parameters in training only, "
              "the decoder and head run on the plain and the batch-attended bottleneck", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = BestCheckpoint(args.out_dir / "step2_calibration.best.pth")
    periodic = PeriodicCheckpoint(args.out_dir, "step2_calibration", args.checkpoint_every)
    resume_path = args.out_dir / "step2_resume.pth"
    resumed = load_resume(resume_path, args.resume, args.frog_mode)

    if args.ignore_unseen_m and splits["train"].unseen is None:
        raise SystemExit(f"--ignore-unseen-m needs a dataset that keeps the labels its laser does not see (JRDB's det_hidden), not {spec.name}")
    train_split, val_split = splits["train"], splits["val"]
    donors = transplant_donors(train_split) if args.transplant else None
    if args.transplant:
        if not len(donors):
            raise SystemExit("--transplant: no training scan can lend its background -- none is annotated, empty and enclosed")
        print(f"--transplant: {len(donors)} enclosed empty training scans lend their backgrounds", flush=True)
    sources = paste_sources(train_split, angles, [radii[c] for c in spec.class_ids], net.max_range_m) if args.paste else None
    if args.paste:
        if not sources:
            raise SystemExit(f"--paste: no training object within {PASTE_SOURCE_M:g} m has a return to lend")
        lent = np.bincount([s.kind for s in sources], minlength=len(spec.classes))
        print(f"--paste: {len(sources)} training objects within {PASTE_SOURCE_M:g} m lend themselves ("
              + ", ".join(f"{name} {n}" for name, n in zip(spec.classes, lent)) + ")", flush=True)
    iterations = math.ceil(len(train_split.annotated) / args.batch)
    eval_every = max(1, round(args.eval_every * iterations))
    # The near range's data-starvation control: scans holding a person within --near-m drawn --near-oversample times as often.
    draw_weights = near_weights(train_split.people_polar, args.near_m, args.near_oversample) if args.near_oversample != 1.0 else None
    if draw_weights is not None:
        print(f"--near-oversample: {int((draw_weights > 1).sum())} of {len(draw_weights)} training scans hold a person within "
              f"{args.near_m:g} m and are drawn {args.near_oversample:g} times as often", flush=True)
    val_positions = np.unique(np.linspace(0, len(val_split.annotated) - 1, min(args.val_frames, len(val_split.annotated))).astype(int))
    optimizer = torch.optim.AdamW(trained, lr=args.lr, weight_decay=args.weight_decay)
    if args.schedule == "plateau":
        schedule = plateau_schedule(optimizer, args.lr_factor, args.lr_patience, args.min_lr)
    elif args.schedule == "exponential":
        schedule = exponential_schedule(optimizer, args.min_lr, int(args.max_epochs * iterations))
    else:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.max_epochs * iterations))
    stopper = EarlyStopping(args.patience, args.min_epochs, args.max_epochs)
    start, step, history, losses, done = time.time(), 0, [], [], False
    done_hours = 0.0
    if resumed:
        if mix is not None:
            mix.load_state_dict(resumed["batch_attention"])
        if focus is not None:
            focus.load_state(resumed["afm"])
        net.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        schedule.load_state_dict(resumed["schedule"])
        stopper.__dict__.update(resumed["stopper"])
        best.__dict__.update(resumed["best"])
        periodic.__dict__.update(resumed["periodic"])
        history, step, done_hours = resumed["history"], resumed["step"], resumed["hours"]
        rng_restore(resumed["rng"], rng)
        print(f"resuming {resume_path.name}: {step} iterations done, {done_hours:.2f} h already spent", flush=True)
    t_block = time.time()
    while not done:
        for chunk in np.array_split(epoch_order(rng, len(train_split.annotated), draw_weights), iterations):
            frames = train_split.annotated[chunk]
            ranges = frame_batch(train_split, frames, device)
            scans, people = [train_split.scans[f] for f in frames], [train_split.people_polar[c] for c in chunk]
            by_class = [train_split.other_by_class[c] for c in chunk]
            # A temporal stage 2's clips: each frame's past scans `[L, N]` and their poses seen from it `[B, L, 3]`,
            # moved below by every augmentation the current scan gets.
            past = past_rel = None
            if net.temporal_lags:
                back = past_frames(train_split, frames, net.temporal_lags)
                past, past_rel = [train_split.scans[b] for b in back], relative_poses(train_split.poses, frames, back)
            if args.ignore_unseen_m:
                # Carried as one more object class through the mirror, the roll, the context window and the room,
                # which move or drop them with the scan, and split off again before the targets.
                by_class = [o + (train_split.unseen[c],) for o, c in zip(by_class, chunk, strict=True)]
            if args.paste:
                # First, so the mirror, the roll and the walls treat each pasted object as any labelled one.
                lend = rng.random(len(frames)) < args.paste
                laid = [paste(s, g, o, angles, sources, rng, net.max_range_m) if w else (s, g, o)
                        for s, g, o, w in zip(scans, people, by_class, lend, strict=True)]
                scans, people, by_class = [t[0] for t in laid], [t[1] for t in laid], [t[2] for t in laid]
                ranges = torch.from_numpy(np.stack(scans).astype(np.float32)).to(device)
            if args.mirror:
                flip = rng.random(len(frames)) < MIRROR_PROBABILITY
                ranges = mirror_scans(ranges, flip)
                scans = [np.ascontiguousarray(s[::-1]) if m else s for s, m in zip(scans, flip, strict=True)]
                people = [mirror_people(g, angles) if m else g for g, m in zip(people, flip, strict=True)]
                # The objects mirror with the scan for the same reason the people do: the mask is built from
                # bearings, so an unmirrored object silences the beams on the wrong side of the robot.
                by_class = [tuple(mirror_people(q, angles) if m else q for q in t)
                            for t, m in zip(by_class, flip, strict=True)]
                if past is not None:
                    past = [np.ascontiguousarray(p[:, ::-1]) if m else p for p, m in zip(past, flip, strict=True)]
                    past_rel = np.where(flip[:, None, None], mirror_past_poses(past_rel), past_rel)
            if args.roll_deg:
                # After the mirror, beside it: the sensor turned rather than reflected. Off, it draws nothing.
                limit = max(1, round(np.radians(args.roll_deg) / float(angles[1] - angles[0])))
                shifts = np.where(rng.random(len(frames)) < ROLL_PROBABILITY, rng.integers(-limit, limit + 1, len(frames)), 0)
                turned = [roll_scan(s, g, o, angles, int(k), net.max_range_m, spec.fov_deg >= 359.0) if k else (s, g, o)
                          for s, g, o, k in zip(scans, people, by_class, shifts, strict=True)]
                scans, people, by_class = [t[0] for t in turned], [t[1] for t in turned], [t[2] for t in turned]
                ranges = torch.from_numpy(np.stack(scans).astype(np.float32)).to(device)
                if past is not None:
                    full_circle, none = spec.fov_deg >= 359.0, np.zeros((0, 2))
                    past = [np.stack([roll_scan(q, none, (), angles, int(k), net.max_range_m, full_circle)[0] for q in p]) if k else p
                            for p, k in zip(past, shifts, strict=True)]
                    past_rel = roll_past_poses(past_rel, shifts * float(angles[1] - angles[0]))
            if args.context_dropout:
                windows = context_windows(len(angles), len(frames), args.context_dropout, rng)
                cut = [keep_window(s, g, o, angles, w, net.max_range_m) if w else (s, g, o)
                       for s, g, o, w in zip(scans, people, by_class, windows, strict=True)]
                scans, people, by_class = [c[0] for c in cut], [c[1] for c in cut], [c[2] for c in cut]
                ranges = torch.from_numpy(np.stack(scans).astype(np.float32)).to(device)
            if args.enclose:
                # After the mirror, so the room is drawn around the people where this scan has them.
                walled = rng.random(len(frames)) < args.enclose
                scans = [enclose(s, g, o, angles, rng, args.enclose_shape) if w else s
                         for s, g, o, w in zip(scans, people, by_class, walled, strict=True)]
                ranges = torch.from_numpy(np.stack(scans).astype(np.float32)).to(device)
            if args.transplant:
                # After the room, as its alternative: a real enclosed background where the room draws a rectangle.
                lent = rng.random(len(frames)) < args.transplant
                # The donor drawn first and its margin second, as `transplant` always drew them, so a single-frame run
                # draws exactly what it drew before this was split in two.
                backgrounds = [transplant_background(g, o, angles, train_split.scans[rng.choice(donors)], rng) if w else None
                               for g, o, w in zip(people, by_class, lent, strict=True)]
                scans = [s if b is None else np.minimum(np.asarray(s, np.float64), b).astype(np.asarray(s).dtype)
                         for s, b in zip(scans, backgrounds, strict=True)]
                ranges = torch.from_numpy(np.stack(scans).astype(np.float32)).to(device)
                if past is not None:
                    # The same wall, where each past frame stood: re-projected through its pose, so it stays still in the room.
                    past = [p if b is None else np.stack([np.minimum(q, reproject_background(b, angles, rel, net.max_range_m)).astype(q.dtype)
                                                          for q, rel in zip(p, r, strict=True)])
                            for p, b, r in zip(past, backgrounds, past_rel, strict=True)]
            unseen = None
            if args.ignore_unseen_m:
                unseen, by_class = [o[-1] for o in by_class], [o[:-1] for o in by_class]
            mixed = None
            if past is None and mix is not None:
                (logit, votes, _), mixed = net.two_streams(ranges, mix)
            elif past is None:
                logit, votes, _ = net(ranges)
            else:
                logit, votes, _ = net(ranges, past_ranges=torch.from_numpy(np.stack(past).astype(np.float32)).to(device),
                                      past_poses=torch.from_numpy(past_rel.astype(np.float32)).to(device))
            targets = [make_targets(anchor_ranges(s, net.max_range_m), angles,
                                    class_annotations(spec, g, o, net.head_kind),
                                    vote_collect_radius=radii, nearest=args.label_assign == "nearest",
                                    frame=net.vote_frame) for s, g, o in zip(scans, people, by_class, strict=True)]
            # The label ids `make_targets` works in become the head's columns. A binary head only ever reads
            # `labels > 0`, which the mapping preserves, so its loss is the one every number on file carries.
            labels = torch.from_numpy(np.stack([class_columns(t[0], spec.class_ids) for t in targets])).to(device)
            vote_targets = torch.from_numpy(np.stack([t[1] for t in targets])).to(device)
            # The soft Gaussian beam target. The same geometry and the same radius as `make_targets`, so the positive beams are
            # identical and only their *values* change -- hard 1 to a metric Gaussian. The vote target is untouched.
            soft = None if not args.label_sigma_m else torch.from_numpy(np.stack([
                beam_heatmap(anchor_ranges(s, net.max_range_m), angles, {3: [tuple(p) for p in g]},
                             sigma_m=args.label_sigma_m, vote_collect_radius=radii)
                for s, g in zip(scans, people, strict=True)])).to(device)
            # The ignore region: the beams a wheelchair or a walker covers leave the classification term, since
            # a person in a wheelchair is a person and teaching that return as background is a contradictory
            # target on the one shape the network exists to recognise. Each class's disk is its own radius.
            ignore = None if not args.ignore_other_classes else torch.from_numpy(np.stack([
                np.logical_or.reduce([ignore_beams(s, angles, objects, radii[class_id], net.max_range_m, positives=t[0] > 0)
                                      for class_id, objects in zip(spec.class_ids[1:], q, strict=True)]
                                     + [np.zeros(len(s), bool)])
                for s, q, t in zip(scans, by_class, targets, strict=True)])).to(device)
            if unseen is not None:
                ring = torch.from_numpy(np.stack([ignore_near_labels(anchor_ranges(s, net.max_range_m), angles, g, u, args.ignore_unseen_m, t[0] > 0)
                                                  for s, g, u, t in zip(scans, people, unseen, targets, strict=True)])).to(device)
                ignore = ring if ignore is None else ignore | ring
            if mixed is not None:
                # BatchFormer's way: the attended stream's outputs beside the plain ones, against the same targets twice.
                logit, votes = torch.cat([logit, mixed[0]]), torch.cat([votes, mixed[1]])
                labels, vote_targets = torch.cat([labels, labels]), torch.cat([vote_targets, vote_targets])
                soft = None if soft is None else torch.cat([soft, soft])
                ignore = None if ignore is None else torch.cat([ignore, ignore])
            loss, _, _ = compute_loss(logit.reshape(-1, net.class_columns), votes.reshape(-1, 2), labels.reshape(-1),
                                      vote_targets.reshape(-1, 2),
                                      soft_labels=None if soft is None else soft.reshape(-1),
                                      ignore=None if ignore is None else ignore.reshape(-1),
                                      class_norm=net.class_norm, focus=focus)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, GRAD_CLIP)
            optimizer.step()
            if args.schedule != "plateau":
                schedule.step()
            losses.append(loss.item())
            step += 1
            if step % eval_every:
                continue
            epoch, train_s = step / iterations, time.time() - t_block
            val = evaluate_calibration(net, val_split, val_positions, device, args.eval_batch)
            improved = stopper.update(val["ap"])
            if args.schedule == "plateau":
                schedule.step(val["ap"])
            checkpoint = dict(model=net.state_dict(), epoch=epoch, val=val, frog_mode=args.frog_mode,
                              dataset=spec.name, beam_stride=spec.decimate,
                              args=stored_args)
            best.offer(val["ap"], checkpoint)
            periodic.offer(epoch, checkpoint)
            hours = done_hours + (time.time() - start) / 3600
            row = dict(epoch=epoch, loss=float(np.mean(losses)), val_ap=val["ap"], val_fp=val["fp_per_frame"], val_fn=val["fn_per_frame"], lr=optimizer.param_groups[0]["lr"], train_s=train_s,
                       eval_s=time.time() - t_block - train_s, hours=hours, best=improved,
                       gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan"))
            history.append(row)
            save_resume(resume_path, frog_mode=args.frog_mode, model=net.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                        stopper=stopper.state(), best=best.state(), periodic=periodic.state(), history=history, hours=hours,
                        step=step, rng=rng_snapshot(rng), args=stored_args, batch_attention=None if mix is None else mix.state_dict(),
                        afm=None if focus is None else focus.state())
            print(f"  epoch {epoch:6.2f}  loss {row['loss']:.4f}  val AP {row['val_ap']:.2%}  FP {row['val_fp']:.3f} FN {row['val_fn']:.3f}  lr {row['lr']:.1e}  "
                  f"train {train_s:.0f} s  eval {row['eval_s']:.0f} s  {hours:.2f} h  GPU {row['gpu_gb']:.1f} GB{'  best' if improved else ''}", flush=True)
            losses, t_block = [], time.time()
            if stopper.should_stop(epoch):
                done = True
                break

    select_test_weights(net, best, args.select, dict(epoch=step / iterations, args=stored_args), device)
    test = splits["test"]
    positions = np.arange(0, len(test.annotated), args.test_stride)
    played = calibration_frames(net, test, positions, device, args.eval_batch)
    results = dict(history=history, test=score_detections(played))
    r = results["test"]
    print(f"\ntest (every {args.test_stride} annotated frame): AP {r['ap']:.2%}  FP {r['fp_per_frame']:.3f}  FN {r['fn_per_frame']:.3f}", flush=True)
    # Item 82's column for stage 2: the same pass read inside a tighter radius, which is the only footing a run
    # trained at one range limit can be compared with a run trained at another on.
    if args.eval_max_range_m:
        results.update(restricted_columns({"stage2": played}, args.eval_max_range_m))
    (args.out_dir / "step2_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out_dir / 'step2_results.json'}", flush=True)


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs; the request ends with the process and changes no power setting."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


# ---------------------------------------------------------------- phase C: the whole detector, with feedback

def recording_bounds(start: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """First frame and length of each recording, from every frame's recording-start index."""
    offsets = np.unique(start)
    return offsets, np.diff(np.append(offsets, len(start)))


def joint_frame_loss(joint: JointOutput, scans: np.ndarray, angles: np.ndarray, people_polar: Sequence[Optional[np.ndarray]],
                     people_xy: Sequence[Optional[np.ndarray]], vote_frame: str = "beam", *,
                     vote_collect_radius: float, nearest: bool, sigma_m: float) -> torch.Tensor:
    """One frame's loss for `B` streams: stage 2's DROW head loss on its per-beam logits and votes, plus stage 3's focal losses on the
    rescored candidates and on coasting slots near people no candidate covers. A stream whose frame is not annotated (None) adds nothing.

    The three target arguments have **no defaults on purpose**. They decide which person a beam inside two radii belongs
    to, how wide that radius is, and whether the per-beam label is hard or a metric Gaussian -- which is to say they
    decide the objective, and the weights being fine-tuned already minimised one particular choice of it. They come from
    `stage2_training(checkpoint["args"])`, never from a step-3b flag, because they are stage-2 arguments. A default here
    would silently reinstate `make_targets`' bare behaviour, which is exactly the divergence this signature exists to
    prevent.
    """
    device = joint.logit.device
    loss = torch.zeros((), device=device)
    for i, (polar, xy) in enumerate(zip(people_polar, people_xy)):
        if polar is None:
            continue
        gt_per_class = {3: [tuple(p) for p in polar]}
        labels, vote_targets = make_targets(scans[i], angles, gt_per_class, vote_collect_radius=vote_collect_radius,
                                            nearest=nearest, frame=vote_frame)
        # The same construction as `train_calibration`'s: same geometry, same radius, so only the positive beams'
        # *values* differ between the hard label and the Gaussian, and the vote target is untouched either way.
        soft = None if not sigma_m else torch.from_numpy(
            beam_heatmap(scans[i], angles, gt_per_class, sigma_m=sigma_m, vote_collect_radius=vote_collect_radius)
        ).to(device).reshape(-1)
        stage2, _, _ = compute_loss(joint.logit[i].reshape(-1, 1), joint.votes[i], torch.from_numpy(labels).to(device),
                                    torch.from_numpy(vote_targets).to(device), soft_labels=soft)
        target, covered = candidate_targets(joint.cand_xy[i].detach().cpu().numpy(), joint.cand_valid[i].cpu().numpy(), xy, MATCH_RADIUS_M)
        stage3 = focal_loss(joint.memory.candidate_logit[i], torch.from_numpy(target).to(device), joint.cand_valid[i])
        g = max(len(xy), 1)
        gt, missed = torch.zeros(1, g, 2, device=device), torch.zeros(1, g, dtype=torch.bool, device=device)
        gt[0, :len(xy)] = torch.from_numpy(np.asarray(xy, np.float32).reshape(-1, 2)).to(device)
        missed[0, :len(xy)] = torch.from_numpy(~covered).to(device)
        coast = coast_targets(joint.memory.slot_xy[i:i + 1], joint.memory.coasting[i:i + 1], gt, missed, MATCH_RADIUS_M)[0]
        loss = loss + stage2 + stage3 + focal_loss(joint.memory.slot_logit[i], coast, joint.memory.coasting[i])
    return loss


def detach_joint(state: JointState) -> JointState:
    return JointState(detach(state.slots), state.slot_logit.detach())


@torch.no_grad()
def evaluate_joint(net: CalibrationNetwork, memory: ObjectMemory, split: FrameSplit, segments: List[Tuple[int, int, int, int]], stride: int,
                   device, streams: int, prior_mode: str = "slots", spec: DatasetSpec = FROG) -> Dict[str, Dict[str, float]]:
    """Play each segment (recording, first frame, frames, warm-up) through the whole detector from empty memory, `streams` at a time,
    and score every `stride`-th annotated frame after its warm-up: stage 2's candidates alone (the memory's feedback already in them),
    and the candidates rescored plus coasting slots.

    `prior_mode` picks what stage 2 is fed back: `slots` is the memory's own, `oracle` a ground-truth one (the ceiling on feedback), and
    `zero` nothing at all. Scoring one trained network at `zero` against the mode it was trained with is what measures the feedback
    path's contribution, without a second training run that could compensate for the missing channels."""
    if prior_mode not in PRIOR_MODES:
        raise ValueError(f"unknown prior_mode {prior_mode!r}; expected one of {', '.join(PRIOR_MODES)}")
    net.eval(), memory.eval()
    offsets, lengths = recording_bounds(split.start)
    periods = frame_periods(split.time, offsets, lengths, spec.dt_average_frames)
    people_at = {int(f): i for i, f in enumerate(split.annotated)}
    raw, full = [], []
    segments = sorted(segments, key=lambda seg: -seg[2])
    for group in [segments[i:i + streams] for i in range(0, len(segments), streams)]:
        length = max(seg[2] for seg in group)
        frame = np.array([[offsets[s] + first + min(t, frames - 1) for t in range(length)] for s, first, frames, _ in group])
        chosen = np.zeros(frame.shape, dtype=bool)
        for b, (s, first, frames, warmup) in enumerate(group):
            scored = [t for t in range(warmup, frames) if int(offsets[s] + first + t) in people_at]
            chosen[b, scored[::stride]] = True
        state = None
        for t in range(length):
            f = frame[:, t]
            dt = periods[f]
            if prior_mode == "oracle":
                prior = oracle_prior([split.people_xy[people_at[int(x)]] if int(x) in people_at else NO_PEOPLE for x in f],
                                     net.angles, split.scans.shape[-1] // 8, device)
            else:
                prior = torch.zeros(len(f), 2, split.scans.shape[-1] // 8, device=device) if prior_mode == "zero" else None
            joint, state = joint_step(net, memory, torch.from_numpy(split.scans[f]).to(device), torch.from_numpy(split.poses[f]).to(device),
                                      torch.from_numpy(dt.astype(np.float32)).to(device), state, prior=prior)
            rows = np.nonzero(chosen[:, t])[0]
            if not len(rows):
                continue
            cand_p, slot_p = torch.sigmoid(joint.memory.candidate_logit)[rows].cpu().numpy(), torch.sigmoid(joint.memory.slot_logit)[rows].cpu().numpy()
            valid, xy, score = joint.cand_valid[rows].cpu().numpy(), joint.cand_xy[rows].cpu().numpy(), joint.cand_score[rows].cpu().numpy()
            coasting, slot_xy = joint.memory.coasting[rows].cpu().numpy(), joint.memory.slot_xy[rows].cpu().numpy()
            for j, b in enumerate(rows):
                gt = split.people_xy[people_at[int(f[b])]]
                report = coasting[j] & (slot_p[j] >= MIN_REPORTED_SCORE)
                raw.append((score[j][valid[j]], xy[j][valid[j]], gt))
                full.append((np.concatenate([cand_p[j][valid[j]], slot_p[j][report]]), np.concatenate([xy[j][valid[j]], slot_xy[j][report]]), gt))
    net.train(), memory.train()
    base, new = score_detections(raw), score_detections(full)
    new["exchange_rate"] = exchange_rate(base["fp_per_frame"], base["fn_per_frame"], new["fp_per_frame"], new["fn_per_frame"])
    return dict(candidates=base, memory=new)


def train_joint(args) -> None:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device, _ = detect_device()
    spec = dataset_spec(args)
    print(parameter_table(spec), flush=True)
    splits = {name: first_recordings(load_frames(name, args.frog_mode, spec), args.limit_recordings) for name in SPLITS}
    angles = spec.angles()
    stage2 = torch.load(args.stage2, map_location="cpu")
    # What those weights were trained against. The targets below and the dropout here both come from the checkpoint,
    # not from this step's flags, so fine-tuning minimises the objective stage 2 already minimised.
    trained = stage2_training(stage2.get("args", {}))
    targets = {k: v for k, v in trained.items() if k != "dropout"}
    if network_shape(stage2.get("args", {}))["temporal_lags"]:
        raise SystemExit("step3b fine-tunes stage 2 one frame at a time beside the memory; a temporal stage 2 "
                         f"(temporal_lags {network_shape(stage2.get('args', {}))['temporal_lags']}) is not supported there")
    net = calibration_network(stage2, angles, prior_channels=args.prior_channels, dropout=trained["dropout"]).to(device)
    beam_target = "hard label" if not targets["sigma_m"] else f"Gaussian {targets['sigma_m']} m"
    assignment = "nearest" if targets["nearest"] else "last-listed"
    print(f"stage 2's own objective, restored for fine-tuning: {beam_target}, {assignment} assignment, "
          f"{targets['vote_collect_radius']} m collect radius, dropout {trained['dropout']}", flush=True)
    memory = object_memory(torch.load(args.memory, map_location=device, weights_only=False), net.head.in_channels, rescore=args.rescore).to(device)
    mode = "oracle" if args.oracle_prior else "slots"
    route = "on" if args.rescore else "off, so the prior is the memory's only route to the loss"
    print(f"stage 2 feedback channels: {args.prior_channels}"
          f"{' (drawn from ground truth)' if args.oracle_prior else ''}; rescoring correction: {route}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = BestCheckpoint(args.out_dir / "step3b_joint.best.pth")

    train = splits["train"]
    offsets, lengths = recording_bounds(train.start)
    people_at = {int(f): i for i, f in enumerate(train.annotated)}
    periods = frame_periods(train.time, offsets, lengths, spec.dt_average_frames)
    length = max(2, round(args.chunk_s / mean_frame_period(train.time, offsets, lengths)))
    iterations = math.ceil(len(train.scans) / length)
    eval_every = max(1, round(args.eval_every * iterations))
    val = splits["val"]
    val_offsets, val_lengths = recording_bounds(val.start)
    val_period = mean_frame_period(val.time, val_offsets, val_lengths)
    val_segments = evaluation_segments(SimpleNamespace(lengths=val_lengths), args.val_windows, round(args.val_window_s / val_period), round(args.val_warmup_s / val_period))
    parameters = list(net.parameters()) + list(memory.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.max_epochs * iterations))
    stopper = EarlyStopping(args.patience, args.min_epochs, args.max_epochs)
    sampler = StreamSampler(lengths, 1, rng)
    print(f"joint: {length} frames per chunk, {iterations} chunks per epoch, evaluating every {eval_every}", flush=True)
    state, start, step, history, losses, t_block = None, time.time(), 0, [], [], time.time()
    resume_path = args.out_dir / "step3b_resume.pth"
    resumed = load_resume(resume_path, args.resume, args.frog_mode)
    done_hours = 0.0
    if resumed:
        net.load_state_dict(resumed["net"]), memory.load_state_dict(resumed["memory"])
        optimizer.load_state_dict(resumed["optimizer"])
        schedule.load_state_dict(resumed["schedule"])
        stopper.__dict__.update(resumed["stopper"])
        best.__dict__.update(resumed["best"])
        history, step, done_hours = resumed["history"], resumed["step"], resumed["hours"]
        rng_restore(resumed["rng"], rng)
        print(f"resuming {resume_path.name}: {step} chunks done, {done_hours:.2f} h already spent", flush=True)
    while True:
        seq, frame, reset = sampler.next_chunk(length, args.reset_prob)
        state = None if state is None else detach_joint(state)
        loss, annotated = torch.zeros((), device=device), 0
        for t in range(length):
            if reset[0, t]:
                state = None
            f = int(offsets[seq[0, t]] + frame[0, t])
            dt = float(periods[f])
            i = people_at.get(f)
            prior = oracle_prior([train.people_xy[i] if i is not None else NO_PEOPLE], net.angles,
                                 train.scans.shape[-1] // 8, device) if args.oracle_prior else None
            joint, state = joint_step(net, memory, torch.from_numpy(train.scans[f][None]).to(device), torch.from_numpy(train.poses[f][None]).to(device),
                                      torch.tensor([dt], dtype=torch.float32, device=device), state, prior=prior)
            if i is not None:
                loss = loss + joint_frame_loss(joint, anchor_ranges(train.scans[f][None], net.max_range_m), angles, [train.people_polar[i]],
                                       [train.people_xy[i]], net.vote_frame, **targets)
                annotated += 1
        if annotated:
            optimizer.zero_grad(set_to_none=True)
            (loss / annotated).backward()
            torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP)
            optimizer.step()
            losses.append(loss.item() / annotated)
        schedule.step()
        step += 1
        if step % eval_every:
            continue
        epoch, train_s = step / iterations, time.time() - t_block
        result = evaluate_joint(net, memory, val, val_segments, args.val_stride, device, args.val_windows, mode)
        stopper.update(result["memory"]["ap"])          # called for its side effect: it records the bar and the misses
        overall = best.offer(result["memory"]["ap"], dict(net=net.state_dict(), memory=memory.state_dict(), epoch=epoch, val=result,
                                                          frog_mode=args.frog_mode, dataset=spec.name, beam_stride=spec.decimate,
                                                          args={k: str(v) for k, v in vars(args).items()}))
        hours = (time.time() - start) / 3600
        row = dict(epoch=epoch, loss=float(np.mean(losses)) if losses else float("nan"), val_ap=result["memory"]["ap"], val_ap_candidates=result["candidates"]["ap"],
                   val_fp=result["memory"]["fp_per_frame"], val_fn=result["memory"]["fn_per_frame"], train_s=train_s, eval_s=time.time() - t_block - train_s,
                   hours=hours, best=overall, gpu_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan"))
        history.append(row)
        print(f"  epoch {epoch:6.3f}  loss {row['loss']:.4f}  val AP {row['val_ap']:.2%} (stage 2 with feedback {row['val_ap_candidates']:.2%})  "
              f"FP {row['val_fp']:.3f} FN {row['val_fn']:.3f}  train {train_s:.0f} s  eval {row['eval_s']:.0f} s  {hours:.2f} h  GPU {row['gpu_gb']:.1f} GB"
              f"{'  best' if overall else ''}", flush=True)
        losses, t_block = [], time.time()
        if stopper.should_stop(epoch):
            break

    if best.saved:
        checkpoint = torch.load(best.path, map_location=device)
        net.load_state_dict(checkpoint["net"])
        memory.load_state_dict(checkpoint["memory"])
    else:
        print("no validation score was ever defined, so no checkpoint was selected: testing the last weights", flush=True)
    test = splits["test"]
    segments = evaluation_segments(SimpleNamespace(lengths=recording_bounds(test.start)[1]), 0, 0, 0)
    result = evaluate_joint(net, memory, test, segments, 1, device, args.val_windows, mode)
    # the same trained network with the feedback channels fed nothing: the difference is what the prior actually contributes
    silent = evaluate_joint(net, memory, test, segments, 1, device, args.val_windows, "zero") if args.prior_channels else result
    contribution = 100 * (result["candidates"]["ap"] - silent["candidates"]["ap"])
    print(f"\nfeedback contribution: stage 2 AP {result['candidates']['ap']:.2%} with the {mode} prior against "
          f"{silent['candidates']['ap']:.2%} with it silenced -- {contribution:+.2f} pp", flush=True)
    print(f"\ntest, every annotated frame: stage 2 with feedback AP {result['candidates']['ap']:.2%} P {result['candidates']['precision']:.1%} "
          f"R {result['candidates']['recall']:.1%} FP {result['candidates']['fp_per_frame']:.3f} FN {result['candidates']['fn_per_frame']:.3f}"
          f"  |  whole detector AP {result['memory']['ap']:.2%} P {result['memory']['precision']:.1%} R {result['memory']['recall']:.1%} "
          f"FP {result['memory']['fp_per_frame']:.3f} FN {result['memory']['fn_per_frame']:.3f}  exchange rate {result['memory']['exchange_rate']:.2f}", flush=True)
    (args.out_dir / "step3b_results.json").write_text(json.dumps(dict(history=history, test=result, test_prior_silenced=silent,
                                                                      prior_mode=mode, prior_channels=args.prior_channels,
                                                                      rescore=args.rescore), indent=1), encoding="utf-8")
    print(f"wrote {args.out_dir / 'step3b_results.json'}", flush=True)


def drow_annotation_pattern(split: FrameSplit) -> FrameSplit:
    """`split`'s annotations thinned to DROW's pattern (`memory/dataset-properties.md`): within each recording, bursts of
    `DROW_BURST_FRAMES` annotated frames at every `DROW_ANNOTATION_STRIDE`-th scan, one burst per `DROW_BURST_PERIOD` scans.
    Every scan stays, so only the supervision changes; on FROG, where every scan is annotated, that leaves 5% of them."""
    position = split.annotated - split.start[split.annotated]
    keep = (position % DROW_BURST_PERIOD < DROW_BURST_FRAMES * DROW_ANNOTATION_STRIDE) & (position % DROW_ANNOTATION_STRIDE == 0)
    return FrameSplit(split.scans, split.poses, split.start, split.annotated[keep],
                      [q for q, k in zip(split.people_polar, keep) if k], [q for q, k in zip(split.people_xy, keep) if k],
                      [q for q, k in zip(split.other_by_class, keep) if k], time=split.time, unseen=_kept(split.unseen, keep),
                      window=_kept(split.window, keep))


def first_recordings(split: FrameSplit, n: int) -> FrameSplit:
    """The first `n` recordings of a split with their annotations, for smoke runs; the whole split when `n` is 0 or covers it."""
    offsets, _ = recording_bounds(split.start)
    if not n or n >= len(offsets):
        return split
    end = int(offsets[n])
    keep = split.annotated < end
    return FrameSplit(split.scans[:end], split.poses[:end], split.start[:end], split.annotated[keep],
                      [q for q, k in zip(split.people_polar, keep) if k], [q for q, k in zip(split.people_xy, keep) if k],
                      [q for q, k in zip(split.other_by_class, keep) if k], time=split.time[:end], unseen=_kept(split.unseen, keep),
                      window=_kept(split.window, keep))


#: What `step2 --fold-by` draws folds over: each recording alone, alternating (as JRDB's first folds were); a physical
#: recording -- consecutive recordings less than FROG's `RECORDING_GAP_S` apart, so FROG's 54 training sequences are its
#: two recordings; or a calendar day, read from DROW's file names, whose staged scenarios were recorded minutes apart.
FOLD_BY = ("index", "recording", "day")


def fold_groups(times: Sequence[np.ndarray], by: str, days: Optional[Sequence[str]] = None) -> np.ndarray:
    """Each recording's group under `--fold-by`, from its frame times (and its date, `days`, for "day"); groups are
    numbered in time order. A clock that restarts -- JRDB's and DROW's count from each recording's first scan -- starts
    a new physical recording."""
    if by == "index":
        return np.arange(len(times))
    if by == "day":
        if days is None or len(days) != len(times):
            raise ValueError(f"--fold-by day needs one date per recording: {len(times)} recordings, {0 if days is None else len(days)} dates")
        return np.unique(np.asarray(days), return_inverse=True)[1]
    if by == "recording":
        groups = [0]
        for previous, current in zip(times[:-1], times[1:]):
            groups.append(groups[-1] + int(not 0.0 <= float(current[0]) - float(previous[-1]) <= FROG_Dataset.RECORDING_GAP_S))
        return np.array(groups)
    raise ValueError(f"--fold-by {by!r}: expected one of {', '.join(FOLD_BY)}")


def assign_folds(groups: np.ndarray, folds: int, by: str, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Each recording's fold: alternating recordings by index; otherwise whole groups balanced by `weights`, each
    recording's annotated frames -- the heaviest group first, each into the lightest fold. Balanced in files instead,
    DROW's short staged day would have been a fold of its own with 11% of the labelled people (owner, 2026-11-18)."""
    groups = np.asarray(groups)
    if by == "index":
        return groups % folds
    if weights is None:
        raise ValueError(f"--fold-by {by} balances whole groups by their annotated frames: pass each recording's count")
    load, fold_of_group = np.zeros(folds), np.zeros(groups.max() + 1, int)
    totals = np.bincount(groups, weights=np.asarray(weights, float))
    for g in sorted(range(len(totals)), key=lambda g: (-totals[g], g)):
        fold_of_group[g] = int(np.argmin(load))
        load[fold_of_group[g]] += totals[g]
    if len(np.unique(fold_of_group)) < folds:
        raise ValueError(f"{len(totals)} groups by {by} cannot fill {folds} folds")
    return fold_of_group[groups]


def fold_assignment(times: Sequence[np.ndarray], annotated: Sequence[int], folds: int, by: str,
                    days: Optional[Sequence[str]] = None) -> np.ndarray:
    """Each recording's fold, from what step 2 and step 3 both hold of it: its frame times, its count of annotated
    frames, and DROW's file dates."""
    return assign_folds(fold_groups(times, by, days), folds, by, weights=np.asarray(annotated, float))


def training_days(spec: DatasetSpec, mode: str) -> List[str]:
    """The date in each training recording's file name, in the loader's order: DROW's alone carry one."""
    if spec.name != "drow":
        raise ValueError(f"--fold-by day reads each recording's date from its file name, which only DROW's carry, not {spec.name}'s")
    names = partition_files(signature(DROW_Dataset).parameters["datapath"].default, "train", source_partition(mode))
    return [re.search(r"\d{4}-\d{2}-\d{2}", Path(name).name).group(0) for name in names]


def fold_recordings(split: FrameSplit, fold: int, folds: int, by: str = "index", hold_out: bool = False,
                    days: Optional[Sequence[str]] = None) -> FrameSplit:
    """One fold's training recordings for `step2 --fold`, with their annotations, re-indexed end to end: the recordings
    `fold_assignment` puts in fold `fold`, or with `hold_out` every other fold's -- the assignment `out_of_fold_sequences`
    reads back."""
    if folds < 2 or not 0 <= fold < folds:
        raise ValueError(f"--fold {fold} --folds {folds}: needs at least two folds and 0 <= fold < folds")
    offsets, lengths = recording_bounds(split.start)
    annotated = np.bincount(np.searchsorted(offsets, split.annotated, side="right") - 1, minlength=len(offsets))
    assignment = fold_assignment([split.time[o:o + n] for o, n in zip(offsets, lengths)], annotated, folds, by, days)
    frames = np.zeros(len(split.start), bool)
    for i in np.flatnonzero(assignment != fold if hold_out else assignment == fold):
        frames[offsets[i]:offsets[i] + lengths[i]] = True
    new_index = np.cumsum(frames) - 1
    keep = frames[split.annotated]
    return FrameSplit(split.scans[frames], split.poses[frames], new_index[split.start[frames]], new_index[split.annotated[keep]],
                      [q for q, k in zip(split.people_polar, keep) if k], [q for q, k in zip(split.people_xy, keep) if k],
                      [q for q, k in zip(split.other_by_class, keep) if k], time=split.time[frames], unseen=_kept(split.unseen, keep),
                      window=_kept(split.window, keep))


# ---------------------------------------------------------------- step 4: ablations that need no training

def replay_sort(split: Split, min_hits: int, match_radius: float = MATCH_RADIUS_M, identities_out: Optional[list] = None,
                index_out: Optional[list] = None) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """SORT (`tracking.SortTracker`, as `tracker_sweep.py` runs it) over every frame of every recording's cached candidates, with
    ego-motion from the poses; its reported tracks on the annotated frames, as (scores, xy, annotated people). With
    `identities_out` and `index_out`, each such frame's track ids, `recording:id`, and its packed frame index beside it."""
    d = split.data
    frames = []
    for r, (offset, n) in enumerate(zip(split.offsets, split.lengths)):
        tracker = SortTracker(match_radius=match_radius, min_hits=min_hits, max_age=1)
        previous = None
        for f in range(int(offset), int(offset + n)):
            x, y, theta = (float(v) for v in d.pose[f])
            if previous is None:
                dtheta, dxy = 0.0, (0.0, 0.0)
            else:
                dtheta, dxy = theta - previous[2], odom_xya_delta_to_tracker_frame(x - previous[0], y - previous[1], theta)
            previous = (x, y, theta)
            valid = d.valid[f]
            tracks = tracker.step([(float(sc), float(px), float(py)) for sc, (px, py) in zip(d.score[f][valid], d.xy[f][valid])], dtheta, dxy)
            if d.annotated[f]:
                reported = np.array(tracks, dtype=np.float64).reshape(-1, 3)
                frames.append((reported[:, 0], reported[:, 1:], d.gt_xy[f][d.gt_valid[f]]))
                if identities_out is not None:
                    identities_out.append([f"sort{r}:{i}" for i in tracker.reported_ids])
                if index_out is not None:
                    index_out.append(f)
    return frames


def partition_note(stage2: dict, memory: dict, scored_on: str) -> dict:
    """Which partition each half was trained on, which is being scored, and whether those disagree.

    A checkpoint written before `frog_mode` existed says nothing, and the only thing it can be is `official`.
    `cross_partition` is true when the scoring partition differs from either half's, and also when the two
    halves disagree with *each other* -- that second case is not an experiment, it is a mix-up, and it earns
    the same loud note.
    """
    trained = [str(half.get("frog_mode") or "official") for half in (stage2, memory)]
    return dict(scored_on=scored_on, trained_on=trained,
                cross_partition=any(mode != scored_on for mode in trained) or trained[0] != trained[1])


def split_for_memory(name: str, limit: int, stage2: Path, device, memory_checkpoint: dict) -> Tuple[Split, DatasetSpec]:
    """Split `name`'s candidates the way the stage-3 checkpoint was trained on them: its dataset and partition (stored in
    the checkpoint), every class's candidates if it is inclusive, and no decoder features unless it read them; with the
    dataset's spec. A reader that loaded the default instead would score a DROW or JRDB memory on FROG without a word."""
    stored = memory_checkpoint.get("args", {})
    spec = DATASETS[memory_checkpoint.get("dataset", stored.get("dataset", DEFAULT_DATASET))].decimated(
        int(memory_checkpoint.get("beam_stride", stored.get("beam_stride", 1))))
    mode = memory_checkpoint.get("frog_mode", stored.get("frog_mode", DEFAULT_MODE))
    split = load_split(name, limit, stage2, device, mode, spec, is_inclusive(stored))
    if not reads_candidate_features(stored):
        split = without_features(split)
    if is_inclusive(stored):
        split = with_class_features(split, int(stored["memory_classes"]))
    return split, spec


def score_checkpoint(args) -> None:
    """Score a trained detector on a partition it was not trained on. No training of any kind.

    Every number this project has for its own detector came from the training script's own test pass, which
    scores the partition that run trained on -- so a `balanced` model and an `official` model could only be
    compared across different frames. `balanced`'s test contains `official`'s whole (40,022 frames, verified),
    so the comparison on identical frames was available and simply unreachable.

    It runs the **same `evaluate`** the training path runs, deliberately: a second implementation of the metric
    would give a number incomparable with the frozen 86.29%, which is the only reason to compute this one. The
    stride defaults to 5 for the same reason -- that is what the frozen figure was measured at.

    Without `--memory` it scores stage 2 alone (`score_stage2`), which is how a train-split AP is set beside a
    test AP of the same weights.
    """
    if (args.no_odometry or args.eval_drift_m_per_s or args.eval_heading_deg_per_s) and args.memory is None:
        raise SystemExit("--no-odometry and the drift flags need --memory: stage 2 alone reads no pose")
    device, _ = detect_device()
    stage2_checkpoint = torch.load(args.stage2, map_location="cpu")
    if args.memory is None:
        score_stage2(args, stage2_checkpoint, device)
        return
    memory_checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    note = partition_note(stage2_checkpoint, memory_checkpoint, args.frog_mode)
    spec = dataset_spec(args)
    print(parameter_table(spec), flush=True)
    print(f"scoring on {spec.name} {args.frog_mode if spec.name == 'frog' else ''} {args.split}; checkpoints trained on "
          f"{' and '.join(note['trained_on'])}", flush=True)
    if note["cross_partition"]:
        print("  ** CROSS-PARTITION SCORE: these frames are not the ones these weights were trained against.", flush=True)
        print("  Deliberate here, and the reason this mode exists -- but never quote it beside a", flush=True)
        print("  same-partition number without saying so (AGENTS.md rule 3).", flush=True)

    stored = memory_checkpoint.get("args", {})
    split = load_split(args.split, args.limit_recordings, args.stage2, device, args.frog_mode, spec, is_inclusive(stored))
    if args.no_odometry:
        split = without_odometry(split)
        print("  poses zeroed (--no-odometry): the memory is scored as if the robot never moved", flush=True)
    print(f"{args.split}: {len(split.lengths)} recordings, {split.lengths.sum()} frames, "
          f"{int(split.data.annotated.sum())} annotated", flush=True)
    if not reads_candidate_features(stored):
        split = without_features(split)
        print("  candidates without decoder features, as this memory was trained", flush=True)
    if is_inclusive(stored):
        split = with_class_features(split, int(stored["memory_classes"]))
        print("  every class's candidates, each one's class read beside its score and place, as this memory was trained", flush=True)
    model = object_memory(memory_checkpoint, split.data.features.shape[-1]).to(device)
    results = dict(partitions=note, odometry=not args.no_odometry, test={},
                   drift_m_per_s=args.eval_drift_m_per_s, heading_deg_per_s=args.eval_heading_deg_per_s)
    if args.eval_drift_m_per_s or args.eval_heading_deg_per_s:
        print(f"  odometry drifting at {args.eval_drift_m_per_s:g} m/s and {args.eval_heading_deg_per_s:g} deg/s", flush=True)
    for stride in args.test_strides:
        # Item 82's columns come off this same replay: `frames_out` hands back the frames it scored, so the
        # restricted reading costs no second pass and -- more to the point -- cannot be a second pass, since
        # restricting the candidates before the memory sees them would change the run rather than its score.
        played = {} if args.eval_max_range_m or args.eval_range_edges else None
        results["test"][f"stride_{stride}"] = evaluate(model, split, device, stride, args.max_streams,
                                                       evaluation_segments(split, 0, 0, 0),
                                                       extra_radii=EXTRA_TEST_RADII_M, frames_out=played, spec=spec,
                                                       drift_m_per_s=args.eval_drift_m_per_s,
                                                       heading_deg_per_s=args.eval_heading_deg_per_s)
        c, m = (results["test"][f"stride_{stride}"][k] for k in ("candidates", "memory"))
        print(f"{args.split}, every {stride} annotated frame: "
              f"candidates AP {c['ap']:.2%} (0.3 m {c['ap_0.3m']:.2%}) P {c['precision']:.1%} "
              f"R {c['recall']:.1%} FP {c['fp_per_frame']:.3f} FN {c['fn_per_frame']:.3f}", flush=True)
        print(f"  memory AP {m['ap']:.2%} (0.3 m {m['ap_0.3m']:.2%}) P {m['precision']:.1%} "
              f"R {m['recall']:.1%} FP {m['fp_per_frame']:.3f} FN {m['fn_per_frame']:.3f}  "
              f"exchange rate {m['exchange_rate']:.2f}", flush=True)
        if args.eval_max_range_m:
            results["test"][f"stride_{stride}"].update(restricted_columns(played, args.eval_max_range_m))
        if args.eval_range_edges:
            results["test"][f"stride_{stride}"]["by_range"] = band_columns(
                {side: played[side] for side in ("candidates", "memory")}, args.eval_range_edges)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


def score_stage2(args, checkpoint: dict, device) -> None:
    """Stage 2 alone on `args.split`, through `calibration_frames` and `score_detections` -- the pass `train_calibration`
    scores its own test split with, so a train or val AP here is comparable with the test AP that run reported."""
    spec = dataset_spec(args)
    refuse_open_circle(checkpoint, spec)
    print(parameter_table(spec), flush=True)
    net = calibration_network(checkpoint, spec.angles()).to(device)
    settings = decode_settings(checkpoint.get("args", {}))
    split = first_recordings(load_frames(args.split, args.frog_mode, spec), args.limit_recordings)
    print(f"stage 2 alone, {args.stage2}: {spec.name} {args.split}, {len(split.annotated)} annotated frames"
          f"{'' if settings.is_default else ', decoded as stamped: ' + settings.tag}", flush=True)
    results = dict(stage2=str(args.stage2), dataset=spec.name, split=args.split, decode=settings.tag, strides={})
    for stride in args.test_strides:
        played = calibration_frames(net, split, np.arange(0, len(split.annotated), stride), device, args.eval_batch,
                                    settings=settings)
        r = results["strides"][f"stride_{stride}"] = score_detections(played)
        print(f"{args.split}, every {stride} annotated frame: AP {r['ap']:.2%}  P {r['precision']:.1%}  R {r['recall']:.1%}  "
              f"FP {r['fp_per_frame']:.3f}  FN {r['fn_per_frame']:.3f}", flush=True)
        if args.eval_max_range_m:
            r.update(restricted_columns({"stage2": played}, args.eval_max_range_m))
        if args.eval_range_edges:
            r["by_range"] = band_columns({"stage2": played}, args.eval_range_edges)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


def run_ablations(args) -> None:
    device, _ = detect_device()
    spec = dataset_spec(args)
    print(parameter_table(spec), flush=True)
    angles = spec.angles()
    results = dict(sort={}, memory_slots={}, joint_slots={})
    candidates = load_split("test", args.limit_recordings, args.stage2, device, args.frog_mode, spec)
    raw = score_detections([(d_s[v], d_xy[v], gt[gv]) for d_s, d_xy, v, gt, gv, a in
                            zip(candidates.data.score, candidates.data.xy, candidates.data.valid, candidates.data.gt_xy, candidates.data.gt_valid, candidates.data.annotated) if a])
    results["candidates"] = raw
    print(f"stage 2 candidates alone: AP {raw['ap']:.2%}  P {raw['precision']:.1%}  R {raw['recall']:.1%}  FP {raw['fp_per_frame']:.3f}  FN {raw['fn_per_frame']:.3f}", flush=True)
    for min_hits in (1, 3, 5):
        r = score_detections(replay_sort(candidates, min_hits))
        r["exchange_rate"] = exchange_rate(raw["fp_per_frame"], raw["fn_per_frame"], r["fp_per_frame"], r["fn_per_frame"])
        results["sort"][min_hits] = r
        print(f"SORT min_hits {min_hits}: AP {r['ap']:.2%}  P {r['precision']:.1%}  R {r['recall']:.1%}  FP {r['fp_per_frame']:.3f}  FN {r['fn_per_frame']:.3f}  "
              f"exchange rate {r['exchange_rate']:.2f}", flush=True)

    whole = evaluation_segments(candidates, 0, 0, 0)
    memory_checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    joint_state = torch.load(args.joint, map_location=device)
    test = first_recordings(load_frames("test", args.frog_mode, spec), args.limit_recordings)
    test_segments = evaluation_segments(SimpleNamespace(lengths=recording_bounds(test.start)[1]), 0, 0, 0)
    for slots in args.slots:
        memory = object_memory(memory_checkpoint, candidates.data.features.shape[-1], capacity=slots).to(device)
        r = evaluate(memory, candidates, device, 1, args.streams, whole, spec=spec)["memory"]
        results["memory_slots"][slots] = r
        print(f"stage 3 on stage 2's candidates, {slots} slots: AP {r['ap']:.2%}  P {r['precision']:.1%}  R {r['recall']:.1%}  "
              f"FP {r['fp_per_frame']:.3f}  FN {r['fn_per_frame']:.3f}", flush=True)
        net = calibration_network(dict(model=joint_state["net"], args=joint_state.get("args", {})), angles, prior_channels=PRIOR_CHANNELS).to(device)
        memory.load_state_dict(joint_state["memory"])       # the joint run's own memory, same shape as step3a's
        r = evaluate_joint(net, memory, test, test_segments, 1, device, args.streams)["memory"]
        results["joint_slots"][slots] = r
        print(f"whole detector with feedback, {slots} slots: AP {r['ap']:.2%}  P {r['precision']:.1%}  R {r['recall']:.1%}  "
              f"FP {r['fp_per_frame']:.3f}  FN {r['fn_per_frame']:.3f}", flush=True)
    (args.out_dir / "step4_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"wrote {args.out_dir / 'step4_results.json'}", flush=True)


#: Which function runs each step. A table rather than an inline dict in `main`, so the wiring is readable and
#: a test can assert it.
STEPS = {"step2": train_calibration, "step3b": train_joint, "step4": run_ablations, "score": score_checkpoint}


def build_parser() -> argparse.ArgumentParser:
    """Every step's command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("step1", "step2", "step3a", "step3b"):
        p = sub.add_parser(name)
        # Which FROG partition to train on. `official` is the default because every number this project has
        # measured is an `official` number, and the flag's absence is what made that true by accident rather
        # than by choice: `load_frames` used to name the partition in its own body. `balanced` is the only
        # partition with person-free frames in train and val, and its val holds recordings `official` trains
        # on, so it is never mixed with an `official` run -- `evaluate.py` enforces that from the checkpoints.
        p.add_argument("--frog-mode", choices=PARTITIONS, default="official",
                       help="the partition to train on -- FROG's official, transferred or balanced, DROW's official, "
                            "geometry-balanced, geometry-shifted or balanced; stored in the checkpoint, which is how evaluate.py "
                            "knows which partition to score on and refuses to mix two in one pass")
        p.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET,
                       help="which recording source to train on; stored in the checkpoint beside the partition, "
                            "and `frog` by default so every command predating this flag is unchanged")
        p.add_argument("--beam-stride", type=int, default=1,
                       help="keep every Nth beam, so FROG's 0.25 deg grid can be read at DROW's 0.5 deg without "
                            "resampling either; 2 halves 720 beams to 360 and the sector profile to 45")
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--weight-decay", type=float, default=1e-2)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out-dir", type=Path, default=_HERE.parent / "checkpoints_three_horizon")
        p.add_argument("--resume", action="store_true", help="continue from this run's saved state in --out-dir, written after every "
                                                             "evaluation; a crash then costs the time since it, not the whole run")
    for step1 in (sub.choices["step1"], sub.choices["step3a"]):
        step1.add_argument("--chunk-s", type=float, nargs="+", default=[10.0], help="chunk-length curriculum, seconds. Default is the adopted single 10 s stage: the 1 s warm-up tied and cost 24%% of training time, and it carried two of the sweep's five out-of-memory failures through its 26-stream configuration. `--chunk-s 1 10` restores the curriculum")
        step1.add_argument("--max-epochs", type=float, default=100, help="per chunk length; patience usually ends a stage first")
        step1.add_argument("--patience", type=int, default=8, help="evaluations without a new best val AP")
        step1.add_argument("--min-epochs", type=float, default=5, help="per chunk length")
        step1.add_argument("--reset-prob", type=float, default=0.2, help="chance a chunk starts from empty memory")
        step1.add_argument("--slots", type=int, default=256)
        step1.add_argument("--tokens", type=int, default=1048, help="streams x frames per iteration; ~3-4 GB of GPU memory at 256 slots")
        step1.add_argument("--max-streams", type=int, default=32)
        step1.add_argument("--val-stride", type=int, default=10, help="score every Nth annotated frame of each val window")
        step1.add_argument("--val-windows", type=int, default=64, help="evenly spaced val windows per evaluation, streamed in parallel")
        step1.add_argument("--val-window-s", type=float, default=60.0, help="scored length of each val window")
        step1.add_argument("--val-warmup-s", type=float, default=30.0, help="memory warm-up before each val window is scored")
        step1.add_argument("--limit-recordings", type=int, default=0, help="use only the first N recordings of each split (smoke runs)")
        step1.add_argument("--schedule", choices=("cosine", "plateau"), default="cosine",
                           help="cosine spans --max-epochs per chunk length, so it hardly decays in the epochs a stage runs; plateau cuts "
                                "the rate when val AP stalls, as step 2 does")
        step1.add_argument("--lr-factor", type=float, default=0.3, help="plateau only: how much to cut the rate by")
        step1.add_argument("--lr-patience", type=int, default=2, help="plateau only: evaluations without improvement before a cut")
        step1.add_argument("--min-lr", type=float, default=1e-5, help="plateau only: rate floor")
        step1.add_argument("--test-strides", type=int, nargs="+", default=list(TEST_STRIDES),
                           help="score every Nth annotated test frame, once per value; a screening run can pass 5 alone and skip the "
                                "second full pass")
        step1.add_argument("--coast-weight", type=float, default=1.0,
                           help="weight of the coasting loss against the candidate loss; the coasting head holds a live slot on 95.5%% of the "
                                "people stage 3 fails to report, yet ranks them too low to report")
        step1.add_argument("--state-grad-clip", type=float, default=0.0,
                           help="bound each frame's gradient at the carried slot state; 0 disables, and it stays off by default "
                                "because turning it on would change the gradient estimator of every arm already measured. Needed "
                                "only when --iterations > 1, whose residual update compounds 2.1x per frame and overflows float32 "
                                "about 60 frames into a chunk")
        step1.add_argument("--train-drift-m-per-s", type=float, default=0.0,
                           help="train with odometry that drifts, at a rate drawn per stream from [0, this] and redrawn each chunk; "
                                "the room frame's advantage inverts around 0.02 m/s, and real wheel odometry reaches it")
        step1.add_argument("--train-heading-deg-per-s", type=float, default=0.0,
                           help="the heading half of that drift, degrees per second")
        step1.add_argument("--visibility", action="store_true",
                           help="give the slot statistics the free space the laser saw past each slot, so the coasting head can tell an "
                                "occluded person from a phantom")
        step1.add_argument("--recurrent", action=argparse.BooleanOptionalAction, default=True,
                           help="carry a learned state per slot; --no-recurrent leaves the rescoring head a candidate and the statistics of "
                                "the slot matched to it, which tests whether this is a learned memory or a tracker with a scorer")
        step1.add_argument("--exchange", action=argparse.BooleanOptionalAction, default=False,
                           help="self-attention between slots; --no-exchange removes it, which is the design's only O(K^2) term")
        step1.add_argument("--learned-match", action=argparse.BooleanOptionalAction, default=False,
                           help="cross-attention from slots to candidates; --no-learned-match leaves each slot the candidate its hand-coded "
                                "association matched. Both flags off together is a per-slot recurrent memory, the baseline "
                                "a reviewer would ask for")
        step1.add_argument("--room-frame", action=argparse.BooleanOptionalAction, default=True,
                           help="keep slots in room coordinates, so a static object keeps zero velocity; --no-room-frame keeps them in "
                                "the sensor frame, the ablation of the design's central claim")
        step1.add_argument("--latest-value", action="store_true",
                           help="hold a slot by the latest candidate score instead of its accumulated value")
        step1.add_argument("--fixed-decay-s", type=float, default=0.0,
                           help="give every slot one decay time instead of a learned, input-dependent one; 0 keeps the learned decay "
                                "")
        step1.add_argument("--learn-value", action="store_true",
                           help="make the value rule's gain and fade time parameters the loss can reach, the bookkeeping's only "
                                "trainable part")
        step1.add_argument("--rescore-gate", action=argparse.BooleanOptionalAction, default=True,
                           help="scale the rescoring by a scalar that starts at zero; --no-rescore-gate zero-initialises the head's last "
                                "layer instead, which starts equally silent but leaves the head's own gradient unscaled")
        step1.add_argument("--recurrence", choices=RECURRENCES, default="mingru",
                           help="which rule updates a slot's state. selective: a diagonal state whose "
                                "decay rate is read off the input and applied over the real elapsed time, exp(-dt * rate) "
                                "in seconds -- the adopted one, and D3 measured the learned rate as load-bearing. gru: the "
                                "textbook gated recurrent unit. mingru: Feng et al.'s minimal variant, no reset gate. "
                                "**Neither gru nor mingru sees dt**, which is the comparison rather than an oversight: they "
                                "take a step, and a robot's frames are not uniformly spaced")
        step1.add_argument("--refine", action=argparse.BooleanOptionalAction, default=False,
                           help="let each slot regress a correction to its candidate's reported position, trained with "
                                "an L1 loss against the person it matched. The only head on "
                                "the list that moves a detection rather than rescoring it, which is why the coverage audit gives it "
                                "a reason: at its own threshold the memory recovers 203 person-observations and loses "
                                "2,990, so all of its gain is ranking. Starts silent -- the last layer is zero "
                                "initialised -- so an untrained arm reports exactly the candidate's own position")
        step1.add_argument("--refine-weight", type=float, default=1.0,
                           help="weight on the refinement head's L1 loss, relative to the candidate focal loss")
        step1.add_argument("--cell-m", type=float, default=0.0,
                           help="grid slots: snap each slot's position to the centre of a room cell "
                                "of this many metres and never move it, so the slot addresses a patch of the room "
                                "rather than an object; 0, the default, keeps the adopted tracking slots. Everything "
                                "else is unchanged -- same capacity, room frame, recurrence, recall, head and eviction "
                                "-- so the arm varies only whether binding is spatial or object-centric. The global-state ablation showed "
                                "addressability is load-bearing but never tested which kind. Sparse by construction: "
                                "only occupied cells take a slot, which is what makes FROG's 120-250 m venue "
                                "affordable where a dense person-scale grid would need ~46,000 cells")
        step1.add_argument("--dim", type=int, default=64,
                           help="width of a slot's state vector. Never varied: the shape sweep covered stage "
                                "2's four shape knobs and deferred this one and --heads to the stage-3 half, which "
                                "then never ran, so the adopted 128 is a choice nobody has priced. It is also the one "
                                "knob that could cut CPU cost, and CPU is the axis that decides deployment -- so a tie "
                                "at 64 is itself a win")
        step1.add_argument("--heads", type=int, default=4,
                           help="attention heads in the recall (and in the match and exchange where those are on) -- "
                                "and never varied. Same parameter count at any "
                                "head split, so expect nothing; it is here because 'never varied' is not evidence")
        step1.add_argument("--iterations", type=int, default=0,
                           help="run Slot Attention's own update (Locatello et al., NeurIPS 2020) for this many "
                                "iterations per frame, in place of the hand-coded state update and the separate recall "
                                "attention; 0, the default, keeps the adopted path. Slots compete for "
                                "the frame's candidates through a softmax over SLOTS, each slot's update is the "
                                "attention-weighted mean of what it won, and --recurrence folds that into its state. "
                                "The conclusion of the recurrence decision: one global state captured 5%% of what the slots deliver, so the abstraction is load-bearing, "
                                "and a citable cell was preferred to a re-implemented one, so if the published "
                                "update also works the architecture becomes 'Slot Attention over LiDAR candidates'. "
                                "manage_slots still runs -- it is what gives a slot its room-frame position -- and the "
                                "proximity bias stays, because it was priced as load-bearing and dropping it would "
                                "change two things at once. Refuses --learned-match, --exchange, --no-recurrent and "
                                "--global-state")
        step1.add_argument("--association", choices=ASSOCIATIONS, default="mutual",
                           help="how slots are paired to candidates. mutual, the adopted rule: a "
                                "slot's nearest candidate and that candidate's nearest slot must agree. hungarian: the "
                                "globally optimal one-to-one assignment under the same gate -- the standard primitive, "
                                "which differs from mutual only under contention, and which S4 suggests has about 0.8%% "
                                "of people left to recover. Solved over the gated sub-problem per stream, so it costs a "
                                "scipy call per frame inside the phase that dominates the CPU budget")
        step1.add_argument("--global-state", action=argparse.BooleanOptionalAction, default=False,
                           help="replace the addressable per-object slots with ONE scene-level recurrent state (TODO.md "
                                "the global-state ablation): no association, no spawn, no eviction, no per-slot decay. The frame's "
                                "candidates are attention-pooled into one vector, that updates the single state through "
                                "the same --recurrence, and every candidate is rescored against it. The strongest attack "
                                "on this project's own contribution: if one global state matches 256 addressable slots, "
                                "the slots are decoration. Forces --slots 1, and refuses --coast and --visibility, which "
                                "both read a slot's position")
        step1.add_argument("--coast", action=argparse.BooleanOptionalAction, default=False,
                           help="restore the coasting head, which lets a slot report a person no candidate covers. **Removed "
                                "from the architecture 2026-10-16**: ablating it cost nothing measurable, and it "
                                "fired 0.0012-0.0020 times per populated frame and 2/0/0 times across 72,533 person-free "
                                "frames. --coast reproduces every run published before that date, which had it")
        step1.add_argument("--rescore-limit", type=float, default=0.0,
                           help="bound the rescoring correction to +-this many logits through a tanh; 0 leaves it unbounded, as it was "
                                "when it shifted the whole score distribution down")
    sub.choices["step1"].set_defaults(stage2=None)
    sub.choices["step3a"].add_argument("--stage2", type=Path, required=True, help="trained stage 1-2 checkpoint whose candidates stage 3 learns from")
    sub.choices["step3a"].add_argument("--fold-stage2", type=Path, nargs="+", default=None,
                                       help="stage 2 checkpoints trained with --fold 0..N-1 --folds N, in fold order: each training "
                                            "recording's candidates come from one that never saw it; --stage2, which scores val and "
                                            "test, must be one of them, because the memory reads the network's decoder features")
    sub.choices["step3a"].add_argument("--inclusive", action=argparse.BooleanOptionalAction, default=False,
                                       help="every class's candidates enter the memory, which reads each one's class beside its "
                                            "score and place and rescores it against labels of its own class; person AP is still "
                                            "read on person candidates, and each other class's AP beside it. Needs a multi-class "
                                            "stage 2 and the featureless memory; off by default, a plug-in for multi-class datasets")
    sub.choices["step3a"].add_argument("--candidate-features", action=argparse.BooleanOptionalAction, default=False,
                                       help="the memory also reads stage 2's decoder features, pooled over each candidate's "
                                            "voters. Off by default since 2026-11-25: the featureless memory, adopted on all "
                                            "three datasets, reads each candidate's score and place alone, so any stage 2 can "
                                            "serve at test; --no-candidate-features names that default")
    # The adopted memory's slot count (owner, 2026-11-25): 64 tied 256 on all three datasets at a third of the memory
    # phase's CPU. `step1` and `step3b` are research modes and keep the 256 their numbers were measured at.
    sub.choices["step3a"].set_defaults(slots=64)
    step3b = sub.choices["step3b"]
    step3b.set_defaults(lr=1e-4)
    step3b.add_argument("--stage2", type=Path, required=True, help="trained stage 1-2 checkpoint")
    step3b.add_argument("--memory", type=Path, required=True, help="stage 3 trained on that network's candidates (step3a)")
    step3b.add_argument("--slots", type=int, default=256)
    step3b.add_argument("--chunk-s", type=float, default=10.0, help="seconds of recording per backpropagation chunk, one stream")
    step3b.add_argument("--max-epochs", type=float, default=3)
    step3b.add_argument("--eval-every", type=float, default=0.25, help="epochs between evaluations")
    step3b.add_argument("--patience", type=int, default=8, help="evaluations without a new best val AP")
    step3b.add_argument("--min-epochs", type=float, default=0.5)
    step3b.add_argument("--reset-prob", type=float, default=0.2, help="chance a chunk starts from empty memory")
    step3b.add_argument("--val-stride", type=int, default=10, help="score every Nth annotated frame of each val window")
    step3b.add_argument("--val-windows", type=int, default=16, help="val windows per evaluation, streamed together")
    step3b.add_argument("--val-window-s", type=float, default=60.0)
    step3b.add_argument("--val-warmup-s", type=float, default=30.0)
    score = sub.add_parser("score")
    # No training here, so none of the training flags apply. What it needs is a detector, a partition and a
    # split -- and the partition is the point: it is normally *not* the one the checkpoints were trained on.
    score.add_argument("--stage2", type=Path, required=True, help="the trained stages 1-2 whose candidates are scored")
    score.add_argument("--memory", type=Path, default=None, help="step3a's stage 3, which rescores them; without it stage 2 "
                       "is scored alone, by the pass step2 scores its own test split with, on any split")
    score.add_argument("--eval-batch", type=int, default=EVAL_BATCH, help="frames per forward when stage 2 is scored alone")
    score.add_argument("--frog-mode", choices=PARTITIONS, default="official",
                       help="the partition to score ON, which may differ from the one trained on; a mismatch is "
                            "reported in the output rather than refused, because that comparison is this mode's purpose")
    score.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    score.add_argument("--beam-stride", type=int, default=1, help="keep every Nth beam; must match the checkpoints' own")
    score.add_argument("--split", choices=("train", "val", "test"), default="test")
    score.add_argument("--test-strides", type=int, nargs="+", default=[5],
                       help="score every Nth annotated frame, once per value; 5 by default because the frozen "
                            "headline is a stride-5 number and a stride-1 answer would not be comparable with it")
    score.add_argument("--max-streams", type=int, default=32)
    score.add_argument("--limit-recordings", type=int, default=0)
    score.add_argument("--eval-max-range-m", type=float, default=0.0,
                       help="item 82: also score this run against the labels inside this radius, both with the far "
                            "detections kept and with them dropped. Scoring only -- unlike step2's --max-range-m, "
                            "which shapes the network, this narrows what a finished run is read on. 0 is off")
    score.add_argument("--eval-range-edges", type=float, nargs="+", default=None,
                       help="also score band by band of range, cut at these distances in metres (`range_bands`): AP per "
                            "band, and its misses, duplicates and detections on no one at the whole range's peak F1")
    score.add_argument("--no-odometry", action="store_true",
                       help="score the memory with every pose zeroed, as if the robot never moved; needs --memory")
    score.add_argument("--eval-drift-m-per-s", type=float, default=0.0,
                       help="score the memory on odometry whose position error grows at this rate (`perturb_poses`), the "
                            "robustness sweep of `slot_experiments.py odometry` on any dataset; needs --memory")
    score.add_argument("--eval-heading-deg-per-s", type=float, default=0.0,
                       help="the heading half of that drift, degrees per second")
    score.add_argument("--out", type=Path, default=_HERE.parent / "results" / "score_results.json")

    step4 = sub.add_parser("step4")
    step4.add_argument("--frog-mode", choices=PARTITIONS, default="official",
                       help="FROG partition to run the ablations on; must match the one the checkpoints were "
                            "trained under, or the ablation scores a model on another partition's frames")
    step4.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    step4.add_argument("--beam-stride", type=int, default=1, help="keep every Nth beam; must match the checkpoints' own")
    step4.add_argument("--stage2", type=Path, required=True)
    step4.add_argument("--memory", type=Path, required=True, help="step3a's stage 3")
    step4.add_argument("--joint", type=Path, required=True, help="step3b's whole detector")
    step4.add_argument("--slots", type=int, nargs="+", default=[64, 128, 256])
    step4.add_argument("--streams", type=int, default=16, help="recordings played at once")
    step4.add_argument("--limit-recordings", type=int, default=0, help="only the first N test recordings (smoke runs)")
    step4.add_argument("--out-dir", type=Path, default=_HERE.parent / "checkpoints_three_horizon")
    step3b.add_argument("--oracle-prior", action="store_true",
                        help="draw stage 2's prior from ground truth instead of from the slots: the ceiling on what any feedback could buy")
    step3b.add_argument("--no-rescore", dest="rescore", action="store_false",
                        help="drop the rescoring correction, leaving the prior as the memory's only route to the loss")
    step3b.add_argument("--prior-channels", type=int, default=PRIOR_CHANNELS,
                        help="feedback channels into stage 2's bottleneck; 0 removes the path entirely, which is E12a's control arm")
    step3b.add_argument("--limit-recordings", type=int, default=0, help="only the first N recordings of each split (smoke runs)")
    step2 = sub.choices["step2"]
    step2.add_argument("--init", type=Path, default=None, help="start from this checkpoint's weights (a fresh optimizer)")
    step2.add_argument("--head", choices=HEADS, default="binary",
                       help="binary: one person logit, the head every number on file was measured with; multiclass: one score per "
                            "class the dataset annotates, so DROW's wheelchairs and walkers are targets rather than background. "
                            "The vote regression is shared either way, which is DROW3's own split")
    step2.add_argument("--class-norm", choices=CLASS_NORMS, default="softmax",
                       help="how a multiclass head is normalised: softmax carries a background column and is DROW's own; sigmoid "
                            "scores each class independently, which makes the binary head a strict special case of it. Ignored "
                            "by --head binary")
    step2.add_argument("--ignore-other-classes", action="store_true",
                       help="drop the beams a non-person annotation covers out of the classification loss, "
                            "neither positive nor negative. Stage 2's alone, since it is the only stage that "
                            "builds per-beam targets, and a no-op on a one-class dataset, which has none to drop")
    step2.add_argument("--schedule", choices=("plateau", "cosine", "exponential"), default="plateau", help="plateau: cut the rate when "
                       "val AP stalls; exponential: DR-SPAAM's decay from --lr to --min-lr over --max-epochs, every iteration -- DR-SPAAM's own")
    step2.add_argument("--lr-factor", type=float, default=0.3)
    step2.add_argument("--lr-patience", type=int, default=4, help="evaluations without improvement before a cut (4 = one epoch)")
    step2.add_argument("--min-lr", type=float, default=1e-5, help="plateau's floor, or where exponential ends")
    step2.add_argument("--select", choices=("best", "last"), default="best", help="the weights the test scores: the best on val, or the "
                       "last, DR-SPAAM's protocol, which are also saved as step2_calibration.last.pth")
    step2.add_argument("--gather-width-m", type=float, default=0.0,
                       help="read the first spatial layer over a window of this many metres of arc instead of a fixed "
                                "count of beams, resampled per beam from its own range; 0 keeps the fixed window. DROW's "
                                "cutout spans 1.66 m, and Tier 0's 1-NN probe priced the adaptive window at +2.5 pp, all of "
                                "it long-range")
    step2.add_argument("--gather-samples", type=int, default=9,
                       help="how many points the metric window is resampled to, when --gather-width-m is set")
    step2.add_argument("--annotation-pattern", choices=("all", "drow"), default="all", help="which training frames keep their "
                       "labels: all, or DROW's pattern -- bursts of 20 at every 5th scan, one per 400 scans of each recording -- "
                       "so a FROG run prices DROW's supervision density at stage 2 (val and test are untouched)")
    step2.add_argument("--input-features", choices=("beam", "lfe", "tunnel", "scan-norm"), default="beam", help="beam: the ten per-beam "
                       "features; lfe: LFE's 1 - r/max_range alone, the attribution arm F1; tunnel: the ten with every depth delta clipped "
                       "to DROW3's 1 m cutout depth; scan-norm: the ten with the range channel read as a ratio to the scan's median "
                       "return range (item 104's arm N)")
    step2.add_argument("--norm", choices=("scan", "position"), default="scan", help="item 107 (f): how every block normalises "
                       "-- scan, GroupNorm(1, C) over the channels and every beam of the scan, which every checkpoint on file "
                       "used; position, ConvNeXt's own LayerNorm, each beam over its channels alone")
    step2.add_argument("--field-m", type=float, default=0.0, help="a receptive field of about this many metres at every range: "
                       "each spatial layer, at each position, reads its whole kernel only while the field already spent there, "
                       "in metres at that position's range, stays within it, and its centre tap alone after; needs --norm "
                       "position and --no-aggregator; 0, the default, keeps the field counted in beams")
    step2.add_argument("--context-dropout", type=float, default=0.0, help="item 107: the probability that a training scan "
                       "keeps only a random window of 30-70%% of its beams, the rest read as no return and the people outside "
                       "it dropped from the targets, so no fixed layout of a training recording can be relied on; 0 is off")
    step2.add_argument("--enclose", type=float, default=0.0, help="the probability that a training scan is enclosed by a "
                       "synthetic room: each beam reads the nearer of its return and a random rectangle's wall, the room grown "
                       "until its wall stands behind every labelled object, so open scenes are also seen enclosed; 0 is off")
    step2.add_argument("--enclose-shape", choices=ENCLOSE_SHAPES, default="room", help="--enclose's walls: room, a random "
                       "rectangle 1-4 m about the sensor; corridor, two parallel walls 0.7-2 m either side, open along the axis")
    step2.add_argument("--fold", type=int, default=0, help="with --folds: train on the training recordings at this index "
                       "mod --folds, so stage 3 can learn from candidates on recordings this network never saw (step3a --fold-stage2)")
    step2.add_argument("--folds", type=int, default=0, help="split the training recordings into this many folds; 0 trains on all")
    step2.add_argument("--fold-by", choices=FOLD_BY, default="index", help="what a fold is drawn over: alternate recordings "
                       "(index), physical recordings, the sequences closer than FROG's recording gap (recording), or "
                       "calendar days from DROW's file names (day)")
    step2.add_argument("--hold-out", action="store_true", help="train on every fold but --fold, so each network sees "
                       "(N-1)/N of the recordings; stage 3 then takes each recording's candidates from the one that held its fold out")
    step2.add_argument("--local-level", action="store_true", help="item 104's arm L: a cutout-like branch over a 1 m metric window "
                       "sets each beam's logit, and the U-Net's logit is added with its mean over the scan removed, so whole-scan "
                       "context re-ranks beams inside a scan and cannot move the scan's level")
    step2.add_argument("--channels", type=int, nargs=3, default=None, metavar="C", help="U-Net widths at N, N/2 and N/4 beams; unset is "
                       "the constructor's (32 64 128); LFE's 8 16 32 are the attribution arm W, and 64 128 256 are "
                       "the widening arm")
    step2.add_argument("--vote-frame", choices=VOTE_FRAMES, default="beam",
                       help="which frame the head regresses the offset to a person's centre in. beam: DROW's "
                            "own convention, (across, along) in the beam's own rotated frame, so one person is a different "
                            "target for every beam that sees it. sensor: the one Cartesian frame every beam shares. The two "
                            "name the same point, so only the decoders' input is rotated and the comparison is purely what is "
                            "easier to learn")
    # The shape sweep's cheap half. All four are already `CalibrationNetwork` arguments chosen once and never varied, so each
    # costs a flag, a shape key and one ~20 minute run. `--neighbours` and `--top-p` from the same item are *not* here:
    # the first changes `N_BEAM_FEATURES` and the stem's input width, and the second is a candidate-cache key.
    step2.add_argument("--kernel-size", type=int, default=None, metavar="K",
                       help="the depthwise kernel every block spends its receptive field on; unset is the "
                            "constructor's 7")
    step2.add_argument("--expansion", type=int, default=None, metavar="E",
                       help="ConvNeXt's inverted-bottleneck ratio; unset is the constructor's 4. Ignored by "
                            "--block residual, which has nothing to widen")
    step2.add_argument("--blocks", type=int, nargs=3, default=None, metavar="B",
                       help="how many blocks at N, N/2 and N/4 beams; unset is the constructor's (2 2 2). Depth, "
                            "where --channels is width, and the sweep found width flat")
    step2.add_argument("--bottleneck-blocks", type=int, default=None, metavar="B",
                       help="how many blocks at the N/8 bottleneck; unset is the constructor's 2")
    step2.add_argument("--aggregator", action=argparse.BooleanOptionalAction, default=False,
                       help="give the bottleneck the whole-scan max beside its own features, which is the one path by "
                            "which one end of the field of view reaches the other end's logits. "
                            "--no-aggregator ablates it and halves `aggregate`'s input width. Named as a defining "
                            "feature of this architecture in docs/RESEARCH.md 5.2 and never tested, which matters now "
                            "that the sweep has shown the widths flat and the block interchangeable")
    step2.add_argument("--block", choices=sorted(BLOCKS), default="convnext",
                       help="which block carries the U-Net's depth. convnext: depthwise large kernel, "
                            "inverted bottleneck. residual: two full convolutions with a GELU between, no depthwise "
                            "separation and no widening")
    step2.add_argument("--dropout", type=float, default=0.1, help="dropout on the head's input, 0.1 since 2026-10-06; 0 reproduces every result before, "
                                                                 "`docs/RESEARCH.md` section 5.4 intends 0.1 for this project's own architectures")
    step2.add_argument("--checkpoint-every", type=float, default=0.0, help="epochs between checkpoints kept whatever they score, "
                                                                          "so test AP can be measured against training duration; 0 keeps only the best")
    step2.add_argument("--max-range-m", type=float, default=MAX_RANGE_M, help="the model's range: a reading that is missing, non-positive or at or "
                                                                             "beyond it reads as this value, whatever the dataset's encoding (FROG is annotated to 10 m; "
                                                                             "DROW has 7.3%% of its labels beyond 10 m)")
    step2.add_argument("--label-assign", choices=("last", "nearest"), default="nearest", help="which person a beam inside two people's radius "
                       "trains for: its nearest, as the official DR-SPAAM code does (the default since 2026-10-06), or the last listed, as every "
                       "run before it did")
    step2.add_argument("--label-radius", type=float, nargs="+", default=None, help="distance from an annotation's centre within "
                       "which a beam is a positive and votes for it: one value for every class, or one per class in the dataset's class "
                       "order (DROW: pedestrian wheelchair walker). Default: the dataset's recommended radii -- DROW's own 0.35 0.6 0.4 "
                       "since 2026-11-09, FROG's tuned 0.6. A beam inside two disks goes to the one it is deepest inside under the "
                       "nearest assignment")
    step2.add_argument("--label-sigma-m", type=float, default=0.3,
                       help="replace the hard per-beam label with a Gaussian of this width in METRES, keeping the vote "
                            "head and nms-mean; 0.3 is the default since it was adopted at three seeds, and 0 restores "
                            "the hard label and every pre-2026-10-27 "
                            "stage-2 number on record. The decoder half of that pair is already measured on fixed "
                            "weights and the peak decoder loses 8.62 pp, 2.84 of which a voteless head cannot recover "
                            "-- what is untested is the OBJECTIVE, which is this flag. Support is identical to the "
                            "hard label's, since it reuses --label-radius, so the arm varies one thing. Metric rather "
                            "than LFE's fixed 2 beams because a person subtends 42 beams at 2 m and 9 at 9 m. Note it "
                            "fights the ~50:1 pos_weight: weighted BCE bottoms out at w*t/(w*t+1-t), not at t"
                       )
    step2.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True, help="reverse half the training clips beam for beam, "
                       "with their people and poses mirrored to match: exact on any uniform beam grid; on by default since 2026-10-06")
    step2.add_argument("--transplant", type=float, default=0.0, help="an alternative to --enclose: the probability a "
                       "training scan has a real background laid over it, min(r, r_donor), the donor an annotated empty enclosed "
                       "training scan pushed behind every label; 0 is off")
    step2.add_argument("--paste", type=float, default=0.0, help="ground-truth sampling at range: the probability a training "
                       "scan takes one or two training objects from within 2 m, each with the labels within 1 m of it, turned "
                       "to a free bearing, pushed out to 2-7 m and resampled onto the beam grid there; 0 is off")
    step2.add_argument("--ignore-unseen-m", type=float, default=0.0, help="DR-SPAAM's JRDB targets: beams within "
                       "this many metres of a label, seen or not, that are not a seen person's leave the loss instead of being "
                       "taught as background (0.8 is DR-SPAAM's); JRDB only; 0 is off")
    step2.add_argument("--roll-deg", type=float, default=0.0, help="beam roll: yaw half the training scans by up to this many "
                       "degrees, the labels with them -- the beams opened read as no return, a full circle wraps; 0 is off")
    step2.add_argument("--near-oversample", type=float, default=1.0,
                       help="draw the training scans that hold a person within --near-m this many times as often, each epoch "
                            "keeping its length (with replacement); 1 is the permutation every run on file trained on")
    step2.add_argument("--near-m", type=float, default=1.5, help="the distance --near-oversample counts a person as near within")
    step2.add_argument("--extra-median-deg", type=float, nargs="*", default=[],
                       help="one more range-minus-median input channel per window, in degrees, after the ten: the 11-degree "
                            "median is a near person themselves, so their own beams read about 0 there; a wider arc sees "
                            "past them. Travels with the checkpoint; none is the input every checkpoint on file read")
    step2.add_argument("--circular", action="store_true", help="read a full-circle scan (JRDB's) as a circle: stage 1's "
                       "neighbours, the pad to the U-Net's divisor and every padded convolution wrap from the last beam to "
                       "the first, so a person at the seam behind the robot is not cut in two; refused on a scan that is "
                       "not a full circle. Travels with the checkpoint; off is the line every checkpoint on file read")
    step2.add_argument("--batch-attention", action="store_true", help="BatchFormer's training-only stream (Hou et al., "
                       "CVPR 2022), as in Li2Former's batched-spatial encoder: one Transformer encoder layer across every "
                       "bottleneck sector of every scan in the batch, the decoder and head run on the plain and the attended "
                       "bottleneck with the loss on both. Not in the checkpoint, so inference and its cost are unchanged")
    step2.add_argument("--afm", action="store_true", help="Li2Former's adaptive focusing mechanism on the vote term, "
                       "the paper's version (Yang et al., IEEE TIM 2024, Eq. 9-10): each positive beam's MSE weighted by "
                       "1.5 * 0.33^((l - L*)^2 / sigma^2), L* a moving average (rate 0.9, ours: the paper gives none) of "
                       "each batch's mean and sigma the batch's spread, so beams near the run's history weigh most")
    step2.add_argument("--temporal-span-s", type=float, default=0.0,
                       help="the coarse temporal convolution restored from e76aa94: the bottleneck also reads past frames spread "
                            "over this many seconds, each turned onto the current sectors by odometry; 0 is off, one frame")
    step2.add_argument("--temporal-taps", type=int, default=5,
                       help="frames the temporal convolution reads, the current one included, evenly spaced over the span")
    step2.add_argument("--batch", type=int, default=32)
    step2.add_argument("--eval-batch", type=int, default=EVAL_BATCH)
    step2.add_argument("--max-epochs", type=float, default=20)
    step2.add_argument("--eval-every", type=float, default=0.25, help="epochs between evaluations")
    step2.add_argument("--patience", type=int, default=12, help="evaluations without a new best val AP")
    step2.add_argument("--min-epochs", type=float, default=2)
    step2.add_argument("--val-frames", type=int, default=2000, help="evenly spaced annotated val frames per evaluation")
    step2.add_argument("--test-stride", type=int, default=1, help="score every Nth annotated test frame at the end")
    step2.add_argument("--eval-max-range-m", type=float, default=0.0,
                       help="item 82's column, at stage 2: also score the test pass against the labels inside this radius, both "
                            "with the far detections kept and with them dropped. Scoring only -- unlike --max-range-m, which "
                            "shapes the network. It is what reads a 10 m-trained arm against a 29.99 m one. 0 is off")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    # Every training step writes a run directory; `score` trains nothing and writes one file, named by `--out`,
    # which it creates itself. So the directory is made only for the steps that have one.
    if hasattr(args, "out_dir"):
        args.out_dir.mkdir(parents=True, exist_ok=True)
    keep_awake()
    # a ROCm process on Windows can hang in interpreter teardown, after success or failure alike, holding memory and blocking
    # the next run: always leave through os._exit, with the exit code the launcher checks
    try:
        STEPS.get(args.mode, train_memory)(args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush(), sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
