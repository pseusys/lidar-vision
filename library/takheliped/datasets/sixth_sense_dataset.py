"""
Sixth-Sense's recordings, read the way the owner designed it on 2026-11-26.

Arreghini, Carlotti, Nava, Paolillo and Giusti (IDSIA), "Sixth-Sense: Self-Supervised Learning of Spatial Awareness of
Humans from a Planar Lidar", IEEE ARSO 2026, arXiv 2502.21029; data on Zenodo, DOI 10.5281/zenodo.14936069, eleven
HDF5 recordings under `<datapath>/<environment>/<recording>.h5`. A TIAGo robot carries a front laser at 95 mm and a
rear one at 329 mm; the authors fuse the two into one 360-ray scan at 1 deg and 10 m, which is the input here as it is
theirs. `scan_virtual_history` holds 50 per row, **the row's own scan first** (index 0) and each older one moved into
the current pose: index 0 equals the scan rebuilt from the row's raw lasers to the millimetre, where index -1 is 4.9 s
old (measured 2026-11-26; their model reads indices 0-29 and its skip connection takes channel 0). Every row carries per-ray labels: an RGB-D body
tracker's inside the head camera's 65 deg view (`humans_*_sensor`, `camera_fov_mask`), and on the `lab` recordings
OptiTrack's over the full circle (`humans_*_optitrack`). A person is three rays, its own and one either side.

Read three ways (`view`):

  - `crop`, every split: the 64 rays around the camera's view in each frame, turned into a frame centred on the
    camera, its labels with it. Only there are the training labels; the beams outside them carry people nobody
    labelled, so they are never read (owner). The head pans, so the crop's frame turns, and the pose turns with it.
  - `circle`, the test split only: the full 360 rays against OptiTrack's labels, the scope of the authors' figures.
  - `window`, every split: the full 360 rays as input, the crop's labels in the sensor's own frame, and each row's
    window axis in `windows`, so stage 3 can read every candidate round the circle and be trained and scored inside
    the window alone, where the labels are (owner, 2026-12-04). The pose is the robot's, not turned.

Three things measured on the files (`memory/data-model.md`):

  - six recordings hold fewer label rows than raw rows (1-66). The gap is one constant offset per recording, found
    from the camera: each row's mask centre must point where the camera's transform points (0.25-0.42 deg at the
    right offset, 0.9-20 deg at a wrong one). `label_offset` finds it and refuses a recording no offset fits.
  - the odometry is the TF `base_link` in `odom`, read one raw frame on (`ODOMETRY_LAG`): against OptiTrack's own
    pose of the robot on the test recording, its one-second motion errs by a median 9 mm and 0.25 deg there, where the
    `odom` topic stalls on 19% of frames and errs by 0.17 m at the 90th percentile.
  - the test recording's front laser stalls for its first 140 s: it repeats one scan while the robot drives. Every
    partition has two variants keyed to a stalled laser (`STALL_S`): `-sanitized` drops its rows, `-stall-unscored`
    reads them and leaves them unscored (owner, 2026-12-05).

The split is the one their released pretrained model was trained on (its `train_config.yaml`), so it can be scored
on a test it never saw.
"""

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
from numpy.typing import NDArray

from ..utils.file_utils import SIXTH_SENSE_DATA_PATH
from ..utils.generic_utils import Logging
from .sixth_sense_partitions import GEOMETRY_BALANCED

_DATASET_PATH = Path(__file__).parent.parent / SIXTH_SENSE_DATA_PATH

N_RAYS = 360
#: The fused scan's bearings, `scan_virtual_angle_min` -pi in steps of 1 deg.
RAY_ANGLES = (-np.pi + np.radians(1.0) * np.arange(N_RAYS)).astype(np.float32)
RANGE_MAX_M = 10.0
RATE_HZ = 10.0
#: The crop: the camera's 65 deg rounded to the U-Net's divisor of 8.
CROP_RAYS = 64
ODOMETRY_LAG = 1
#: A recording whose best label offset leaves the mask this far from the camera is not aligned, and is refused.
ALIGNMENT_LIMIT_DEG = 1.0

#: Their released pretrained model's split: its training and validation files, and the OptiTrack recording it never saw.
SIXTH_SENSE_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": ("corridor_2024_12_12-16_36_58", "corridor_2024_12_13-10_35_11", "corridor_2024_12_13-10_53_19",
              "corridor_2024_12_17-09_56_33", "corridor_2024_12_17-10_08_56", "corridor_2025_01_17-14_10_06",
              "break_area_2025_01_21-17_17_22", "corridor_2024_12_19-10_02_15", "lab_2025_01_28-17_31_50"),
    "val": ("break_area_2025_01_21-17_35_52",),
    "test": ("lab_2025_01_29-16_39_36",),
}
#: Each recording's rows, counted from the files on 2026-12-04 (`scan_virtual_history`); `leak_free_val` reads them.
SIXTH_SENSE_FRAMES: Dict[str, int] = {
    "break_area_2025_01_21-17_17_22": 6261, "break_area_2025_01_21-17_35_52": 6180, "corridor_2024_12_12-16_36_58": 4234,
    "corridor_2024_12_13-10_35_11": 6734, "corridor_2024_12_13-10_53_19": 1030, "corridor_2024_12_17-09_56_33": 7230,
    "corridor_2024_12_17-10_08_56": 2943, "corridor_2024_12_19-10_02_15": 6039, "corridor_2025_01_17-14_10_06": 7002,
    "lab_2025_01_28-17_31_50": 1228, "lab_2025_01_29-16_39_36": 8335,
}
#: `balanced`'s val, `leak_free_val(SIXTH_SENSE_FRAMES)` -- written out so the split is a table, as DROW's are: 6,039 rows
#: against official val's 6,180; the next corridor session, 2025-01-17, holds 7,002.
BALANCED_VAL: Tuple[str, ...] = ("corridor_2024_12_19-10_02_15",)


def default_labels(split: str, names: Sequence[str]) -> str:
    """The label source a split reads unless told: OptiTrack on a test made only of the OptiTrack-equipped `lab`
    recordings -- the scope of the authors' figures -- and the head camera's tracker everywhere else, which every
    recording carries (a `geometry-balanced` test mixes rooms)."""
    return "optitrack" if split == "test" and all(name.startswith("lab_") for name in names) else "sensor"


def session(name: str) -> str:
    """A recording's session -- its room and day: `corridor_2024_12_13-10_35_11` is `corridor_2024_12_13`."""
    return name.rsplit("-", 1)[0]


def leak_free_val(frames: Mapping[str, int], room: str = "corridor") -> Tuple[str, ...]:
    """`balanced`'s val: of official train's `room` sessions, the one whose frames (`frames`, per recording) come
    closest to official val's, as all its recordings -- a room train still sees, on a day it does not, which is test's
    own relation to train (owner, 2026-12-04)."""
    target = sum(frames[name] for name in SIXTH_SENSE_SPLITS["val"])
    sessions: Dict[str, list] = {}
    for name in SIXTH_SENSE_SPLITS["train"]:
        if name.startswith(f"{room}_"):
            sessions.setdefault(session(name), []).append(name)
    best = min(sessions, key=lambda s: (abs(sum(frames[n] for n in sessions[s]) - target), s))
    return tuple(sessions[best])


def balanced_splits(val: Sequence[str]) -> Dict[str, Tuple[str, ...]]:
    """Official's split with `val` -- whole sessions of official train -- moved to val and official val returned to train
    beside the session it was recorded in; test is official's."""
    train = [name for name in SIXTH_SENSE_SPLITS["train"] if name not in val] + list(SIXTH_SENSE_SPLITS["val"])
    return {"train": tuple(train), "val": tuple(val), "test": SIXTH_SENSE_SPLITS["test"]}


#: The partitions, `official` first. **`balanced`** (owner, 2026-12-04) removes official's one flaw: its val,
#: `break_area_2025_01_21-17_35_52`, is the session of a training recording made 18 minutes earlier in the same room, so
#: model selection and calibration were tuned on a near-replay of training while test is a new session. In `balanced`
#: no session -- a room on a day -- crosses a split; val is `leak_free_val`'s corridor session, test is official's.
SIXTH_SENSE_PARTITIONS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "official": SIXTH_SENSE_SPLITS,
    "balanced": balanced_splits(BALANCED_VAL),
    # Generated by `utils/sixth_sense_partition.py`: sessions whole and every split's enclosed share balanced; its
    # test is no longer the OptiTrack recording alone (owner, 2026-12-04).
    "geometry-balanced": GEOMETRY_BALANCED,
}


#: A raw laser repeating the row before exactly, on over half its valid beams, for this long has stalled (measured
#: 2026-12-05): the test recording's front laser for its first 140 s, while the robot drives 19.9 m. No other recording
#: repeats for longer than 0.9 s (`corridor_2024_12_12-16_36_58`, nine rows), so no training or val row is a stall.
STALL_S = 2.0
#: Each partition's two variants for a stalled laser, by suffix: `sanitized` drops its rows from the data (owner,
#: 2026-12-05); `stall-unscored` keeps them as input and leaves them unscored, as DROW's unannotated scans are.
STALL_VARIANTS: Dict[str, str] = {"sanitized": "drop", "stall-unscored": "unscore"}
#: Every partition a reader may name: the three, then each one's variants.
PARTITION_NAMES: Tuple[str, ...] = (*SIXTH_SENSE_PARTITIONS,
                                    *(f"{p}-{s}" for p in SIXTH_SENSE_PARTITIONS for s in STALL_VARIANTS))


def partition_stall(partition: str) -> Tuple[str, str]:
    """`partition` as the partition its recordings come from and what a stalled laser's rows do there: `keep`, `drop`
    or `unscore`."""
    if partition in SIXTH_SENSE_PARTITIONS:
        return partition, "keep"
    for suffix, stall in STALL_VARIANTS.items():
        source = partition[:-len(suffix) - 1]
        if partition.endswith(f"-{suffix}") and source in SIXTH_SENSE_PARTITIONS:
            return source, stall
    raise ValueError(f"Sixth-Sense has no partition {partition!r}; it has {', '.join(PARTITION_NAMES)}")


def recordings_of(partition: str, split: str) -> Tuple[str, ...]:
    """The recordings `split` of `partition` reads, a variant's being its partition's."""
    return SIXTH_SENSE_PARTITIONS[partition_stall(partition)[0]][split]


def stalled_rows(scans: NDArray, range_min: float, range_max: float, min_rows: int) -> NDArray:
    """The rows `[R]` of one laser's raw scans `[R, B]` inside a stall: a run of at least `min_rows` rows each repeating
    the row before exactly on over half its valid beams -- a finite return inside `range_min`-`range_max` -- together
    with the row they repeat."""
    scans = np.asarray(scans)
    valid = np.isfinite(scans[1:]) & (scans[1:] > range_min) & (scans[1:] < range_max)
    repeats = ((scans[1:] == scans[:-1]) & valid).sum(1) > valid.sum(1) / 2      # row k + 1 repeats row k
    stalled = np.zeros(len(scans), bool)
    edges = np.flatnonzero(np.diff(np.r_[0, repeats.astype(np.int8), 0]))
    for first, end in zip(edges[::2], edges[1::2]):                              # rows first + 1 .. end repeat row first
        if end - first >= min_rows:
            stalled[first:end + 1] = True
    return stalled


def stalled_raw_rows(f: h5py.File) -> NDArray:
    """Each raw row `[raw]` of an open recording: inside a stall of its front or its rear laser (`STALL_S`)."""
    lasers = [stalled_rows(f[key][:], float(f.attrs[f"{key}_range_min"]), float(f.attrs[f"{key}_range_max"]),
                           int(round(STALL_S * RATE_HZ))) for key in ("scan_raw", "scan_raw_back")]
    if len(lasers[0]) != len(lasers[1]):
        raise ValueError(f"the front laser holds {len(lasers[0])} raw rows and the rear one {len(lasers[1])}")
    return lasers[0] | lasers[1]


def _wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def mask_centre(mask: NDArray) -> NDArray:
    """Each row's camera view `[R, 360]` as its centre bearing `[R]`, the circular mean of the rays it covers."""
    return np.angle((np.asarray(mask, bool) * np.exp(1j * RAY_ANGLES.astype(np.float64))).sum(-1))


def _optical_bearing(transform: NDArray) -> NDArray:
    """The depth camera's optical axis -- its z -- as a bearing in the base frame, from `[raw, 7]` (x y z qx qy qz qw)."""
    qx, qy, qz, qw = (transform[:, k] for k in range(3, 7))
    return np.arctan2(2 * (qy * qz - qx * qw), 2 * (qx * qz + qy * qw))


def label_offset(mask: NDArray, camera: NDArray) -> int:
    """How many raw rows precede the first label row: the offset at which every row's mask centre points where the
    camera's transform `camera` `[raw, 7]` points, the head's random panning making it unambiguous."""
    centre, bearing = mask_centre(mask), _optical_bearing(np.asarray(camera, np.float64))
    rows = len(centre)
    errors = [np.degrees(np.abs(_wrap(centre - bearing[d:d + rows]))).mean() for d in range(len(bearing) - rows + 1)]
    best = int(np.argmin(errors))
    if errors[best] > ALIGNMENT_LIMIT_DEG:
        raise ValueError(f"no label offset aligns the camera mask with the camera's transform: the best, {best}, leaves "
                         f"{errors[best]:.2f} deg against a limit of {ALIGNMENT_LIMIT_DEG} deg")
    return best


def ray_people(presence: NDArray, distance: NDArray) -> NDArray:
    """Per-ray labels `[360]` back to people `[P, 2]` (range, bearing). Their labels are each person's own ray dilated
    by one either side; the interior of each run of present rays is the own rays, and where two people's runs merge,
    a change of distance splits them. A person is the mean bearing and distance of its interior rays."""
    present = np.asarray(presence) > 0
    if not present.any():
        return np.zeros((0, 2))
    distance = np.asarray(distance, np.float64)
    interior = present & np.roll(present, 1) & np.roll(present, -1)
    if present.all():
        interior = present
    # A run with no interior (one or two rays) is kept by its own rays, so no label is lost.
    starts = np.flatnonzero(present & ~np.roll(present, 1))
    for s in starts:
        n = 1
        while present[(s + n) % N_RAYS] and n < N_RAYS:
            n += 1
        run = (s + np.arange(n)) % N_RAYS
        if not interior[run].any():
            interior[run] = True
    rays = np.flatnonzero(interior)
    # Groups of interior rays: consecutive round the circle, at one distance.
    breaks = ~(np.isin((rays - 1) % N_RAYS, rays)) | (distance[rays] != distance[(rays - 1) % N_RAYS])
    groups: List[List[int]] = []
    first = int(np.flatnonzero(breaks)[0]) if breaks.any() else 0
    for k in range(len(rays)):
        ray = int(rays[(first + k) % len(rays)])
        if breaks[(first + k) % len(rays)] or not groups:
            groups.append([ray])
        else:
            groups[-1].append(ray)
    people = []
    for group in groups:
        bearings = RAY_ANGLES[group].astype(np.float64)
        people.append((float(distance[group].mean()), float(np.angle(np.exp(1j * bearings).mean()))))
    return np.asarray(people, np.float64).reshape(-1, 2)


def one_sided(history: NDArray) -> NDArray:
    """Each row's own scan `[R, N]` from its newest scans `[R, H, N]` (index 0 its own, each older one already in its
    pose, as `scan_virtual_history` stores them): every reading farther than the median of the newest three becomes that
    median, and every nearer one stays. A far spike or a dropout is repaired; a near return -- a leg that has just
    appeared -- is never erased, which is how the symmetric median denoiser failed (`memory/rejected-ideas.md`)."""
    history = np.asarray(history, np.float32)
    return np.minimum(history[:, 0], np.median(history[:, :3], axis=1)).astype(np.float32)


#: A ray is smoothed by `one_sided_gated` only past this flicker: above every range band of FROG, DROW and JRDB (2-6% of
#: consecutive readings past 0.5 m), fixed before the gated rule was read (2026-11-29).
FLICKER_GATE = 0.06


def ray_flicker(scans: NDArray, no_return_m: float = 9.999, jump_m: float = 0.5) -> NDArray:
    """Each ray's share `[N]` of consecutive valid readings `[R, N]` that move by more than `jump_m` -- the scan checker's
    measure, per ray. A sensor property a robot can read off its own scan as it runs."""
    scans = np.asarray(scans, np.float64)
    valid = (scans[1:] < no_return_m) & (scans[:-1] < no_return_m)
    jumps = (np.abs(np.diff(scans, axis=0)) > jump_m) & valid
    return jumps.sum(axis=0) / np.maximum(valid.sum(axis=0), 1)


def one_sided_gated(history: NDArray, flicker: NDArray, gate: float = FLICKER_GATE) -> NDArray:
    """`one_sided` on the rays whose `flicker` exceeds `gate`, every other ray its own reading: the rule keyed to the
    circumstance it is for, not to a dataset."""
    history = np.asarray(history, np.float32)
    return np.where(np.asarray(flicker)[None] > gate, one_sided(history), history[:, 0]).astype(np.float32)


def crop_angles(n_rays: int = CROP_RAYS) -> NDArray:
    """The crop's bearings in its own frame, symmetric about the camera: -31.5 to +31.5 deg for its 64 rays."""
    return np.radians(np.arange(n_rays) - (n_rays - 1) / 2).astype(np.float32)


def circle_angles(n_rays: int = N_RAYS) -> NDArray:
    """The full fused scan's bearings, `RAY_ANGLES`; `n_rays` is the grid's own 360."""
    if n_rays != N_RAYS:
        raise ValueError(f"the fused scan has {N_RAYS} rays, not {n_rays}")
    return RAY_ANGLES


def crop_window(centre: float, n_rays: int = CROP_RAYS) -> Tuple[NDArray, float]:
    """The `n_rays` fused rays around bearing `centre`, wrapping round the seam, and the bearing of their frame's x axis
    -- the middle of the crop -- so that ray `k` of the crop lies at `crop_angles(n_rays)[k]` in that frame. An even
    width's axis lies midway between its two middle rays, the same for 64 rays and for 66."""
    middle = int(round((centre + np.pi) / np.radians(1.0))) % N_RAYS
    rays = (middle - n_rays // 2 + np.arange(n_rays)) % N_RAYS
    frame = float(-np.pi + np.radians(middle - n_rays // 2 + (n_rays - 1) / 2))
    return rays, frame


class SixthSense_Dataset(Logging):
    """Sixth-Sense in DROW's interface: `scans`, `scan_time`, `odoms`, `det_id`, `det_wp`, `idet2iscan` (and empty
    `det_wc`, `det_wa`: it labels people alone), and `scan_id`, `time_frame` and `get_scan`, which `train.py`'s cutout
    detectors read a window of scans through. Every row is labelled.

    Parameters
    ----------
    datapath : the directory holding `<environment>/<recording>.h5`, as the Zenodo archive unpacks
    split    : `train`, `val` or `test`, of `partition`
    partition: `official` (`SIXTH_SENSE_SPLITS`, the released model's), `balanced` (no session crosses a split) or
               `geometry-balanced` (that, and every split's enclosed share balanced); `SIXTH_SENSE_PARTITIONS`. Each
               has two variants for a stalled laser (`STALL_S`, `partition_stall`): `<partition>-sanitized` drops the
               stalled rows, and refuses a stall in mid-recording, which would join its two sides across a time gap;
               `<partition>-stall-unscored` reads them and leaves them out of `det_id`, unscored
    view     : `crop`, the camera's 64 rays in its own frame; `circle`, the full scan, on the test split only; or
               `window`, the full scan with the crop's labels, every split, each row's window axis in `windows`
    labels   : `optitrack` or `sensor` (the head camera's body tracker); None takes OptiTrack on a test of `lab`
               recordings only and the tracker elsewhere (`default_labels`). The tracker's people exist inside the camera's view alone, which `camera_masks` keeps
               per row `[R, 360]` for either view
    denoise  : None, the row's own scan; `one-sided`, `one_sided` over its newest three; or `one-sided-gated`, that rule
               on the rays whose flicker over the recording exceeds `FLICKER_GATE` (`one_sided_gated`)
    time_frame_size: the scans `get_scan`'s window holds by default, DROW's `time_frame_size`
    crop_rays: the crop's width, `CROP_RAYS`; LFE reads 66, one ray more each side, for its network's multiple of 6.
               360 is the whole circle in the camera's frame, the crop its middle rays and each history scan turned
               onto the row's frame by the pose, as the crop's are -- what the third parties train on to read the
               circle the way TAKHeLiPeD's memory does (owner, 2026-12-19)
    label_rays: the width the labels are kept to, by the crop's own rule; `crop_rays` when None. With `crop_rays=360`
               it is the crop's, so the circle carries exactly the crop's labels and the loss can keep to their window
    """

    def __init__(self, datapath: Union[Path, str] = _DATASET_PATH, split: str = "train", view: str = "crop",
                 verbose: bool = True, labels: Optional[str] = None, denoise: Optional[str] = None,
                 partition: str = "official", time_frame_size: int = 5, crop_rays: int = CROP_RAYS,
                 label_rays: Optional[int] = None):
        Logging.__init__(self, verbose)
        self.time_frame = time_frame_size
        if view not in ("crop", "circle", "window"):
            raise ValueError(f"view is 'crop', 'circle' or 'window', not {view!r}")
        if view == "circle" and split != "test":
            raise ValueError("the full circle is labelled only on the test recording (OptiTrack); training and val "
                             "read the camera's crop")
        source_partition, stall = partition_stall(partition)
        names = SIXTH_SENSE_PARTITIONS[source_partition][split]
        self.filenames = [Path(datapath) / name.split("_20")[0] / f"{name}.h5" for name in names]
        missing = [str(f) for f in self.filenames if not f.exists()]
        if missing:
            raise FileNotFoundError(f"Sixth-Sense recordings missing: {missing[:3]}... -- download and unpack Zenodo "
                                    "10.5281/zenodo.14936069 there (memory/commands.md)")
        if denoise not in (None, "one-sided", "one-sided-gated"):
            raise ValueError(f"denoise is None, 'one-sided' or 'one-sided-gated', not {denoise!r}")
        if labels not in (None, "optitrack", "sensor"):
            raise ValueError(f"labels is 'optitrack' or 'sensor', not {labels!r}")
        source = labels or default_labels(split, names)
        self.scans, self.scan_time, self.odoms, self.offsets, self.camera_masks = [], [], [], [], []
        self.det_id, self.det_wp, self.idet2iscan = [], [], []
        #: Each recording's window axes `[R]`, the bearing of the crop frame's x axis in the sensor frame, on the `window`
        #: view alone; None on the others, whose frames have no window to keep to.
        self.windows: Optional[List[NDArray]] = [] if view == "window" else None
        #: Each recording's rows as rows of its file's labels `[R]`: all of them but where a stall was dropped.
        self.rows: List[NDArray] = []
        #: Each recording's stalled label rows, counted; None as released, where no stall is looked for.
        self.stalled: Optional[List[int]] = None if stall == "keep" else []
        for path in self.filenames:
            with h5py.File(path, "r") as f:
                history = f["scan_virtual_history"]
                if denoise is None:
                    fused = np.asarray(history[:, 0, :], np.float32)       # the row's own scan
                elif denoise == "one-sided":
                    fused = one_sided(history[:, :3, :])
                else:
                    fused = one_sided_gated(history[:, :3, :], ray_flicker(np.asarray(history[:, 0, :], np.float32)))
                mask = np.asarray(f["camera_fov_mask"][:])
                offset = label_offset(mask, f["tf_azure_kinect_depth_camera_link_wrt_base_link"][:])
                base = np.asarray(f["tf_base_link_wrt_odom"][:], np.float64)
                presence = np.asarray(f[f"humans_presence_{source}"][:])
                distance = np.asarray(f[f"humans_distance_{source}"][:])
                raw_stall = None if stall == "keep" else stalled_raw_rows(f)
            # The scan of label row i is fused from raw row i + offset.
            stalled = np.zeros(len(fused), bool) if raw_stall is None else \
                raw_stall[np.minimum(np.arange(len(fused)) + offset, len(raw_stall) - 1)]
            kept = np.flatnonzero(~stalled) if stall == "drop" else np.arange(len(fused))
            if not len(kept):
                raise ValueError(f"every row of {path.stem} is stalled")
            if np.any(np.diff(kept) != 1):
                raise ValueError(f"{path.stem} stalls in mid-recording: dropping its rows would join the rows either side "
                                 "across a time gap; read it `-stall-unscored`")
            fused, mask, presence, distance = fused[kept], mask[kept], presence[kept], distance[kept]
            rows = len(kept)
            raw = np.minimum(kept + offset + ODOMETRY_LAG, len(base) - 1)
            yaw = 2 * np.arctan2(base[raw, 5], base[raw, 6])
            people = [ray_people(presence[i], distance[i]) for i in range(rows)]
            if view == "circle":
                scans = fused
            else:
                windows = [crop_window(c, crop_rays) for c in mask_centre(mask)]
                frames = np.array([frame for _, frame in windows])
                half = np.radians((label_rays or crop_rays) / 2)
                people = [p[np.abs(_wrap(p[:, 1] - frame)) <= half] for p, frame in zip(people, frames)]
            if view == "crop":
                scans = np.stack([fused[i, rays] for i, (rays, _) in enumerate(windows)])
                people = [np.stack([p[:, 0], _wrap(p[:, 1] - frame)], 1) for p, frame in zip(people, frames)]
                yaw = yaw + frames
            elif view == "window":
                scans = fused
                self.windows.append(frames.astype(np.float32))
            odom = np.zeros(rows, dtype=[("eq", np.uint32), ("t", np.float32), ("xya", np.float32, 3)])
            odom["eq"], odom["t"] = kept, kept / RATE_HZ
            odom["xya"] = np.stack([base[raw, 0], base[raw, 1], np.unwrap(yaw)], 1)
            self.scans.append(scans)
            self.scan_time.append((kept / RATE_HZ).astype(np.float32))
            self.odoms.append(odom)
            self.offsets.append(offset)
            self.camera_masks.append(mask.astype(bool))
            scored = np.flatnonzero(~stalled[kept])                       # every row unless `-stall-unscored` left some out
            self.det_id.append(scored.astype(np.uint32))
            self.det_wp.append([people[k] for k in scored])
            self.idet2iscan.append({d: int(k) for d, k in enumerate(scored)})
            self.rows.append(kept)
            if self.stalled is not None:
                self.stalled.append(int(stalled.sum()))
        self.det_wc = [[np.zeros((0, 2))] * len(ids) for ids in self.det_id]
        self.det_wa = [[np.zeros((0, 2))] * len(ids) for ids in self.det_id]
        self.scan_id = [np.arange(len(s), dtype=np.uint32) for s in self.scans]
        self._print(f"Sixth-Sense {split} ({view}): {len(self.filenames)} recordings, {sum(len(s) for s in self.scans)} "
                    f"scans, {sum(len(p) for d in self.det_wp for p in d)} labels ({source}); label offsets {self.offsets}"
                    + ("" if self.stalled is None else f"; stalled rows {self.stalled} ({stall})"))

    def get_scan(self, sequence_id: int, scan_id: int, time_window: int, dtime: int = 1) -> Tuple[NDArray, NDArray]:
        """A (scans, odoms) window of `time_window` scans ending at `scan_id`, `dtime` apart, clamped at the start of the
        recording: `DROW_Dataset.get_scan`, which the cutout detectors read their history through."""
        idx = np.clip(scan_id - dtime * np.arange(time_window - 1, -1, -1), 0, scan_id)
        return self.scans[sequence_id][idx], self.odoms[sequence_id][idx]

    def scored_rows(self, s: int) -> NDArray:
        """Recording `s`'s scored rows as rows of its file's labels, in `det_wp`'s order: what a reader of the raw file
        -- the authors' model -- needs to line its outputs up with these labels."""
        return self.rows[s][[self.idet2iscan[s][d] for d in range(len(self.det_id[s]))]]
