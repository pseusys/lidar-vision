"""
JRDB's merged 2D laser, read the way DR-SPAAM reads it.

The JackRabbot Dataset and Benchmark (JRDB) was recorded at Stanford with a JackRabbot robot carrying a front and a
rear laser 0.30 m above its base.

  Martin-Martin, Rezatofighi et al.
  "JRDB: A Dataset and Benchmark of Egocentric Robot Visual Perception of Humans in Built Environments"
  IEEE TPAMI, 2021 -- arXiv:1910.11792 -- https://jrdb.erc.monash.edu/

The laser exists only in JRDB's rosbags. `utils/extract_jrdb.py` reads them once and writes DROW's per-recording format
under `<datapath>/<split>/`, which this class reads: `<recording>.bag.csv` (scan id, seconds from the first scan, 1,091
ranges), `.bag.odom2` (the wheels' pose at each scan) and `.bag.wp` (every label of the frame nearest each scan, as
range and bearing in the laser's frame). Where the files come from, and the measurements behind each choice, is
`memory/data-model.md`.

Three things follow DR-SPAAM, so a number here is scored the way its published JRDB numbers are:

  - the scan is the robot's merged `segway/scan_multi`, on DR-SPAAM's grid `linspace(-pi, pi, 1091)`;
  - the split: DR-SPAAM's 10 test recordings, and its 17 training ones less the three held out as val here;
  - **a label is ground truth only if the laser sees it**: more than five returns within 0.4 m of its centre. The rest
    are dropped before anything reads them, which is how DR-SPAAM's evaluation treats them -- never a miss, and a
    detection beside one is a false positive.

The same files written from a knee-height slice of the Velodynes instead (`utils/extract_jrdb_knee.py`) are read the
same way, from `KNEE_SLICE_PATH` and with Li2Former's visibility rule.

Every scan is labelled except where the label stream (14.8 Hz) falls behind the laser's (15.0 Hz), so `idet2iscan`
maps each annotation to its own scan.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
from numpy import arange, clip, float32, loadtxt, uint32
from numpy.typing import NDArray

from ..utils.file_utils import JRDB_DATA_PATH
from ..utils.generic_utils import Logging

_DATASET_PATH = Path(__file__).parent.parent / JRDB_DATA_PATH

N_BEAMS = 1091
#: The driver's `range_max`. `scan_multi` writes a missing return as 26.0 m, past it, and that marker is no return.
JRDB_RANGE_LIMIT_M = 25.0
#: A label is ground truth with **more than** this many returns within `VISIBLE_RADIUS_M` of its centre: DR-SPAAM's
#: `min_close_points` and `person_radius_small` for JRDB.
VISIBLE_MIN_RETURNS = 5
VISIBLE_RADIUS_M = 0.4
#: DR-SPAAM's JRDB training calls a beam background only beyond this distance of every label, seen or not: its
#: `person_radius_large`. Nearer, a beam that is not a seen person's is ignored (`train.py`'s `jrdb_targets`).
BACKGROUND_BEYOND_M = 0.8
#: Where `utils/extract_jrdb_knee.py` writes the `knee-slice` partition: this split read from a 10 cm band at knee height
#: of the two Velodynes instead of the 2D lasers, which is Li2Former's JRDB input.
KNEE_SLICE_PATH = _DATASET_PATH / "knee-slice"
#: Li2Former ignores a label under four points of that slice: ground truth there has more than three returns near it.
KNEE_VISIBLE_MIN_RETURNS = 3

#: DR-SPAAM's split of JRDB's 27 training recordings, the only ones with a laser: its 10 test recordings, and its 17
#: training ones less three held out as val (decided 2026-11-14) -- an outdoor, a crowded and a meeting-room one.
JRDB_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": ("packard-poster-session-2019-03-20_2", "clark-center-intersection-2019-02-28_0", "huang-lane-2019-02-12_0",
              "cubberly-auditorium-2019-04-22_0", "tressider-2019-04-26_2", "jordan-hall-2019-04-22_0",
              "clark-center-2019-02-28_1", "gates-basement-elevators-2019-01-17_1", "stlc-111-2019-04-19_0",
              "tressider-2019-03-16_0", "huang-basement-2019-01-25_0", "nvidia-aud-2019-04-18_0",
              "hewlett-packard-intersection-2019-01-24_0", "bytes-cafe-2019-02-07_0"),
    "val": ("memorial-court-2019-03-16_0", "forbes-cafe-2019-01-22_0", "svl-meeting-gates-2-2019-04-08_0"),
    "test": ("packard-poster-session-2019-03-20_1", "gates-to-clark-2019-02-28_1", "packard-poster-session-2019-03-20_0",
             "tressider-2019-03-16_1", "clark-center-2019-02-28_0", "svl-meeting-gates-2-2019-04-08_1",
             "meyer-green-2019-03-16_0", "gates-159-group-meeting-2019-04-03_0", "huang-2-2019-01-25_0",
             "gates-ai-lab-2019-02-08_0"),
}


def jrdb_laser_angles(n_beams: int = N_BEAMS) -> NDArray:
    """DR-SPAAM's beam grid for JRDB's merged scan: `n_beams` bearings from -pi to pi, both ends included, in float32
    as DR-SPAAM builds it and as every other dataset's grid is -- a float64 grid reaches stage 2's first convolution.

    The recorded grid runs from -179.909 to +179.909 deg; DR-SPAAM's differs from it by at most 0.09 deg at the ends."""
    return np.linspace(-np.pi, np.pi, n_beams, dtype=np.float32)


def returns_near(ranges: NDArray, angles: NDArray, people: NDArray, radius_m: float = VISIBLE_RADIUS_M) -> NDArray:
    """How many of the scan's returns lie within `radius_m` of each row of `people` (range, bearing).

    A reading past `JRDB_RANGE_LIMIT_M` is the missing-return marker, not a return. Counted, the ring of 26.0 m markers
    made 25 test labels past 25 m "seen"; DR-SPAAM's code, reading the same recorded ranges, would count them too."""
    people = np.asarray(people, np.float64).reshape(-1, 2)
    if not len(people):
        return np.zeros(0, np.int64)
    real = np.asarray(ranges) <= JRDB_RANGE_LIMIT_M
    ranges, angles = np.asarray(ranges)[real], np.asarray(angles)[real]
    points = np.stack([ranges * np.cos(angles), ranges * np.sin(angles)], 1)
    centres = np.stack([people[:, 0] * np.cos(people[:, 1]), people[:, 0] * np.sin(people[:, 1])], 1)
    return (np.sqrt(((centres[:, None, :] - points[None, :, :]) ** 2).sum(-1)) < radius_m).sum(1)


def visible_people(ranges: NDArray, angles: NDArray, people: NDArray, radius_m: float = VISIBLE_RADIUS_M,
                   min_returns: int = VISIBLE_MIN_RETURNS) -> NDArray:
    """The rows of `people` (range, bearing) with more than `min_returns` of the scan's returns within `radius_m`."""
    people = np.asarray(people, np.float64).reshape(-1, 2)
    return people[returns_near(ranges, angles, people, radius_m) > min_returns] if len(people) else people


class JRDB_Dataset(Logging):
    """JRDB's merged laser in DROW's interface: `scans`, `scan_time`, `odoms`, `det_id`, `det_wp`, `idet2iscan`.

    `det_hidden` holds, per annotation, the labels the visibility rule drops: never ground truth, but DR-SPAAM's JRDB
    training ignores the beams beside them rather than calling them background, and that needs to know where they are.

    Parameters
    ----------
    datapath            : the directory holding one subdirectory per split, as `utils/extract_jrdb.py` writes it
    split               : `train`, `val` or `test` (`JRDB_SPLITS`)
    time_frame_size     : how many scans `get_scan` hands a temporal detector, `DROW_Dataset`'s parameter
    visible_radius_m    : how near a return has to be to a label's centre to count for it
    visible_min_returns : a label is ground truth with more than this many such returns
    """

    TIME_FRAME = 5
    N_BEAMS = N_BEAMS
    LASER_MIN_ANGLE = -np.pi
    LASER_MAX_ANGLE = np.pi
    LASER_INCREMENT = 2 * np.pi / (N_BEAMS - 1)

    def __init__(self, datapath: Union[Path, str] = _DATASET_PATH, split: str = "train", verbose: bool = True,
                 time_frame_size: int = TIME_FRAME, visible_radius_m: float = VISIBLE_RADIUS_M,
                 visible_min_returns: int = VISIBLE_MIN_RETURNS):
        Logging.__init__(self, verbose)
        directory = Path(datapath) / split
        csv_files = sorted(directory.glob("*.bag.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No JRDB recordings in {directory}: unpack the archives with utils/unpack_jrdb.py, "
                                    "then write the splits with utils/extract_jrdb.py (memory/commands.md).")
        self.time_frame = time_frame_size
        self.filenames = [str(f)[:-len(".csv")] for f in csv_files]
        angles = jrdb_laser_angles()

        # Lists, not object arrays: recordings of equal length would fold an object array into one 2-D block.
        self.scan_id, self.scan_time, self.scans = (list(column) for column in zip(*(self._load_scan(f + ".csv") for f in self.filenames)))
        self.odoms = [self._load_odom(f + ".odom2") for f in self.filenames]

        det_id, det_wp, self.det_hidden, self.idet2iscan = [], [], [], []
        for scan_id, scans, name in zip(self.scan_id, self.scans, self.filenames):
            ids, people = self._load_det(name + ".wp")
            row = {int(s): i for i, s in enumerate(scan_id)}
            seen = [returns_near(scans[row[i]], angles, p, visible_radius_m) > visible_min_returns for i, p in zip(ids, people)]
            det_id.append(ids)
            det_wp.append([p[keep] for p, keep in zip(people, seen)])
            self.det_hidden.append([p[~keep] for p, keep in zip(people, seen)])
            self.idet2iscan.append({d: row[i] for d, i in enumerate(ids)})
        self.det_id = det_id
        self.det_wp = det_wp
        self.det_wc = [[np.zeros((0, 2))] * len(ids) for ids in det_id]
        self.det_wa = [[np.zeros((0, 2))] * len(ids) for ids in det_id]
        self._print(f"JRDB {split}: {len(self.filenames)} recordings, {sum(len(s) for s in self.scans)} scans, "
                    f"{sum(len(p) for d in det_wp for p in d)} labels the laser sees")

    @staticmethod
    def _load_scan(fname: str) -> Tuple[NDArray, NDArray, NDArray]:
        data = loadtxt(fname, delimiter=",", ndmin=2)
        return data[:, 0].astype(uint32), data[:, 1].astype(float32), data[:, 2:].astype(float32)

    @staticmethod
    def _load_odom(fname: str) -> NDArray:
        data = loadtxt(fname, delimiter=",", ndmin=2)
        odom = np.zeros(len(data), dtype=[("eq", uint32), ("t", float32), ("xya", float32, 3)])
        odom["eq"], odom["t"], odom["xya"] = data[:, 0], data[:, 1], data[:, 2:5]
        return odom

    @staticmethod
    def _load_det(fname: str) -> Tuple[NDArray, List[NDArray]]:
        ids, people = [], []
        with open(fname) as f:
            for line in f:
                scan, labels = line.split(",", 1)
                ids.append(int(scan))
                people.append(np.asarray(json.loads(labels), np.float64).reshape(-1, 2))
        return np.asarray(ids, uint32), people

    def get_scan(self, sequence_id: int, scan_id: int, time_window: int, dtime: int = 1) -> Tuple[NDArray, NDArray]:
        """`time_window` scans and their odometry ending at `scan_id`, `dtime` scans apart, the first repeated where the
        recording is shorter: `DROW_Dataset.get_scan`, which `train.py` and `evaluate.py` call."""
        idx = clip(scan_id - dtime * arange(time_window - 1, -1, -1), 0, scan_id)
        return self.scans[sequence_id][idx], self.odoms[sequence_id][idx]
