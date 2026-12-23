"""
This file is totally based on research papaer about DROW.
Here the link to the paper can be found:
https://arxiv.org/abs/1603.02636
The utility functions present here can be found in paper's GitHub:
https://github.com/VisualComputingInstitute/DROW/blob/master/v2/utils/__init__.py
"""

from collections import defaultdict

from scipy.ndimage import maximum_filter
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

from numpy import stack, zeros, arctan, arctan2, square, add, sin, cos, logical_not, concatenate, linspace, sum, mean, argmin, argsort, array, asarray, diff, where, full_like, arange, clip, unique, radians, float32, float64, int64, uint32, nan, isfinite, c_, r_, floor, hypot
from numpy.typing import NDArray

from cv2 import GaussianBlur

laser_measures = 450
laser_increment = radians(0.5)
laser_FoV = (laser_measures - 1) * laser_increment
laser_minimum = -laser_FoV * 0.5
laser_maximum = laser_FoV * 0.5

#: The rewrite every baseline number here was measured with: a non-finite reading read as 10 m, FROG's annotation limit.
LEGACY_MISSING_RETURN_M = 10.0


def legacy_missing_returns(dataset, missing_return_m: float = LEGACY_MISSING_RETURN_M):
    """Every non-finite reading of every sequence in `dataset.scans` rewritten to `missing_return_m`, in place; returns `dataset`.

    The baselines' preprocessing, applied where their harness loads FROG, ahead of both the cutouts and the training labels,
    which read the same scans. The loader hands back raw readings, which the three-horizon detector sanitises itself. A
    finite no-return encoding is left alone: FROG's train/val file writes one as 61.0 m (`memory/noise-structure.md`).
    """
    for scans in dataset.scans:
        scans[~isfinite(scans)] = missing_return_m
    return dataset


def cutout(scans, odoms, number, win_sz=1.66, thresh_dist=1, nsamp=48, UNK=29.99, laserIncrement=laser_increment,
           first=0):
    """
    Build cutout features for all beams in a single vectorised pass.

    Args:
    - scans: (T, N) range scans; index -1 is the current time.
    - odoms: sequence of T odometry dicts with an 'xya' field.
    - number: number of beams (N_beams) to process.
    - first: the first of them; each beam's window still reads the whole scan, so beams `first` to `first + number`
      come out as they would from all N -- what training on Sixth-Sense's camera window feeds the network.

    Returns: (number, T, nsamp) float32 array.
    """
    T, N = scans.shape
    out = zeros((number, T, nsamp), float32)

    # Per-beam depth from the current scan and angular half-width in beam indices.
    z  = scans[-1, first:first + number].astype(float32)   # (number,)
    hw = arctan(0.5 * win_sz / z) / laserIncrement    # (number,)

    ibeam  = arange(first, first + number, dtype=float32)  # (number,)
    t_samp = linspace(0.0, 1.0, nsamp, dtype=float32)  # (nsamp,) interpolation knots

    for t in range(T):
        # Rotation-only odometry correction (same design choice as original DROW).
        raw_a  = float(odoms[t]["xya"][2] - odoms[-1]["xya"][2])
        odom_a = float(arctan2(sin(raw_a), cos(raw_a)))     # wrapped: a turn across +-pi is small, not ~2 pi
        shift  = odom_a / laserIncrement

        # Window [start, end] for every beam simultaneously.       (number,)
        start = (ibeam - hw - shift).round().astype(int)
        end   = (ibeam + hw - shift).round().astype(int)

        # Linear interpolation — matches cv2.INTER_LINEAR used in the original
        # DROW reference implementation (github.com/VisualComputingInstitute/DROW).
        frac    = start[:, None] + (end - start)[:, None] * t_samp[None, :]  # (number, nsamp)
        idx_lo  = frac.astype(int)                     # floor
        idx_hi  = idx_lo + 1
        alpha   = (frac - idx_lo).astype(float32)      # fractional weight for hi

        scan_t  = scans[t].astype(float32)
        lo_oob  = (idx_lo < 0) | (idx_lo >= N)
        hi_oob  = (idx_hi < 0) | (idx_hi >= N)
        lo_val  = scan_t[clip(idx_lo, 0, N - 1)]
        hi_val  = scan_t[clip(idx_hi, 0, N - 1)]

        windows = lo_val * (1.0 - alpha) + hi_val * alpha      # bilinear

        # OOB handling: one valid neighbour → use it; both OOB → UNK.
        windows[lo_oob & ~hi_oob] = hi_val[lo_oob & ~hi_oob]
        windows[~lo_oob & hi_oob] = lo_val[~lo_oob & hi_oob]
        windows[lo_oob & hi_oob]  = UNK

        # Clip to depth tunnel, centre around each beam's own range, and
        # normalise into [-1, 1] by the tunnel half-depth — matches the
        # official DR-SPAAM-Detector's scans_to_cutout() ("centered" branch:
        # ct = (ct - dists) / window_depth). A no-op when thresh_dist=1
        # (DROW's own published weights), but required when thresh_dist!=1
        # (e.g. DR-SPAAM's published weights use window_depth=0.5).
        z_col         = z[:, None]
        windows       = clip(windows, z_col - thresh_dist, z_col + thresh_dist)
        windows      -= z_col
        windows      /= thresh_dist

        out[:, t, :] = windows

    return out


# Convert it to flat `x`, `y`, `probs` arrays and an extra `frame` array,
# which is the index they had in the first place.
def _deep2flat(dets):
    all_x, all_y, all_p, all_frames = [], [], [], []
    for i, ds in enumerate(dets):
        for (x, y, p) in ds:
            all_x.append(x)
            all_y.append(y)
            all_p.append(p)
            all_frames.append(i)
    # An all-empty sweep (e.g. a threshold strict enough to keep zero
    # detections) must still return a (0, 4) det_p, not array([]) (0,) —
    # _process_detections's det_p[:, 1:] assumes 2 dimensions unconditionally.
    p_arr = array(all_p) if all_p else zeros((0, 4), dtype=float32)
    return array(all_x), array(all_y), p_arr, array(all_frames)


def _prec_rec_2d(det_scores, det_coords, det_frames, gt_coords, gt_frames, gt_radii):
    """ Computes full precision-recall curves at all possible thresholds.

    Arguments:
    - `det_scores` (D,) array containing the scores of the D detections.
    - `det_coords` (D,2) array containing the (x,y) coordinates of the D detections.
    - `det_frames` (D,) array containing the frame number of each of the D detections.
    - `gt_coords` (L,2) array containing the (x,y) coordinates of the L labels (ground-truth detections).
    - `gt_frames` (L,) array containing the frame number of each of the L labels.
    - `gt_radii` (L,) array containing the radius at which each of the L labels should consider detection associations.
                      This will typically just be an np.full_like(gt_frames, 0.5) or similar,
                      but could vary when mixing classes, for example.

    Returns: (recs, precs, threshs)
    - `threshs`: (D,) array of sorted thresholds (scores), from higher to lower.
    - `recs`: (D,) array of recall scores corresponding to the thresholds.
    - `precs`: (D,) array of precision scores corresponding to the thresholds.
    """
    # This means that all reported detection frames which are not in ground-truth frames
    # will be counted as false-positives.
    frames = unique(r_[det_frames, gt_frames])

    det_accepted_idxs = defaultdict(list)
    tps = zeros(len(frames), dtype=uint32)
    fps = zeros(len(frames), dtype=uint32)
    fns = array([sum(gt_frames == f) for f in frames], dtype=uint32)

    precs = full_like(det_scores, nan)
    recs = full_like(det_scores, nan)
    threshs = full_like(det_scores, nan)

    indices = argsort(det_scores, kind='mergesort')  # mergesort for determinism.
    for i, idx in enumerate(reversed(indices)):
        frame = det_frames[idx]
        iframe = where(frames == frame)[0][0]  # Can only be a single one.

        # Accept this detection
        dets_idxs = det_accepted_idxs[frame]
        dets_idxs.append(idx)
        threshs[i] = det_scores[idx]

        dets = det_coords[dets_idxs]

        gts_mask = gt_frames == frame
        gts = gt_coords[gts_mask]
        radii = gt_radii[gts_mask]

        if len(gts) == 0:  # No GT, but there is a detection.
            fps[iframe] += 1
        else:              # There is GT and detection in this frame.
            not_in_radius = radii[:, None] < cdist(gts, dets)  # -> ngts x ndets, True (=1) if too far, False (=0) if may match.
            igt, idet = linear_sum_assignment(not_in_radius)

            tps[iframe] = sum(logical_not(not_in_radius[igt, idet]))  # Could match within radius
            fps[iframe] = len(dets) - tps[iframe]  # NB: dets is only the so-far accepted.
            fns[iframe] = len(gts) - tps[iframe]

        tp, fp, fn = sum(tps), sum(fps), sum(fns)
        precs[i] = tp/(fp+tp) if fp+tp > 0 else nan
        recs[i] = tp/(fn+tp) if fn+tp > 0 else nan

    return recs, precs, threshs


# Default operating points for false_positive_rate(). 0.3 is LFE-PPN's own
# published objectness threshold, so it is the one an author would deploy at;
# 0.9 is "the detector is nearly certain", where a phantom is least excusable.
FP_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


MAX_LINKED_INTERVAL_S = 0.5     # a longer gap is a recording pause, not a frame interval (FROG's own SESSION_GAP_S)


def frame_period_s(times):
    """Seconds per frame of a dataset: elapsed time over frames, inside each recording, pooled over them.

    **Not the median interval.** FROG's recorder stamps scans in bunches -- 38 ms, 38 ms, then under 0.1 ms -- so a median reads
    26.2 Hz where the sensor delivers a scan every 25 ms, which made every figure quoted per second 1.53x low and the real-time
    budget 38.2 ms where it is really 25 ms (`memory/interpreting-evaluation.md`).

    `times` is one array of scan timestamps per recording. Intervals that are negative, or longer than `MAX_LINKED_INTERVAL_S`,
    are dropped rather than averaged in: a recording pause is not a frame interval. Returns `None` when nothing is left, rather
    than inventing a rate.
    """
    usable = [diff(asarray(t, dtype=float64)) for t in times if len(t) > 1]
    if not usable:
        return None
    intervals = concatenate(usable)
    linked = intervals[(intervals > 0) & (intervals <= MAX_LINKED_INTERVAL_S)]
    return float(mean(linked)) if len(linked) else None


def false_positive_rate(det_scores, det_frames, n_frames,
                        frame_period_s=None, thresholds=FP_THRESHOLDS):
    """False positives per frame, per second, and the share of frames carrying
    at least one -- on an evaluation split that contains no annotated people.

    **Why this exists rather than an AUC.** On a person-free split wp-AUC is
    undefined, not merely low: with no true positives, precision is 0 at every
    threshold and recall has no denominator. Reporting "AUC" there would name
    something the number is not, which this project has already paid for once
. Every detection is a false positive by construction, so a
    count is both well-defined and the quantity a deployment actually feels.

    Arguments:
    - `det_scores` (D,) confidence of each of the D detections.
    - `det_frames` (D,) frame index of each detection. Only used to count how
      many *distinct* frames carry a false positive.
    - `n_frames` the number of frames evaluated, including the ones that
      produced no detection at all -- passing only the frames that fired is the
      easy way to turn a good result into a terrible one.
    - `frame_period_s` seconds per frame, for the per-second figure. Take it
      from this module's `frame_period_s`, which averages the linked intervals
      -- FROG's *median* interval is 1/26.2 s where its real rate is 40 Hz.
      `None` leaves `fp_per_s` as nan rather than inventing a rate.
    - `thresholds` operating points to report. A single number here would be a
      choice presented as a measurement; a sweep lets the reader pick.

    Returns a dict with `n_frames`, `frame_period_s`, `duration_s`, and
    `per_threshold`: {threshold: {fp, fp_per_frame, fp_per_s, frames_with_fp,
    frame_fp_rate}}.

    `duration_s` is `n_frames * frame_period_s`, deliberately -- not the span
    between the first and last timestamp. The scored frames need not be
    contiguous (`transferred`'s person-free frames are interleaved with
    populated ones the split drops), so a span would bill the gaps to the
    detector and understate its rate.
    """
    det_scores = array(det_scores, dtype=float32).ravel()
    det_frames = array(det_frames, dtype=int64).ravel()
    if len(det_scores) != len(det_frames):
        raise ValueError(
            f"det_scores has {len(det_scores)} entries but det_frames has "
            f"{len(det_frames)}; they index the same detections."
        )
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}.")

    duration_s = n_frames * frame_period_s if frame_period_s else float(nan)

    per_threshold = {}
    for thresh in thresholds:
        keep = det_scores >= thresh
        n_fp = int(keep.sum())
        frames_with_fp = int(len(unique(det_frames[keep]))) if n_fp else 0
        per_threshold[float(thresh)] = {
            "fp":             n_fp,
            "fp_per_frame":   n_fp / n_frames,
            "fp_per_s":       n_fp / duration_s if duration_s == duration_s else float(nan),
            "frames_with_fp": frames_with_fp,
            "frame_fp_rate":  frames_with_fp / n_frames,
        }

    return {
        "n_frames":       int(n_frames),
        "frame_period_s": frame_period_s,
        "duration_s":     duration_s,
        "per_threshold":  per_threshold,
    }


# Same but slightly different for the ground-truth.
def _deep2flat_gt(gts, radius):
    all_x, all_y, all_r, all_frames = [], [], [], []
    for i, gt in enumerate(gts):
        for (r, phi) in gt:
            x, y = project_cartesian_from_polar(r, phi)
            all_x.append(x)
            all_y.append(y)
            all_r.append(radius)
            all_frames.append(i)
    return array(all_x), array(all_y), array(all_r), array(all_frames)


def laser_angles(N):
    # dtype=float32 matters at scale: linspace() defaults to float64, and
    # every downstream Cartesian conversion built from these angles (e.g.
    # evaluate_auc()'s vote-decoding step) silently promotes float32 scan
    # data to float64 as a result -- invisible on DROW's ~2.4k-frame test
    # set (~9MB) but a real 595MB allocation on FROG's ~108k-frame train
    # split, found via an actual MemoryError there.
    return linspace(laser_minimum, laser_maximum, N, dtype=float32)


def project_cartesian_from_polar(r, phi):
    """
    Convert polar coordinates to project's Cartesian coordinate system.
    
    Project coordinate system:
    - x: left (negative) to right (positive)
    - y: back (negative) to forward (positive)  
    - phi=0: forward (positive y), increasing counterclockwise
    
    Returns: (x, y)
    """
    return r * -sin(phi), r * cos(phi)



def standard_cartesian_to_project_cartesian(x, y):
    """
    Convert standard math Cartesian coordinates to project's coordinate system.
    
    Standard math: x = r*cos(phi), y = r*sin(phi) with phi=0 along positive x.
    Project: x = r*(-sin(phi)), y = r*cos(phi) with phi=0 along positive y.
    
    This is equivalent to rotating 90° counterclockwise: (x, y) -> (-y, x)
    
    Returns: (x_proj, y_proj)
    """
    return -y, x


def _win2global(r, phi, dx, dy):
    y = r + dy
    dphi = arctan2(dx, y)  # dx first is correct due to problem geometry dx -> y axis and vice versa.
    return y / cos(dphi), phi + dphi


def swap_vote_frame(votes, angles):
    """Vote offsets `[..., N, 2]` between the beam frame DROW uses and the sensor's own Cartesian one.

    A beam at bearing `phi` points along `u = (-sin phi, cos phi)` in the project frame (`project_cartesian_from_polar`),
    and `across` is measured along `v = (-cos phi, -sin phi)`, so the two parameterisations of one offset differ by the
    rotation `[[-cos, -sin], [-sin, cos]]`. The beam's own endpoint has no `across` component, which is why the range
    does not enter and the conversion is a pure rotation: lengths are preserved and zero stays zero.

    **The matrix is its own inverse**, so this one function converts in both directions -- beam-frame `(across, along)`
    to sensor-frame `(dx, dy)` and back.
    """
    c, s = cos(angles), sin(angles)
    dx, dy = votes[..., 0], votes[..., 1]
    return stack([-c * dx - s * dy, -s * dx + c * dy], axis=-1)


def prepare_prec_rec_softmax(scans, pred_offs):
    angles = laser_angles(scans.shape[-1])[None,:]
    return project_cartesian_from_polar(*_win2global(scans, angles, pred_offs[:,:,0], pred_offs[:,:,1]))


def _vote_avg(vx, vy, p):
    return mean(vx), mean(vy), mean(p, axis=0)


def _agnostic_weighted_vote_avg(vx, vy, p):
    weights = sum(p[:,1:], axis=1)
    norm = 1.0 / sum(weights)
    return norm * sum(weights*vx), norm * sum(weights*vy), norm * sum(weights[:,None]*p, axis=0)


#: How far from the laser a vote is still gridded. Every labelled person on the four test splits stands within 20.63 m of it
#: (JRDB's farthest; DROW's 14.41, FROG's 10.0, Sixth-Sense's 5.07), so a vote beyond this is a stray one, not a person.
VOTE_REACH_M = 30.0


def votes_to_detections(xs, ys, probas, weighted_avg=False, min_thresh=1e-5, bin_size=0.1, blur_win=21, blur_sigma=2.0, x_min=-15.0, x_max=15.0, y_min=-5.0, y_max=15.0, vote_collect_radius=0.3, retgrid=False, class_weights=None):
    '''
    Convert a list of votes to a list of detections based on Non-Max suppression.

    ` `vote_combiner` the combination function for the votes per detection.
    - `bin_size` the bin size (in meters) used for the grid where votes are cast.
    - `blur_win` the window size (in bins) used to blur the voting grid.
    - `blur_sigma` the sigma used to compute the Gaussian in the blur window.
    - `x_min` the left limit for the voting grid, in meters.
    - `x_max` the right limit for the voting grid, in meters.
    - `y_min` the bottom limit for the voting grid in meters.
    - `y_max` the top limit for the voting grid in meters.
    - `vote_collect_radius` the radius use during the collection of votes assigned
      to each detection.

    A frame with a vote outside the x/y limits but within `VOTE_REACH_M` of the laser gets a grid grown by whole bins,
    on the same lattice, to cover it; a frame with every vote inside them is decoded on the grid the limits describe.

    Returns a list of tuples (x,y,probs) where `probs` has the same layout as
    `probas`.
    '''
    if class_weights is not None:
        probas = array(probas)  # Make a copy.
        probas[:, :, 1:] *= class_weights
    vote_combiner = _agnostic_weighted_vote_avg if weighted_avg is True else _vote_avg
    x_range = int((x_max-x_min)/bin_size)
    y_range = int((y_max-y_min)/bin_size)
    grid = zeros((x_range, y_range, probas.shape[2]), float32)

    vote_collect_radius_sq = vote_collect_radius * vote_collect_radius

    # Update x/y max to correspond to the end of the last bin.
    x_max = x_min + x_range*bin_size
    y_max = y_min + y_range*bin_size

    # Where we collect the outputs.
    all_dets = []
    all_grids = []

    for iscan, (x, y, probs) in enumerate(zip(xs, ys, probas)):
        # Clear the grid, for each scan its own.
        grid.fill(0)
        all_dets.append([])

        # Filter out all the super-weak votes, as they wouldn't contribute much anyways
        # but waste time.
        voters_idxs = where(sum(probs[:,1:], axis=-1) > min_thresh)[0]

        # No voters, early bail
        if not len(voters_idxs):
            if retgrid:
                all_grids.append(array(grid))  # Be sure to make a copy.
            continue

        x = x[voters_idxs]
        y = y[voters_idxs]
        probs = probs[voters_idxs]

        # Convert x/y to grid-cells.
        x_idx: NDArray[int64] = int64(floor((x-x_min)/bin_size))  # type: ignore
        y_idx: NDArray[int64] = int64(floor((y-y_min)/bin_size))  # type: ignore

        # Discard the votes outside of the window that are also beyond the laser's reach; the rest grow the window.
        mask = ((0 <= x_idx) & (x_idx < x_range) & (0 <= y_idx) & (y_idx < y_range)) | (hypot(x, y) <= VOTE_REACH_M)
        x_idx = x_idx[mask]
        x = x[mask]
        y_idx = y_idx[mask]
        y = y[mask]
        probs = probs[mask]

        frame_grid = grid
        x_below = y_below = 0
        if len(x_idx):
            x_below, y_below = max(0, -int(x_idx.min())), max(0, -int(y_idx.min()))
            x_above, y_above = max(0, int(x_idx.max()) + 1 - x_range), max(0, int(y_idx.max()) + 1 - y_range)
            if x_below or y_below or x_above or y_above:
                frame_grid = zeros((x_range + x_below + x_above, y_range + y_below + y_above, grid.shape[2]), float32)

        # Vote into the grid, including the agnostic vote as sum of class-votes.
        b_array = concatenate([sum(probs[:,1:], axis=-1, keepdims=True), probs[:,1:]], axis=-1)
        add.at(frame_grid, (x_idx + x_below, y_idx + y_below), b_array)

        # Find the maxima (NMS) only in the "common" voting grid.
        grid_all = frame_grid[:,:,0]
        if blur_win is not None and blur_sigma is not None:
            grid_all = GaussianBlur(grid_all, (blur_win,blur_win), blur_sigma)
        max_grid = maximum_filter(grid_all, size=3)
        maxima = (grid_all == max_grid) & (grid_all > 0)
        m_x, m_y = where(maxima)

        if len(m_x) == 0:
            if retgrid:
                all_grids.append(array(frame_grid))  # Be sure to make a copy.
            continue

        # Back from grid-bins to real-world locations.
        m_x = (m_x - x_below)*bin_size + x_min + bin_size/2
        m_y = (m_y - y_below)*bin_size + y_min + bin_size/2

        # For each vote, get which maximum/detection it contributed to.
        # Shape of `center_dist` (ndets, voters) and outer is (voters)
        center_dist = square(x - m_x[:,None]) + square(y - m_y[:,None])
        det_voters = argmin(center_dist, axis=0)

        # Generate the final detections by average over their voters.
        for ipeak in range(len(m_x)):
            my_voter_idxs = where(det_voters == ipeak)[0]
            my_voter_idxs = my_voter_idxs[center_dist[ipeak, my_voter_idxs] < vote_collect_radius_sq]
            # Neighbouring cells whose blurred votes tie are both maxima, and the votes all go to the nearer one: a peak left
            # with none would average nothing into a NaN detection, which every distance gate lets through.
            if not len(my_voter_idxs):
                continue
            all_dets[-1].append(vote_combiner(x[my_voter_idxs], y[my_voter_idxs], probs[my_voter_idxs,:]))

        if retgrid:
            all_grids.append(array(frame_grid))  # Be sure to make a copy.

    if retgrid:
        return all_dets, all_grids
    return all_dets


def _process_detections(det_x, det_y, det_p, det_f, wcs, was, wps, eval_r):
    # list(...) forces concatenation of the per-frame GT lists even when one
    # class is a numpy array (e.g. FROG's det_wp) and another a plain Python
    # list (FROG's always-empty det_wc/det_wa) — "+" between an array and a
    # list/array performs elementwise addition instead, which raises (or
    # silently miscomputes) whenever the per-class point counts differ.
    allgts = [list(wc) + list(wa) + list(wp) for wc, wa, wp in zip(wcs, was, wps)]
    gts_x, gts_y, gts_r, gts_f = _deep2flat_gt(allgts, radius=eval_r)
    wd_r, wd_p, wd_t = _prec_rec_2d(sum(det_p[:,1:], axis=1), c_[det_x, det_y], det_f, c_[gts_x, gts_y], gts_f, gts_r)
    gts_x, gts_y, gts_r, gts_f = _deep2flat_gt(wcs, radius=eval_r)
    wc_r, wc_p, wc_t = _prec_rec_2d(det_p[:,1], c_[det_x, det_y], det_f, c_[gts_x, gts_y], gts_f, gts_r)
    gts_x, gts_y, gts_r, gts_f = _deep2flat_gt(was, radius=eval_r)
    wa_r, wa_p, wa_t = _prec_rec_2d(det_p[:,2], c_[det_x, det_y], det_f, c_[gts_x, gts_y], gts_f, gts_r)
    gts_x, gts_y, gts_r, gts_f = _deep2flat_gt(wps, radius=eval_r)
    wp_r, wp_p, wp_t = _prec_rec_2d(det_p[:,3], c_[det_x, det_y], det_f, c_[gts_x, gts_y], gts_f, gts_r)

    return [wd_r, wd_p, wd_t], [wc_r, wc_p, wc_t], [wa_r, wa_p, wa_t], [wp_r, wp_p, wp_t]


def comp_prec_rec_softmax(scans, wcs, was, wps, pred_conf, pred_offs, eval_r=0.5, **v2d_kw):
    x, y = prepare_prec_rec_softmax(scans, pred_offs)
    detections = votes_to_detections(x, y, pred_conf, **v2d_kw)
    det_x, det_y, det_p, det_f = _deep2flat(detections)
    return _process_detections(det_x, det_y, det_p, det_f, wcs, was, wps, eval_r)


def aligned_raw_scan(scans_hist, odoms_hist, beam_spacing=laser_increment, angles=None):
    """
    Stack T raw range scans with rotation- *and* translation-corrected
    odometry alignment.

    Each historical scan is fractionally shifted along the beam axis by the
    robot's yaw change between that frame and the current frame (angular/
    beam-index correction), then has each beam's *range* adjusted by the
    robot's own translation since that frame, projected onto that beam's
    current-frame viewing direction (a first-order/linear approximation —
    valid when the translation is much smaller than the range itself, the
    same style of correction the original DROW reference's cutout-level
    `cos(odom_a)*odom_x + sin(odom_a)*odom_y` term uses, generalised here to
    the full scan). All T frames and all N beams are processed in a single
    set of vectorised NumPy operations — no Python-level loop over T or N.

    Earlier versions of this function corrected rotation only, on the
    (reasonable at T=5/~100-500ms) assumption that translation is
    negligible over such a short window — but that assumption breaks down
    for wider real-time windows (e.g. --dtime > 1, spanning seconds): a
    robot moving at any normal speed translates far enough over that span
    to matter, and DROW *has* real odometry to correct for it, unlike FROG.

    When odoms_hist contains all-zero xya fields (e.g. FROG without an odom
    file, or any stationary-robot recording) both corrections are zero and
    the output is identical to raw_scan().

    Parameters
    ----------
    scans_hist  : array-like (T, N)   raw range scans; index -1 = current
    odoms_hist  : structured ndarray (T,) from dataset.get_scan(); field "xya"
                  is a (3,) array of (x, y, theta) in world-frame coordinates —
                  verified empirically (not assumed) to be the standard
                  robotics convention: x=forward/y=left at theta=0,
                  theta CCW-positive (see library/takheliped/utils/tracking.py's
                  odom_xya_delta_to_tracker_frame(), which this mirrors).
    beam_spacing: float  angular spacing between adjacent beams in radians
                  (default: laser_increment = π/360 ≈ 0.5° for DROW)
    angles      : (N,) float, optional — real per-beam angles (phi=0 forward,
                  phi>0 left, same convention as project_cartesian_from_polar()
                  elsewhere in this module). Defaults to a symmetric FoV
                  derived from beam_spacing/N when not given (backward
                  compatible with callers that don't pass it).

    Returns
    -------
    r : ndarray (T, N, 1) float32  rotation- and translation-corrected,
        linearly interpolated
    """
    scans = array(scans_hist, dtype=float32)                    # (T, N)
    T, N = scans.shape

    # Delta-yaw per frame: how far the robot has rotated between frame t and now.
    # One vectorised subtract, wrapped to (-pi, pi] via atan2(sin, cos) — theta
    # is a real heading spanning the full range, and a naive subtraction across
    # a +/-pi crossing produces a ~2*pi-radian spurious delta (confirmed on
    # real FROG odometry: ~1% of windows cross this boundary).
    theta      = odoms_hist["xya"][:, 2].astype(float32)        # (T,)
    raw_dtheta = theta[-1] - theta                              # (T,)
    dtheta     = arctan2(sin(raw_dtheta), cos(raw_dtheta))       # (T,) wrapped
    shifts     = dtheta / float(beam_spacing)                    # (T,)

    # Fractional source indices.  aligned_t[i] = scan_t[i + shift_t]:
    # positive shift_t means the robot turned CCW between frame t and now,
    # so beam i in the current frame corresponds to a beam further LEFT in
    # the historical scan i.e. a larger index (same direction convention as
    # cutout(), which subtracts (theta_t - theta_now)/beam_spacing — the
    # negation of this). Verified empirically: a static point recorded at
    # beam 100 with the robot then turning 10 deg CCW/left must appear at
    # beam ~90 (further right) in the "now"-aligned frame — a prior version
    # of this line (theta - theta[-1], added rather than subtracted) put it
    # at beam 110 instead, the physically wrong direction.
    beam_idx = arange(N, dtype=float32)                         # (N,)
    src_idx  = beam_idx[None, :] + shifts[:, None]              # (T, N) broadcast
    src_idx  = clip(src_idx, 0.0, float(N - 1))

    # Vectorised linear interpolation across all (T, N) simultaneously.
    src_f   = src_idx.astype('int32')                           # floor index
    src_c   = clip(src_f + 1, 0, N - 1)                        # ceil index
    frac    = (src_idx - src_f).astype(float32)                 # fractional part
    t_idx   = arange(T, dtype='int32')[:, None]                 # (T, 1) for gather

    aligned = (scans[t_idx, src_f] * (1.0 - frac)
              + scans[t_idx, src_c] * frac)                     # (T, N)

    # Translation correction: subtract the robot's own displacement,
    # projected onto each beam's viewing direction, from that beam's range.
    # Moving *toward* a point (positive projection) makes it appear closer.
    if angles is None:
        half_fov = (N - 1) * float(beam_spacing) / 2.0
        angles = linspace(-half_fov, half_fov, N, dtype=float32)
    # now - t (not t - now, unlike `shifts` above): this must match
    # odom_xya_delta_to_tracker_frame()'s contract ("robot's own translation
    # since the previous step") — mixing the two sign conventions was
    # caught by an empirical check (a forward-moving robot must make a
    # straight-ahead point read *closer*, not farther) before this landed.
    dx_world = (odoms_hist["xya"][-1, 0] - odoms_hist["xya"][:, 0]).astype(float32)  # (T,)
    dy_world = (odoms_hist["xya"][-1, 1] - odoms_hist["xya"][:, 1]).astype(float32)  # (T,)
    theta_now = theta[-1]
    # Rotate the world-frame displacement into the current heading's axes,
    # then remap odometry's (forward, left) onto this module's (x=-r*sin(phi),
    # y=r*cos(phi)) convention: forward -> y, left -> -x. Mirrors
    # tracking.odom_xya_delta_to_tracker_frame() exactly (kept separate to
    # avoid a utils<->utils import for one formula; verified identical).
    local_fwd  =  cos(theta_now) * dx_world + sin(theta_now) * dy_world   # (T,)
    local_left = -sin(theta_now) * dx_world + cos(theta_now) * dy_world  # (T,)
    disp_x, disp_y = -local_left, local_fwd                              # (T,) each

    sin_a = sin(array(angles, dtype=float32))                            # (N,)
    cos_a = cos(array(angles, dtype=float32))                            # (N,)
    range_correction = disp_x[:, None] * sin_a[None, :] - disp_y[:, None] * cos_a[None, :]  # (T, N)
    aligned = clip(aligned + range_correction, 0.0, None)

    return aligned[:, :, None]                                   # (T, N, 1)


def raw_scan(scans_hist):
    """
    Stack a temporal window of *raw, unaligned* range scans — no odometry
    rotation correction, no Cartesian conversion.  Each beam's angle is fixed
    and implicit in its index, so the only channel is the raw distance.

    This is a deliberate departure from the odometry-aligned (r, x, y)
    representation used by earlier full-scan detectors in this project (and
    from DROW/DR-SPAAM, which also rotate historical scans into the current
    frame before feature extraction): no odometry input is needed at all, and
    the T-frame window becomes a trivial rotating buffer at inference time —
    evict the oldest scan, append the newest (see LiveDataset.push_measure(),
    which already does exactly this via a fixed-size collections.deque).

    Trade-off: the network gets no explicit signal compensating for the
    robot's own rotation between frames, so it must learn to tolerate (or
    exploit) that ego-motion implicitly from the raw beam stream, rather than
    seeing temporally-aligned beams. Whether that costs accuracy relative to
    the aligned (r, x, y) representation is an open empirical question —
    see RESEARCH.md.

    Parameters
    ----------
    scans_hist : array-like (T, N)  raw range scans; index -1 = current scan

    Returns
    -------
    r : ndarray (T, N, 1) float32
        Channel 0: r — raw range measurement (metres), unaligned.
    """
    scans = array(scans_hist, dtype=float32)   # (T, N)
    return scans[:, :, None]                   # (T, N, 1)
