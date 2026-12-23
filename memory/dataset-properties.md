# Dataset properties — what the data itself constrains

*keywords:* time span, temporal horizon, receptive field, how long, how fast, people move, stationary people, displacement, frame rate, Hz, annotation density, person density, phantom persistence, architecture constraints, cross-dataset, DROW vs FROG, ceiling, DROW splits, corrupt labels, rated range, dt window, 29.99 m, annotation bursts, every 5th scan, burst period, 31.5 s, supervision per chunk, class mix, wheelchair, walker, 56% not pedestrian, trained as background, jrdb_false_positives.py, false positives on no one, stitched panorama, Velodyne height, near-range structure, walker double label 0.8 m, walker places, run_t_2015-11-26-11-22-03, walker range by split, class_confusion.py --places, class_confusion.py --ranges, label_ranges, training labels by range, labelled time, range paste condition*

**Measured behaviour of the recordings, not their file formats** — the formats are in [`data-model.md`](data-model.md), model scores in [`performance-log.md`](performance-log.md).

This file exists to answer one question before an architecture is designed: **what does the data support?**
Everything here is measured with `utils/motion_analysis.py` and `utils/phantom_analysis.py`, model-free except where a detector is named.
Re-derive with the commands in [`commands.md`](commands.md); the runs are minutes, not hours.

## Bottom line: the headroom, both datasets

**How much accuracy is left on the table for a perfect temporal model, given a
static detector's output?** Everything below is an *upper bound* from
`utils/temporal_oracle.py`; the sections that follow derive it.

| | FROG / LFE-Peaks | FROG / LFE-PPN | DROW / DROW3 |
| --- | --- | --- | --- |
| static detector, as published | 65.1% AP | 69.3% AP | 66.5% AP ¹ |
| **recall now** | 75.9% | 83.8% | 63.4% |
| **recall ceiling** (interpolation bound) | **82.8%** | **88.6%** | **69.2%** |
| **headroom** | **+6.9 pp** | **+4.8 pp** | **+5.8 pp** |
| unreachable — never detected at all | 3.8% | 3.0% | 3.5% |
| false positives now, per frame ² | 1.53 | 4.15 | 0.21 |
| after a 1 s consecutive-trail filter | 1.05 (**-32%**) | 2.20 (**-47%**) | 0.11 (**-48%**) |

¹ DROW3 measures 66.5% here against the **71.7%** its own weights were published
at — an undershoot of the ordinary, innocent kind (`performance-log.md`). The
"+4.6 pp harness overshoot" this footnote described until 2026-11-04 was a
mis-citation: 61.9% matches no row of any primary source.

² On the **longest unbroken person-free run**, the subset the oracle needs to build
trajectories at all. Across *all* 72,533 person-free frames the same detectors measure
**1.39** and **3.17** — the oracle's runs are 10% (Peaks) and 31% (PPN) denser in phantoms,
because a long unbroken stretch with nobody in it is a stretch where the robot is parked
somewhere cluttered. Both figures are correct; they are not interchangeable, and an earlier
draft of this file quoted them as if they were.

**The recall headroom is ~5-7 pp, and it is remarkably stable**: three
detector/dataset pairs spanning two venues, two sensors and two frame rates all
land in the same narrow band, and all three leave 3.0-3.8% of people
categorically unreachable (never detected on any frame of their trajectory, so
no trajectory exists to reason over). That consistency is the strongest single
result in this file: it suggests ~5-7 pp is a property of *trajectory reasoning
applied to a leg-detector's output*, not of any one venue or model.

**The precision headroom is not stable and does not transfer.** LFE-PPN's
phantoms are far more removable than LFE-Peaks' (-47% against -32% at the same
filter), consistent with their different frame-to-frame persistence, and DROW3
produces 7x fewer phantoms than LFE-Peaks to begin with. Any claim of the form
"temporal filtering removes N% of false positives" is a claim about one
detector in one venue.

**Three things this bound is not.**

- **Not a promise.** It is what a *perfect* trajectory reasoner could reach given
  the static detector's existing output. A real model gets some fraction of it,
  and the only measured attempt so far — SORT — got a *negative* share of the
  recall half (it trades recall away, see `docs/RESEARCH.md` section 5.2).
- **Not a bound on accuracy in general.** It bounds what *temporal* reasoning
  adds on top of a fixed static detector. A better static detector moves every
  row, and given that stationary people are the ones being missed (below), that
  may be the larger prize.
- **Not comparable across the columns.** The three detectors sit at different
  operating points — DROW3 is far more conservative (36.6% miss, 0.21 FP/frame)
  than LFE-PPN (16.2% miss, 4.15 FP/frame) — so the venue, the model and the
  threshold are all varying at once.

**One caveat specific to DROW, and it matters for the precision row.** DROW
annotates every 5th scan, and its longest unbroken run of person-free *annotated*
frames is 16-20 frames, i.e. 8-10 s. **No phantom trail longer than the run can
be observed**, so DROW's "100% removable at a 9.5 s filter" is an artifact of the
observation window, not a finding. FROG, which annotates every scan across
unbroken 60k-frame recordings, is the only one of the two that can measure a
long trail at all — and there 47.2% of LFE-Peaks' phantoms sit on trails of 5 s
or more.

## The headline constraint: how long is the useful temporal horizon?

How far an annotated person has actually moved, in the **world** frame (odometry-compensated, so the robot's own motion is not counted as theirs), after a given elapsed time.
**A person who has moved less than ~0.5 m — less than their own width — is indistinguishable from furniture to any motion-based method**, whatever its architecture.

| elapsed | FROG: moved < 0.5 m | FROG, on the 26.2 Hz clock | DROW: moved < 0.5 m |
| --- | --- | --- | --- |
| 1 s | **52.4%** | 67.3% | 62.8% |
| 2 s | **41.4%** | 46.6% | 37.1% |
| 5 s | **32.7%** | 36.0% | 28.8% |
| 10 s | **24.0%** | 29.5% | 19.5% |
| 30 s | **13.3%** | 16.3% | *(unreliable, see below)* |

**The FROG column was restated on 2026-10-10** and the middle column is what this file carried before.
Every row was measured over too few frames: the horizon is specified in seconds and converted with the frame rate, and the rate was the median stamped interval, 26.2 Hz, where FROG's sensor delivers a scan every 25 ms — so a "1 s horizon" spanned 0.65 s of real motion (`interpreting-evaluation.md`).
The restated figures are *lower* at every horizon, because people are now given the time the row claims.
**DROW's column is not restated here**: its rate moved too, from the median's 10.0 Hz to 12.70, so its figures span 1.27x too *long* and will move upward; it is re-measured with the rest of the DROW work, because nothing on FROG depends on it.

**Three things this settles.**

**FROG's venue is 120-250 m across, and "room coordinates" means a museum floor, not a room** (measured 2026-10-27
from the odometry sidecars, `library/takheliped/include/FROG-data/*_odom.npz`). Per recording the robot covers
**670-1,260 m of path**, with pose spans of 124-165 m in x and 112-250 m in y, and a 95th-percentile radius of ~102 m
from each recording's own centre.

| recording | frames | x span | y span | path | max radius |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10-31 | 15,963 | 164.7 | 143.8 | 699.4 | 110.3 |
| 11-36 | 17,746 | 147.0 | 112.1 | 742.9 | 98.9 |
| 12-43 | 18,980 | 141.7 | 124.4 | 746.2 | 98.7 |
| 14-57 | 17,428 | 145.1 | 130.3 | 787.7 | 91.4 |
| 15-53 | 15,091 | 149.6 | 134.4 | 669.2 | 87.5 |
| 16-41 | 17,623 | 123.9 | 134.7 | 803.1 | 80.5 |
| train+val (11-36 + 12-43) | 120,396 | 144.1 | 250.2 | 1,260.6 | 154.0 |

**Why it matters, beyond description.** It decides what a spatial memory can be: a dense
person-scale grid over this extent is **~46,000 cells**, 180x the recall attention's O(P*K) cost, while tiling it with
the slots' 256 cells gives **~11 x 17 m** cells against a 0.5 m match radius. Neither is the experiment, which is why
the binding arm is run as **sparse grid slots** instead. It also qualifies every "room frame" claim in `docs/RESEARCH.md`
section 5.3: the property being exploited is that a static object keeps its world coordinate over a 150 m traversal,
which is a stronger statement than it sounds.

1. **Most of the available motion appears in the first ~5 seconds**, in both venues. The curve falls steeply to 5 s and then flattens. Horizon past that keeps paying on FROG but with sharply diminishing returns. The restatement sharpened this rather than changing it: the fall from 1 s to 5 s is now 52.4 -> 32.7% where it read 67.3 -> 36.0%.
2. **There is a hard ceiling on every motion-based method**, and it is not small: at a 10-second horizon, **about a quarter** of people on FROG have not moved a body width (24.0%, against 19.5% on DROW's un-restated clock). No architecture crosses this — it is a property of people, not of models.
3. **It is not a museum artifact.** This was the main risk to the whole premise (FROG is a science museum, where people stand and look at things). DROW is a care facility, and people there were ~8-10 pp more mobile at every horizon on the clocks both columns used at the time. **That margin is now unquantified**, since FROG's column fell by 4-15 pp and DROW's will rise; the qualitative claim — the problem survives the change of venue — rests on both venues showing the same steep-then-flat shape, which neither restatement changes.

**What a temporal window of a given size buys**, at each dataset's own rate:

| window | FROG frames (26.2 Hz; really 40 Hz) | DROW frames (10 Hz; really 12.7 Hz) | people it could possibly help with |
| --- | --- | --- | --- |
| 2 s | 52 | 20 | ~53% (FROG) / ~63% (DROW) |
| 5 s | 131 | 50 | ~64% / ~71% |
| 10 s | 262 | 100 | ~70% / ~80% |
| 30 s | 786 | 300 | ~84% / — |

**This is the argument for and against a long horizon at once.** The ceiling genuinely rises with horizon — so the horizon matters — but a feed-forward window of 262 frames x 720 beams is not a window, it is a sequence, and reaching 10 s that way is impractical. That is the case for a *recurrent* state (O(1) per frame, unbounded horizon) rather than a wider convolution, and the reason `rejected-ideas.md`'s recurrence entry is due for the re-examination its own reopening clause describes.

**Caveats, because they are load-bearing:**

- **Gate sensitivity is checked and the conclusion holds.** Trajectory association needs a gate wide enough to absorb annotation jitter; too tight and tracks shatter, which biases the statistic *toward* stationarity. Across gates of 0.4 / 0.6 / 1.0 m the 10 s figure moved 30.2 / 29.5 / 28.5% — stable, and a looser gate moves it conservatively. Only the 30 s row is materially gate-sensitive (18.7 / 16.3 / 14.5%), so quote it as "roughly an eighth" and not more precisely. *(The gate sweep was run on the 26.2 Hz clock; the restatement shifts each row down without changing the spread between gates, since the gate is in metres.)*
- **DROW cannot support a long-horizon claim.** 123 trajectories and 1,976 annotations, against FROG's 1,267 and 250,751. Its 30 s row came out *non-monotone* (median 0.94 m at 30 s against 2.44 m at 10 s) on 214 pairs — a small-sample artifact, almost certainly a couple of stationary staff. It is omitted above rather than reported. DROW supports the 1-10 s comparison and nothing longer.
- **Both are one venue each.** The agreement between them is evidence the effect is not venue-specific; it is not evidence that it is universal.

## The sharper question: how much of the miss rate can motion actually reach?

The horizon table above says how many people *move*. It does not say how many of the people a static detector **fails on** move — and those are not the same set, because **misses and stationarity turn out to be correlated, in the unhelpful direction.**

Ground-truth trajectories cross-tabulated against whether the detector found that person (Hungarian assignment at 0.5 m, the AP metric's own gate), 202,955 person-observations on `frog_16-41`:

| horizon | miss \| **stationary** | miss \| **moving** | addressable margin | recall ceiling |
| --- | --- | --- | --- | --- |
| **LFE-Peaks** | | | | |
| 1 s | 22.5% | 16.2% | 5.3% | 84.9% |
| 2 s | 23.2% | 14.8% | 7.8% | 89.1% |
| 5 s | 23.9% | 13.8% | 8.8% | 91.4% |
| 10 s | 27.0% | 15.2% | 10.6% | 91.9% |
| **LFE-PPN** | | | | |
| 1 s | 15.4% | 8.3% | 2.7% | 89.6% |
| 2 s | 16.5% | 8.0% | 4.3% | 92.3% |
| 5 s | 17.3% | 7.6% | 4.9% | 93.8% |
| 10 s | 18.9% | 8.7% | 6.1% | 94.3% |

*addressable* = share of all person-observations that are both missed **and** moving — the margin a perfect motion-based method could buy.
*ceiling* = best recall any motion-based method could reach, i.e. everything except the missed-and-stationary.

**Stationary people are 1.6-2x more likely to be missed**, consistently, across two independently-built detectors. The mechanism is not mysterious: a standing person holds their legs together and presents one blob, while a walking person shows the separated two-leg signature these detectors are built around. **The failure mode of static detection is precisely the case motion cannot address.**

**So the recall margin is 3-11 percentage points, not the 12-21% miss rate.** It does grow with horizon — 5.3 -> 10.6pp for LFE-Peaks, 2.7 -> 6.1pp for LFE-PPN between 1 s and 10 s — which is another argument for a long horizon, but it starts from a much lower base than the raw miss rate suggests.

**The distinction that keeps this from being fatal: temporal integration is not motion.** Everything above bounds methods that discriminate *by displacement*. A stationary person still produces a weak but **consistent** return, and averaging across frames raises signal-to-noise with zero motion involved. This project has already measured that effect at **3.6pp** in an architecture that provably ignores temporal ordering (`CHANGELOG.md`, the history ablations: 4.1pp total temporal contribution, only 0.5pp of it ordering). A tracker cannot do this — it sees only the detector's output, never the returns, even when it is fed every candidate down to 0.01 as this repository's SORT replay is (`../docs/RESEARCH.md` section 9.3) — so it is headroom that belongs specifically to a temporal *architecture*, and it is not bounded by the table above.

**Caveat:** the 30 s row inverts the pattern in both detectors (`miss | still` falls to 10.3% / 4.2%, `miss | moving` rises). Treat it as a selection artifact and do not quote it: a person tracked continuously for 30 s is by construction well-observed — close, unoccluded, never leaving the field of view — so the long-horizon subset is not a random sample of people.

## The saturation bound: what a *perfect* temporal model could buy

The measurement above bounds methods that discriminate by displacement. This one bounds
**anything that reasons over trajectories at all**, which is the broader and more useful
question, and it is a standard shape: an oracle/upper-bound analysis in the vocabulary of
MOT evaluation — Mostly-Tracked / Partially-Tracked / Mostly-Lost (Li, Huang & Nevatia,
*CVPR* 2009) and track-lifetime filtering.

**The framing** (decided 2026-09-10). Every annotated person is a trajectory; a perfect
temporal model follows each one, so every point on a trajectory the static detector *missed*
is potentially recoverable, and the only irrecoverable people are those never detected at
all. Symmetrically, every prediction is a trajectory; a perfect model is not fooled by
something that appears from nowhere and vanishes, so every *short* prediction trajectory is
potentially removable, and the only surviving phantoms are those producing long consecutive
trails.

Produced by `utils/temporal_oracle.py`.

### Recall side

| | current recall | **interpolation bound** | gain | never detected at all |
| --- | --- | --- | --- | --- |
| LFE-Peaks | 75.9% | **82.8%** | +6.9 pp | 3.8% |
| LFE-PPN | 83.8% | **88.6%** | +4.8 pp | 3.0% |

*Interpolation bound*: a miss counts as recoverable only if the same trajectory was detected
both **before and after** it, within 2 s. The looser *extrapolation* bound — any point on a
trajectory detected at least once, including beyond its last detection — reaches 96-97%, but
no real model extends a track into the unknown that reliably, so it is recorded and not
used.

Trajectory coverage, which is where the asymmetry lives:

| | Mostly Tracked | Partially Tracked | Mostly Lost | ML as share of observations |
| --- | --- | --- | --- | --- |
| LFE-Peaks | 54.2% | 25.1% | 20.7% | **8.0%** |
| LFE-PPN | 66.8% | 19.3% | 13.9% | **5.5%** |

**A fifth of trajectories are Mostly Lost but they carry only 8% of the observations** — the
people a static detector fails on wholesale are mostly people who were briefly visible.

### The same bound above our own detector

Produced by `utils/takheliped_oracle.py` (`checkpoints_three_horizon/oracle_ours.json`) on the FROG **`official`** test split, so it is **not comparable with the LFE rows above**, which `utils/temporal_oracle.py` measures on `balanced`.

| | current coverage | **interpolation bound** (2 s) | gain | never detected at all |
| --- | --- | --- | --- | --- |
| three-horizon stage 2 | 86.1% | **92.6%** | +6.5 pp | 0.8% |

The headroom the design proposal asked about (`docs/RESEARCH.md` section 6.1) is **+6.5 pp above our own candidates, not the +9.6 pp measured above LFE-Peaks**.
Our stage 2 misses far fewer people outright — 0.8% never detected against LFE-Peaks' 3.8% — so less is left for memory to recover.

**Stage 3 takes 17.5% of that ceiling, and pays more than it takes.**
It recovered 1,769 of the 10,080 recoverable misses, against 6,076 people stage 2 had found that it then dropped: net −3,963, coverage 86.1% → 83.5%.
The memory's +3.2 points of AP come from precision, not from recovered recall.

| bridge | recoverable | ceiling | stage 3 takes |
| --- | --- | --- | --- |
| 0.5 s | 6,310 | 90.2% | 24.2% |
| 2 s | 10,080 | 92.6% | 17.5% |
| 10 s | 13,721 | 95.0% | 13.2% |
| 60 s | 13,721 | 95.0% | 13.2% |

**Nothing is available beyond 10 s**: the 10 s and 60 s rows are identical, which matches the 90%-within-10 s finding measured above LFE-Peaks.

Two caveats, and a correction.
The figures above run ~1.2 pp below the `recall` column of the result tables (86.1 against 87.3 for stage 2, 83.5 against 84.7 for stage 3).
That was first recorded as a metric difference — the result tables sweeping a precision-recall curve — which is **wrong**.
`utils/memory_diagnosis.py` scores the same per-frame gated Hungarian coverage without linking trajectories and gets 134,196 / 153,655 = **87.3%** for stage 2 and 130,131 / 153,655 = **84.7%** for stage 3, reproducing the reported recall exactly.
The shortfall is the trajectory round-trip in this table: coverage is looked up by rounded world position, and 2,254 person-observations (1.5%) collided with another person in the same frame and were dropped or misattributed.
**Those 2,254 are not people** (found 2026-10-05): they are FROG's duplicate labels, circles that repeat another circle of the same frame in all six columns (`data-model.md`).
A lookup by position cannot tell a copy from its original, so the round-trip loses exactly them.
So prefer the diagnostic's counts for anything per-person; this table's ceilings and fractions are trajectory-level and unaffected in their ordering, and its lost/gained counts (6,076 / 2,113) agree closely with the diagnostic's independent 6,119 / 2,054.
The remaining caveat stands: this is a single threshold while AP integrates over all of them, so stage 3 losing recall at 0.3 does not contradict its higher AP.

### Precision side

Phantom trajectories on person-free frames, keyed by **longest consecutive run** (which is
what "a long consecutive trail" means, and the only reading commensurable with a
confirm-then-report rule):

| | current FP/frame | after a 1 s trail filter | after a 5 s trail filter | irreducible (trail >= 5 s) |
| --- | --- | --- | --- | --- |
| LFE-Peaks | 1.53 | 1.05 (-31.9%) | 0.72 (-52.8%) | **47.2%** |
| LFE-PPN | 4.15 | 2.20 (-47.1%) | 1.32 (-68.1%) | **31.9%** |

Both rows are on the longest unbroken run (footnote ² above), which is the only subset a
trail-length filter can be defined on.

LFE-PPN's phantoms are the more removable of the two, consistent with its lower
frame-to-frame persistence (77.6% against 88.3%) — but it starts from 2.7x as many, so it
ends worse in absolute terms whatever the filter.

### The bound, and why it is not what a tracker achieved

Putting both halves together, a perfect trajectory-reasoning system on FROG could reach
roughly **82.8% recall at 0.72 phantoms/frame** (LFE-Peaks), from 75.9% at 1.53.

Contrast that with the measured *causal* tracker (`docs/RESEARCH.md` section 5.2): SORT at `min_hits = 10`
removed 28.1% of phantoms **and gave up 5.6 pp of AP**. **The oracle improves both at once;
the tracker can only trade one for the other.** That difference — not the raw numbers — is
the case for a temporal architecture over a tracking cascade.

**Three caveats, all load-bearing:**

- **The two halves are measured on different frames** (recall on populated `balanced` test,
  precision on person-free `transferred`), so the combined figure is a bound assembled from
  two measurements, not one observed operating point.
- **This is not a bound on SORT** and an earlier draft wrongly said so. SORT additionally
  suppresses the first `min_hits - 1` frames of every surviving track, so at the same
  threshold it removes *more* phantoms while delaying every real person. The filters are not
  nested.
- **`--max-gap` must stay 0.** At 0 a trajectory breaks on any miss, so its length is its
  longest consecutive run. At 5 the same phantoms merge into 3x fewer, 3x longer
  trajectories and the filter looks far weaker than it is — an earlier run of this analysis
  made exactly that mistake and reported 8.0% where the answer is 22.9%.

## Horizon, asked of the oracle instead of displacement

The horizon table above answers *"how far has a person moved after t seconds"*, which bounds
methods discriminating **by displacement** -- its own stated scope. A trajectory reasoner is not
such a method: a stationary person still emits a weak-but-consistent return that integrates. So
the horizon question is better put to the oracle, which is agnostic to the mechanism (the framing
of 2026-09-11).

Produced by `utils/horizon_sweep.py`: one detector pass, then both axes swept analytically over
the cached tracks.

The oracle splits horizon into **three** axes; the displacement table measured only something
adjacent to the first.

| axis | question | what a model must do |
| --- | --- | --- |
| gap-bridging | how long a detection dropout must be bridgeable | *hold onto* a person temporarily lost |
| trail-length | how long a phantom must be watched before it is rejectable | *accumulate evidence against* a persistent false positive |
| trajectory duration | how long the thing reasoned about exists at all | nothing -- it caps the other two |

### The two horizons, and the ~3x gap between them

Horizon at which each half reaches 90% of its own total available benefit:

| | recall (gap-bridging) | precision (trail-length) | ratio |
| --- | --- | --- | --- |
| LFE-Peaks | **10 s** (9.1 of 9.6 pp) | **30 s** (89.7% removed) | 3x |
| LFE-PPN | **10 s** (6.4 of 6.8 pp) | **30 s** (93.9% removed) | 3x |

Full saturation: recall at 20-30 s on both detectors, precision not until 60 s.

**It is a ~3x gap, not an order of magnitude.** An earlier reading quoted 5 s against 60 s, which
mixed criteria -- 89% of the recall benefit against 100% of the precision benefit. Held to one
criterion the two horizons sit much closer together.

**And that is a simplification, not a complication.** A single ~30 s memory captures **100% of the
recall benefit and ~90% of the precision benefit**, on both detectors. Two pathways at different
time constants are *not* required by this data; proposing them on these numbers would be
over-design.

Full curves, both detectors:

| horizon | Peaks recall ceiling | PPN recall ceiling | Peaks phantoms removed | PPN phantoms removed |
| --- | --- | --- | --- | --- |
| 1 s | 81.6% | 87.5% | 31.9% | 47.1% |
| 2 s | 82.8% | 88.6% | 40.0% | 56.1% |
| 5 s | 84.4% | 89.6% | 52.8% | 68.1% |
| 10 s | 85.0% | 90.1% | 69.8% | 79.2% |
| 30 s | 85.5% | 90.5% | 89.7% | 93.9% |
| 60 s | 85.5% | 90.5% | 100% | 100% |

### Trajectory duration: the cap that makes the recall horizon stop where it does

| | median | p90 | p95 | max |
| --- | --- | --- | --- | --- |
| person trajectories | **4.9 s** | 20.4 s | 26.1 s | 67.7 s |
| phantom trails, LFE-Peaks | 0.0 s | 0.3 s | 0.8 s | 36.7 s |
| phantom trails, LFE-PPN | 0.0 s | 0.3 s | 0.5 s | 44.1 s |

1,087 ground-truth trajectories over 221,802 person-observations. The person row is ground truth,
so it is identical across detectors -- which is also a useful determinism check on the pipeline.

**The recall horizon saturates near 30 s because only 3.6% of people are still present past it.**
There is nothing left to bridge. This is a hard cap of the same kind as the 0.5 m displacement
ceiling: a property of the venue, not of any model.

**The phantom rows look like the opposite story until they are weighted by detections rather than
trajectories**, and then they invert:

| | trails >= 1 s | >= 5 s | >= 10 s | >= 30 s |
| --- | --- | --- | --- | --- |
| share of phantom *trajectories* (Peaks) | 4.2% | 1.2% | 0.5% | 0.1% |
| share of phantom *detections* (Peaks) | **67.7%** | **47.2%** | **30.2%** | **10.3%** |
| share of phantom *detections* (PPN) | **52.2%** | **31.9%** | **20.8%** | **6.1%** |

Almost every phantom *trajectory* is a single-frame flicker; almost every phantom *detection*
comes from a handful of very long-lived ones. **The thing that must be remembered longest is not a
person.**

LFE-PPN produces 4x as many phantom trajectories as LFE-Peaks (12,919 against 3,121) but a
*smaller* share of its detections on long trails -- more phantoms, flickering harder, consistent
with its lower frame-to-frame persistence (77.6% against 88.3%).

### What this constrains architecturally

**30 s at 26.2 Hz is 786 frames.** That is infeasible as a feed-forward window over 720 beams and
unremarkable as a recurrent state -- which is the recurrence argument with a number finally
attached to it, and it supersedes the vaguer "tens of seconds" phrasing used before.

**The precision half may not need sequence modelling at all.** Its phantoms are static (88.3% /
77.6% next-frame persistence at the same location) and long-lived. A spatially-indexed persistence
map -- classical background subtraction -- addresses that directly, without a 30 s sequence state.
Worth testing before any recurrent design is justified *on the precision half*; the recall half is
per-object gap-bridging and a map does not help it.

**Caveats, all load-bearing:**

- **The censoring is not binding here**, unlike DROW's. The person-free observation run is 305 s
  and the longest observed trail is 44.1 s, so the maximum is real rather than a window artifact.
  DROW cannot support this measurement at all (8-10 s of consecutive person-free annotation).
- **`max_gap = 0`, so a trail breaks on any single missed frame** -- these are strictly consecutive
  runs. A location-indexed model would see *longer* persistence, so 60 s is an upper bound for a
  consecutive-run rule and the background-map route needs less.
- **Length-biased sampling on the recall side.** The median person trajectory is 4.9 s, but 89.9%
  of observations sit on trajectories of 5 s or more and the observation-weighted mean duration is
  18.4 s. Both numbers are needed: the median says how long a typical person stays, the weighted
  mean says how long the person currently being looked at will stay.
- **The two halves are still measured on different frames** (recall on populated `balanced` test,
  precision on person-free `transferred`), as everywhere else in this file.
  **And that limits the precision half more than it first appears: it is a bound on *removal*,
  not on *discrimination*.** The trail-length filter never had to separate a phantom from a
  person, because the split contains no people. The persistence map measured what happens when a real
  mechanism must: a world-cell persistence map reaches 77.5% phantom removal on person-free
  frames and removes 73.8% of *all* detections on populated ones, taking recall from 79.3% to
  23.2%. **Do not quote 89.7% as an achievable target.** Measured properly on populated frames
  (`horizon_sweep.py --discrimination`), the best acausal trail-length filter reaches an
  exchange rate of **2.5 false positives per false negative**, and keyed on *displacement* --
  the feature `docs/RESEARCH.md` section 5.2 actually argues for -- **2.58**, against SORT's 4.06 and the merge
  radius's 21.9. (Earlier drafts said 4.20; it is not reproducible, `CHANGELOG.md` 2026-11-27.) The removal figure had no cost column and the cost column is most of the
  story.

## Per-dataset shape, and why numbers do not carry across

| | FROG | DROW |
| --- | --- | --- |
| venue | science museum, one site | care facility, one site |
| beams / FoV | 720 / 180° / 0.25° | 450 / 225° / 0.5° |
| sensor height | knee (~35 cm) | knee |
| **rate** | **40.0 Hz** (corrected 2026-09-17: the old 26.2 Hz was the median of bunched timestamps; every FROG duration in seconds on this page derived from 26.2 Hz is 1.53x too long) | **12.7 Hz** (per-file mean; the median interval says 10 Hz only because timestamps are rounded to 0.05 s, `noise-structure.md`) |
| annotated scans | **every one** | **5.0%** -- in bursts of 20 at every 5th scan, 24 s apart (below) |
| **people per annotated frame** | **3.06** (test; 3.13-4.08 across recordings) | **0.81** |
| classes | pedestrian only | pedestrian / wheelchair / walker |
| odometry, per frame | 1.88 cm, up to 0.4° (p95) | 0.32 cm |
| session structure | test fragmented into 47 sessions, median ~26 s; the three raw extras are unbroken 60-70k-frame recordings | 5 sessions, ~18 min each |

**Four consequences for any architecture meant to run on both.**

1. **Parameterise the temporal window in seconds, never in frames.** A `T=5, dtime=10` window spans **1.25 s on FROG and 3.9 s on DROW** — the same hyperparameters are two different experiments. Every cross-dataset comparison in this repo predating 2026-09-10 has this confound.
2. **Person density differs 3.8x**, so AP is not comparable across the two: precision is a base-rate-sensitive quantity and FROG hands a detector nearly four times as many chances to be right per frame.
3. **Annotation density differs 20x.** DROW's 2,428 labelled frames are the binding limit on any supervised temporal model trained there — and the reason the motion table above is thin on the DROW side. Densifying it by *interpolating between real annotations* (never by pseudo-labelling with a detector, whose 1.4-1.9 phantoms/frame would be taught as positives) is tracked as a research item.
4. **Beam count and angular resolution differ**, so a beam-indexed architecture is not transferable without resampling; beam index does not mean the same physical angle in the two.

### More than half of what DROW annotates is not a pedestrian, and we train all of it as background (2026-11-05)

Counted from the raw `.wp` / `.wc` / `.wa` files. This page had the class *list* and never the class *mix*:

| | pedestrian | wheelchair | walker | **not pedestrian** |
| --- | --- | --- | --- | --- |
| train | 23,910 | 14,455 | 2,047 | **40.8%** |
| val | 3,102 | 5,678 | 219 | **65.5%** |
| test | **1,976** | **1,970** | **581** | **56.4%** |

**On test there are as many wheelchairs as pedestrians.** A person in a wheelchair is a person, and at knee
height the return is person-shaped; a walker is a person standing behind a metal frame. The trainer reads
`ds.det_wp` only, so each of those 2,551 test objects is a knee-height person-like return that the loss teaches
as **background**, and that the metric scores as a **false positive** if the network finds it anyway.

**Two separate costs, and only one of them is bounded.** The scoring cost is bounded: 2,551 objects over 2,428
test frames is **1.05 per frame**, so at most that much of a measured false-positive rate is a correct detection
counted as an error -- up to 14% of the candidates' 7.699 and **43% of the memory's 2.417**. The training cost is
not bounded by anything: 40.8% of the annotated objects in the train split carry a background target, which is
contradictory supervision on the exact shape the network exists to recognise.

**It is a choice nobody examined, not a bug.** `DatasetSpec` records `classes=("pedestrian", "wheelchair",
"walker")` and the parameter table prints all three, while the targets have only ever been the first. The
published detectors' own architecture carries **four** class logits (`architectures.py`: `n_cls = 1 if
pedestrian_only else 4`) and the weights this project downloads are the one-class inference build, so what their
*training* did with wheelchairs is a question for the provenance audit rather than something to assume.

### DROW annotates in bursts of 20, not uniformly, and the gaps are longer than the memory's fade (2026-11-05)

The cell above used to read *"5.0% -- every 5th scan, 0.39 s apart"*, and those two halves contradict each
other: every 5th scan is 20%, not 5%. Measured from the raw `.wp` annotation ids, both are describing something
real, and neither describes it correctly.

| | train | val | test |
| --- | --- | --- | --- |
| annotations | 17,665 | 3,919 | 2,428 |
| **bursts** | **890** | **199** | **122** |
| annotations per burst, median | **20.0** | 20.0 | 20.0 |
| gap *inside* a burst | **5 scans** (95.4% of all gaps) | 5 | 5 |
| burst span | **95 scans = 7.5 s** | 95 | 95 |
| **burst to burst** | **400 scans = 31.5 s** | 400 | 400 |

So the protocol is: **20 annotations at every 5th scan, spanning 7.5 s, then about 24 s of nothing, repeating** --
identical in all three splits, which makes it the annotators' procedure rather than an artefact. "Every 5th
scan" is right *inside* a burst; "5.0%" is right *globally*; and the global share is 5.18% because the 24 s gaps
take three quarters of every recording.

**Two consequences, and both change a decision.**

* **A 10 s chunk holds at most 20 annotated frames and about 6 on average.** 10 s is 127 frames, which is 0.32
  of a burst period, so a window placed at random carries `127 x 0.0518 ~ 6.6` supervised frames and one placed
  on a burst carries 20 -- against FROG's ~400, every frame of which is annotated. The deficit per rollout is
  **20x at best and ~60x typical**, not the 16x computed from a uniform every-5th assumption.
* **The 24 s unannotated gap is longer than the slots' 10 s fade time.** A slot spawned in one burst is retired
  before the next burst starts, so **no gradient ever crosses a gap**: on DROW every rollout is effectively one
  isolated 7.5 s observation, whatever the chunk length. That is a structural reason DROW cannot reward a
  long-horizon memory, separate from having less data, and it is measured rather than argued.

### DROW per split, measured through the trainer's own loader (2026-11-05)

Measured while making the trainer dataset-agnostic, which is the first time DROW was read through the path that
trains on it. Scan and annotation counts reproduce this page's table exactly; the rest is new.

| | train | val | test |
| --- | --- | --- | --- |
| scans | 341,147 | 74,745 | 48,131 |
| annotated | 17,665 | 3,919 | 2,428 |
| labels | 23,906 ¹ | 3,102 | 1,976 |
| **people per annotated frame** | **1.35** | 0.79 | **0.81** |
| furthest label | 19.09 m | 17.73 m | 14.41 m |
| labels at or past 10 m | 2,809 (11.8%) | 197 (6.4%) | 159 (8.0%) |

¹ After four corrupt annotations are dropped: 316, 352, 498 and 716 m, all in train, in a care facility with a
30 m SICK S300. They are readings of the annotation tool, not distant people, and the trainer removes anything
past the **sensor's** rated range -- not past the run's `--max-range-m`, which is a different question, since
the 2,809 real people past 10 m are precisely what the 29.99 m limit exists to keep.

**The 0.81 people per annotated frame on this page is a test figure**, as FROG's 3.06 is. DROW's train split is
**1.35**, so the density ratio against FROG is 3.8x on test and 2.3x on train. Quote the one that matches the
split being discussed.

**Two consequences of the 29.99 m range limit, both measured.**

* **It makes DROW's missing-return marker self-cancelling.** DROW holds no non-finite and no non-positive
  reading in any split; a missing return is a finite value at the sensor limit, 29.96-29.99 m. At a 29.99 m
  limit `sanitize_ranges` maps the 29.99 marker onto "nothing within range" and `voting_beams` lets no such
  beam cast a vote, so no missing-return rewrite is owed the way FROG's `+inf`/61.0 needs one.
* **It puts three times FROG's scale into stage 2 at initialisation.** `beam_features` emits metres and
  `ConvNeXtBlock` carries its input forward on an un-normalised residual path. On 256 real annotated frames at
  the adopted widths and a fixed seed, the initial logit spread rises from sd 0.167 (FROG at 10 m) to 0.301,
  and the extreme beam from 1.07 to 3.78, against a saturation line near 4 where `sigmoid'` falls under 0.02.
  Bounded rather than fatal, and the first thing to look at if a DROW stage 2 plateaus early.

**The time-step averaging window stays in frames, and this is the measurement that says so.** Stage 3's
running mean of the stamped intervals is 32 intervals long because FROG stamps three scans to a timestamp.
DROW's defect is different -- stamps are granular to 0.05 s against a 0.0787 s period -- but the window that
serves it is the same: across twelve real files the error against each file's own mean period is **0.5-0.9% at
32 intervals**, 1.7% at 10, 2.1% at 8, where a *single* interval costs **36%**. Restating the window in
seconds is what would hurt, not help: 32 FROG frames are 0.80 s, and 0.80 s of DROW is 10 frames. What is
averaged out is a defect of the stamping mechanism, counted in frames, so frames is its unit -- stated per
dataset rather than shared, which is the part that was wrong.

### DROW train is not test's kind, and val is one recording (2026-11-07)

Measured read-only from DROW's `.wp` / `.wc` / `.wa` and `.odom2` files, by recording name and odometry extent.

| DROW train, by recording type | files | annotated | pedestrians | robot path |
| --- | ---: | ---: | ---: | ---: |
| `run_*`, driving | 30 | 10,578 | 15,475 | 2,313 m |
| `lunch_*`, one room | 1 | 2,623 | 4,998 | 17 m |
| staged `n-` / `r-` / `s-`, stationary | 36 | 3,181 | 2,571 | 0 m |
| staged `rot-`, turning in place | 11 | 1,283 | 866 | 86 m |

- **Concentrated.** Two recordings hold 46% of train's pedestrians (`run_2015-11-25-14-58-49-a` 6,000, `lunch` 4,998); five hold 72%.
- **Val is one recording.** `run_2015-11-26-14-07-15-a` holds 2,207 of val's 3,102 pedestrians (71%), so any stopping rule or checkpoint choice made on DROW val reads essentially that recording.
- **Test is 42% person-free.** 1,026 of test's 2,428 annotated scans hold no person -- annotated for a wheelchair or a walker, or for nothing -- where FROG's `official` test is populated scans only, so a FROG pooled AP never charges a detector for confidence on an empty scan and a DROW one does (measured 2026-11-09, `utils/drow_locality_property.py`; worth 2-3 pp of our stage 2's deficit to the cutout, `CHANGELOG.md`).
- **Val leaks a little, test does not.** 26.1% of val's pedestrians sit in a sister segment (`-a` / `-b`) of a train recording; none of test's do.
- **Train is not test's kind.** A third of train's annotated frames come from a stationary robot, and every val and test recording is a driving run; four of five test recordings range over 52-69 m of odometry extent, against at most 28 m for any train run.
- **What the protocol says** (Beyer et al. 2018, arXiv 1804.02463): persons were annotated only in frames already annotated for wheelchairs and walkers; a wheelchair user is not labelled a person; a walker user is labelled twice, person and walker; batches of 100 frames, every 4th batch, every 5th frame. DR-SPAAM and the FROG paper both call DROW's val split harder than its test split.

**The labels on the scans, measured 2026-11-08** (`utils/drow_label_geometry.py`, model-free, `results/drow_label_geometry.json`):

| | train | val | test |
| --- | ---: | ---: | ---: |
| people with a return within 0.2 m of their centre | 95.1% | 98.5% | 99.0% |
| best alignment over +-4 beams, mirrored or not | as loaded | as loaded | as loaded |
| beams per person, 0.6 m disk / 0.35 m disk | 14.6 / 11.3 | 17.7 / 12.5 | 21.5 / 14.0 |
| of a person's 0.6 m disk, claimed by another class (0.6 m for all, nearest) | 12.1% | 12.6% | 17.8% |
| of a person's 0.35 m disk, claimed by another class (0.6 m for all, nearest) | 1.7% | 0.9% | 3.3% |
| walkers with a person annotation within 0.3 m | 5.4% | 5.0% | 8.4% |
| wheelchairs with a person annotation within 0.3 m | 0.2% | 0.0% | 0.1% |

- **No loader defect.** Every split scores best exactly as loaded, and nearly every person sits on a return.
- **The 0.6 m disk reaches into the other classes.** An eighth to a sixth of the beams a 0.6 m person disk trains as person are nearer a wheelchair or walker annotation; at DROW's own 0.35 m it is 1-3%.
- **"A walker user is labelled twice" holds, 0.3-0.8 m apart** (measured 2026-12-04, `utils/class_confusion.py`): 77-97% of walkers have a person label within 0.8 m, depending on the split, against 0-12% within 0.3 m and 18-56% within 0.5 m -- the frame is held in front of the body. So a pedestrian detection beside a walker is usually the user's own label, and anything pairing walkers to detections has to give each label its own class first. The wheelchair rule holds as written.
- **Walkers are few places' labels.** 25 places hold walkers, but every split of every partition draws its test walkers from two or three, one of them carrying 62-97% (`class_confusion.py --places`, `results/walker_places_*.json`): DROW's per-class walker AP is in effect one recording's. The partitions also move the walkers' range: past 4 m lie 42 / 33 / 17% of `official`'s train / val / test walkers, 34 / 22 / 70% of `balanced`'s, 32 / 84 / 75% of `geometry-balanced`'s, and within 2 m 36% of `official`'s test walkers against 7% of either repartition's. That range is what the walker AP measures (2026-12-07, `memory/performance-log.md`): stage 2 finds walkers within 2 m on every split and loses them past it. The readable recording, `run_t_2015-11-26-11-22-03`, keeps one walker user 1-3 m from the robot, never two walkers a frame, 68% of them showing their user from behind (`class_confusion.py --places` counts each place's views).

**The scan geometry of each split, measured 2026-11-09** (`utils/drow_locality_property.py --readings geometry`,
model-free, every annotated scan, `results/drow_geometry.json`):

| p25 / p50 / p75 | DROW train | DROW val | DROW test | FROG train (every 25th) | FROG test (every 5th) |
| --- | --- | --- | --- | --- | --- |
| median range of the returns within 10 m | 3.25 / 4.33 / 5.21 m | 1.47 / 1.92 / 3.77 m | 1.46 / 1.74 / 2.12 m | 2.64 / 3.61 / 4.90 m | 2.66 / 3.72 / 5.15 m |
| share of beams returning within 10 m | 0.71 / 0.80 / 0.88 | 0.84 / 0.94 / 0.96 | 0.94 / 0.95 / 0.97 | 0.75 / 0.86 / 0.92 | 0.72 / 0.83 / 0.90 |

- **DROW's test is enclosed and its train is open.** 72% of test scans fall under train's 10th percentile of median
  return range (2.08 m), 98% under its 25th (3.25 m); FROG's test sits on FROG's train. Val spans both.
- **It is part of what our stage 2 fails on** (`CHANGELOG.md`, 2026-11-09): on DROW val its scores stay comparable
  between scans of typical geometry and break on enclosed ones, while a cutout's do not; but balancing the geometry
  does not make it transfer (next bullet), so geometry is one measured part of the shift, not all of it.
- **Scene novelty, as nearest-neighbour distance of coarse sector medians, does not show it**: FROG test is as far from
  its nearest training scan (median 0.765 m) as DROW test (0.541 m). A nearest neighbour can be close while the
  distribution is not, which is why the shift is read off the quartiles instead.
- **Balancing the geometry is not enough for our stage 2 to transfer** (`CHANGELOG.md`, 2026-11-09):
  on a repartition with every split ~24% enclosed its train / test ratio is 1.76, against 2.63 on a control that keeps
  the official test. Under that control the official test's *open* scans break as badly as its enclosed ones, so the
  official test differs from training as a set of recordings, and geometry is one measured part of that difference.

## What the false positives are, and what that rules out

Detector-dependent, but stable across the two published models and therefore more a property of the scenes than of either model.
Measured on FROG's person-free frames at threshold 0.3.

| | phantoms / frame ¹ | recur within 0.3 m next frame |
| --- | --- | --- |
| LFE-Peaks | 1.38 | **88.3%** |
| LFE-PPN | 4.23 | **77.6%** |
| *annotated people, same measure* | 3.06 | *99.8%* |

¹ On the **longest unbroken person-free run** per recording, which is what a next-frame
recurrence measure needs. That subset is denser in phantoms than the person-free frames at
large — 1.53 against 1.39 for LFE-Peaks and 4.15 against 3.17 for LFE-PPN — so quote the
run figure only against other run figures. Re-measured 2026-09-11; LFE-PPN's row was
previously 2.36 / 69.9%, taken before its `nms_radius` was recalibrated 0.8 m -> 0.30 m
(`performance-log.md`).

**Phantoms are static scene structure, not noise.** They persist almost as reliably as real people do.
Two consequences, both negative and both worth knowing before building anything:

- **A confirm-then-report filter cannot remove them.** It can only remove a phantom that fails to reappear, and 88% reappear immediately. Measured directly: SORT over these detectors buys ~13% phantom reduction for 1.5pp of AP, ~50% for ~25pp, and still leaves a third to a half of person-free frames carrying one (`performance-log.md`, `docs/RESEARCH.md` section 5.2).
- **Nor does scene occupancy explain them.** Separating duplicate detections on already-detected people from genuine phantoms, the genuine rate is **1.387 per populated frame against 1.391 per person-free frame** (LFE-Peaks) and **3.416 against 3.174** (LFE-PPN) — the same to within 0.3% and 7.6% respectively. Empty scenes do not provoke the failure; they stop concealing it.

**A denser phantom field is harder to filter temporally, not easier.** LFE-PPN has the larger *transient* fraction (22% against 12%) yet benefits *less* from tracking at every setting, because at 4.23 phantoms per frame a flickering phantom is usually close enough to a *different* phantom for a tracker to associate them into one continuing track. Phantom density, not phantom persistence alone, sets what association can do.

## JRDB beside DROW and FROG: the people are easy to follow, the training places are memorised (2026-11-18)

Model-free from the labels (`utils/trajectory_predictability.py`, `results/trajectory_predictability_<dataset>_test.json`).
JRDB's tracks are its own label identities, read back from `labels_3d` and matched to the extracted rows by exact content.
DROW's and FROG's are linked greedily at `motion_analysis.py`'s gate.
A constant-velocity forecast from the last 0.5 s against standing still, over the people the laser sees:

| test, seen people | JRDB | FROG | DROW |
| --- | ---: | ---: | ---: |
| seen per labelled frame | 7.53 | 3.07 | 0.81 |
| 1 s ahead: forecast / standing still, median | 0.11 / 0.18 m | 0.23 / 0.54 m | 0.35 / 0.63 m |
| 1 s ahead: moved over 0.5 m | 35% | 52% | 62% |
| 2 s ahead: forecast beats standing still | 59% | 67% | 64% |
| in view without a 1 s gap: median | 2.7 s | 4.1 s | cut by the bursts |

**JRDB's people move least and are forecast best**; their paths bend sooner and they leave view sooner.
Its odometry is clean (static structure aligns to 3.6 cm, `utils/odometry_alignment.py`), and its robot moves in 21.6% of half-second windows against FROG's 0.2%.

**What sets JRDB apart is how completely stage 2 learns its training recordings**: 95.60% AP on train against 71.11% on test, false positives 6.2 -> 13.9 a frame.
FROG's stage 2 reads 93.66 / 80.89% with false positives *falling*, 2.9 -> 2.1; DROW's 63.57 / 29.45%.
**Against the cutout, the reference this split needs** (2026-12-24, the final seed 0, each through the decoder its cell is read with): DROW3's JRDB retrain reads 93.73% on train and 83.29% on test, losing 10.44 pp where stage 2 loses 22.61 (94.42 -> 71.81%).
Band by band between 1.5 and 10 m the two fit train within 2.3 pp, and stage 2 loses 14.65 / 22.45 / 31.79 pp at 1.5-3 / 3-5 / 5-10 m against the cutout's 9.67 / 11.09 / 16.45.
At the 0.3 operating threshold both detectors' false positives double from train to test (cutout 4.96 -> 11.06 a frame, stage 2 6.68 -> 14.19), and only stage 2's misses do (0.34 -> 0.69; cutout 0.44 -> 0.45).
So the whole-scan network does not fit JRDB's training places better than a 1 m window does; it carries less of the fit to new ones, the farther the person the less: DROW's pattern of 2026-11-08, milder under the per-position normalisation (`docs/RESEARCH.md` section 6.4).
Stage 3 trains on the training split's candidates, so on JRDB it meets at test twice the false positives it ever trained against, and the memory adds nothing (`CHANGELOG.md`, 2026-11-18).
Trained instead on out-of-fold candidates -- each training recording's from a stage 2 that never saw it -- the same memory adds +7.95 and +7.75 pp over its candidates (`CHANGELOG.md`, 2026-11-18): the null was the training candidates, not the people.
**Reopened 2026-11-21**: the in-fold runs with features that showed the null stopped on their epoch-1 weights, which pass the candidates through, so their null is the stopping rule's as much as the candidates'. The baseline's seeds 1 and 2, in-fold with features and trained to their val best at epochs 33 and 52, add **+8.12 and +11.78 pp** (56.74 -> 64.86%, 58.10 -> 69.88%). The featureless in-fold memory did train and lost 2.21 pp. **Settled 2026-11-22**: held to 45 epochs (val best at 40), the in-fold memory with features on the adopted stage 2 adds +1.86 pp (71.01 -> 72.87%), against out of fold's +6.56. On the stage 2 that memorises its training places hardest, out-of-fold candidates are needed; the baseline's larger in-fold lifts come from a stage 2 that memorises less.
Without stage 2's decoder features the out-of-fold memory can run on the full stage 2 and takes it from 71.01 to **76.01%**; the same featureless memory trained in-fold loses 2.21 pp (`CHANGELOG.md`, 2026-11-19).
Held to 45 epochs past JRDB's misleading val it reaches **77.57%**, and 77.61% on four hold-out folds' candidates: JRDB's best whole detector, on the full stage 2 (`CHANGELOG.md`, 2026-11-20).
DROW's memory is held back the same way, less: out-of-fold, its lift rises from +13.82 to +16.68 pp, on a fold network 7 pp weaker at stage 2 (`CHANGELOG.md`, 2026-11-19).
FROG's least: +3.35 -> +4.20 pp, the whole detector tying the frozen one on a stage 2 trained on one of its two recordings -- the in-fold penalty follows how hard stage 2 memorises its training places.

### What JRDB's false positives on no one sit on (2026-11-27)

`utils/jrdb_false_positives.py` reads each false positive on no one -- unmatched, and beyond 1.0 m of every label, seen or unseen -- against the rosbags' stitched panorama and the two Velodynes.
Two maps are checked on the real files before anything is sorted:

- bearing to panorama column: 154,824 labelled people miss their own 2D box's centre by a median 7.5 px (0.7 deg);
- the merged clouds: 90.4% of labelled people have points within 0.25 m, and their tallest point falls a median 0.350 m short of the label's height.
  That passes the 0.35 m gate at its edge, against 0.16-0.24 m on the four frames checked while building.

JRDB test, the adopted seed-0 whole detector (77.32%) and DROW3's cutout retrained on JRDB (71.71%), at each one's peak-F1 threshold (0.49 and 0.72).
The cutout's column was read through `evaluate.py`'s vote grid as it stood before 2026-12-23, which kept no detection more than 5 m behind the robot or 15 m out, so its false positives exclude that region; through the grid grown to the scan's reach the same network reads 80.61%, and by its authors' suppression 83.29%.

| false positives on no one | TAKHeLiPeD | cutout |
| --- | ---: | ---: |
| a frame | 1.49 | 1.06 |
| a tall structure: points over 1.2 m, no person's box | 45.8% | 44.7% |
| a low object: tallest point 0.2-1.2 m | 27.3% | 32.0% |
| on a labelled person's bearing, at another depth (chance: the boxes cover 31.2 / 28.1% of the panorama) | 26.0% | 21.0% |
| a person with a 2D box and no 3D label | 0.0% (1) | 0.0% (0) |
| nothing above the laser | 0.9% | 2.2% |
| within 1.5 m of the robot | **14.9%** | 0.8% |
| seen again within 0.3 m and 30 scans, in the robot's frame | 97.6% | 93.0% |

- **The labels are not the cause.** JRDB labels nearly every image person in 3D: 1,440 of the test's 156,264 2D boxes (0.9%) have no 3D label.
  False positives fall on labelled people's bearings at or below the boxes' coverage.
  At the 0.3 threshold the ranking holds (TAKHeLiPeD 5.38 a frame, cutout 3.51; tall structures 38 and 47%, no 2D-only person).
- **They are what a knee-height laser confuses with legs**: door frames, wall ends, pillars, whiteboard stands, chairs and tables.
  That is the reading of the rendered samples (`results/jrdb_false_positives/`).
  Nearly all recur in place, so they are static.
- **One mode is TAKHeLiPeD's own: static structure beside a parked robot.**
  1,533 of its false positives lie within 1.5 m, against the cutout's 56.
  1,315 of them come from three recordings:
  - in `svl-meeting-gates-2_1`, a wall corner 0.75 m behind the robot, at one fixed point on 523 scans;
  - in `packard-poster-session_1`, a round pillar about 1.1 m away;
  - in `gates-159-group-meeting_0`, a door edge.
  They score low (median 0.59 against the 0.49 threshold), so they cost the high-recall end of the curve.
- **The near band is not where the cutout leads** (read again 2026-12-24, `queue_cutout_family.py`: the final seed 0 against the cutout decoded by its authors, labels and detections cut alike, stride 1).
  Under 1.5 m, 3,838 seen people (7.4%), the whole detector trails the cutout by 1.5 pp under 1 m (65.14% against 66.68%) and 2.4 pp at 1-1.5 m (72.00% against 74.43%).
  The 4.8 pp read on 2026-11-27 (75.44% against 80.26%) set the seed-0 detector before circular padding against the cutout through the old vote grid, and its band beyond 1.5 m, 76.04% against 69.70%, held the 13% of the test's people that grid could not see.
  The lead lies at 3-10 m, 58.7% of the people: 80.38% against 69.52% at 3-5 m, 71.26% against 62.10% at 5-10 m; beyond 10 m TAKHeLiPeD leads, 42.38% against 25.25% (`docs/RESEARCH.md` section 6.4).
  The near band still over-reports: under 1 m, at each one's peak-F1 threshold, 0.099 false positives a frame against the cutout's 0.025, and fewer misses, 0.050 against 0.073.
- **The height cue undercounts tall things near the robot.** The Velodyne's vertical field cuts off their top, so the wall corner and the door edge sort as "low objects".
  "A tall structure" is therefore a floor and "a low object" a ceiling, most of all within 1.5 m.
  A person with no 2D box would sort as a tall structure: all six whole-detector samples drawn in that category are structures.
Without the features the out-of-fold memory runs on each dataset's full stage 2 and is its best whole detector at one seed: DROW 67.18% (in-fold 65.76%), JRDB 77.57%, FROG **87.37%** against the frozen three seeds' 86.11-86.43% -- on FROG, beyond the seed spread (`CHANGELOG.md`, 2026-11-20).
With four hold-out folds and the features kept, trained at least 45 epochs, the memory reaches 74.5-77.2% on the four fold networks (`CHANGELOG.md`, 2026-11-19); stopped on val at epoch 9 it had passed its candidates through.
JRDB's three-recording val split is a weak guide for stage 3: it put the in-fold run 3.3 pp up and the out-of-fold one 1.1 up, and test reversed the order.

## Sixth-Sense: the camera's region is hard for any input, and val and test are labelled by different systems (2026-11-27)

Arreghini et al.'s recording, test `lab` 01-29, seed 0 of the JRDB-recipe detector and the authors' released model,
both read on the same frames by this project's AP at 0.5 m (`sixth_sense_window.py`, `sixth_sense_baseline.py`):

| region of the test recording | people a frame | TAKHeLiPeD stage 2 | whole detector | their released model |
| --- | ---: | ---: | ---: | ---: |
| the full circle | 2.38 | 60.91% | 67.94% | 63.98% |
| inside the head camera's 64 degrees | 0.35 | 42.79% | 41.39% | 44.94% |
| outside it | 2.03 | 63.32% | 71.74% | -- |

- **The camera's region is where both detectors are weakest**, by about 20 pp, with all 360 rays in view either
  way. The camera looks where the head pans, at the people the robot attends to, and at 0.35 a frame there are few
  people there for its false positives to weigh against.
- **Val and test disagree for both models.** On val's crop, labelled by the RGB-D body tracker as training is, the
  authors' model reads 76.01% and this project's stage 2 82.44%; on test's crop, labelled by OptiTrack, 44.94% and
  38.44%. A 31-44 pp drop that both detectors share is the labels' or the recording's, not one detector's. Much of it
  is the recording's: its front laser is frozen for its first 140 s (below).
- **The test room is in training**: `lab` 01-28, the day before, trains; `break_area` 17:17 trains beside val's
  17:35. By the plug-ins' condition (`docs/ARCHITECTURE.md` section 4.1) Sixth-Sense is FROG's kind, a place seen in
  training.
  Its *input* is not, though: training sees the camera's 64 rays, and the full-circle reading adds 296 deg the network never had as input.
  Read end to end on one seed, the plug-ins lose 2.9 pp on the crop, tie inside the window and win 3.2 pp outside it, 6.0 pp on the whole circle (`docs/RESEARCH.md` section 6.5).
- The fused scan's odometry (`tf_base_link_wrt_odom`) errs by a median 9 mm and 0.25 deg over a second against
  OptiTrack's robot pose (`data-model.md`).

## Sixth-Sense's labels against OptiTrack's markers, and its people's paths (2026-12-04)

*keywords: sixth_sense_labels.py, optitrack__person_marker, lost marker, tracker against markers, label support, candidate ceiling, in-view spans, panning head, trajectory_predictability sixth-sense*

No camera images exist to check a Sixth-Sense label by eye. The test recording carries the motion-capture pose of
each of its three marked people (`optitrack__person_marker_1..3`, a row of zeros where the marker is lost) and of the
robot, which carry identity where the per-ray labels do not (`sixth_sense_labels.py`,
`results/sixth_sense_labels.json`).

- **OptiTrack's per-ray labels are its markers**: at lag 0, a median 1.0 cm and a p90 2.3 cm apart, no label on no
  marker; 915 marker-rows merge into a neighbour's label (the 96% `data-model.md` records).
- **A lost marker is a person with no label.** The three are lost on **10.5%, 37.9% and 2.3%** of rows.
- **The head camera's tracker labels them**: 1,041 of its 3,715 test labels sit on no marker on rows where a marker is
  lost (0.27 a row), 211 where all three are present (0.05 a row). Under OptiTrack a detection on such a person is a
  false positive: 80% of stage 2's false positives in its top 10% are on a tracker person (seed 0).
- **The tracker finds 81% of the marked people inside its own view** (87% at 1-3 m, 60% past 3 m, 84% under 1 m),
  5.5 cm off at the median; 39% of its missed frames come in runs over 1 s.
- **About a seventh of the people inside the camera's view have nothing the laser shows near them** -- on test,
  nearly all of them on the rows where its front laser is frozen (below: 21.4% supported there, 99.3% on the rest):

  | labels with a return within 0.4 m | all | 1-3 m | 3 m and past | a stage-2 candidate within 0.5 m |
  | --- | ---: | ---: | ---: | ---: |
  | train crop, tracker | 97.9% | 99.6% | 96.2% | -- |
  | val crop, tracker | 99.7% | 99.8% | 99.4% | 99.3% |
  | test crop, tracker | 87.0% | 91.9% | 69.9% | 86.9% |
  | test crop, OptiTrack | 84.2% | 90.8% | 58.9% | 84.7% |
  | test full circle, OptiTrack | 95.8% | 97.5% | 91.7% | 95.9% |

  The crop does not cut them off -- read in the full scan they were cut from, the test crop's labels have the same
  support (84.3%, 87.2%), and the crop's edge has the most. Stage 2 finds nearly every person the laser shows and
  nearly none it does not: the last column (`takheliped_oracle.py --threshold 0`, seed 0) is the ceiling a perfect
  rescoring of its candidates reaches, and it sits on the support.

**The people are easy to follow; the crop shows them in short pieces.** A constant-velocity forecast from the last
0.5 s against standing still (`trajectory_predictability.py`, people the laser shows; the markers as their own
tracks, the rest linked greedily):

| | forecast beats still, 1 s / 2 s | in view, median | spans over 5 s |
| --- | --- | ---: | ---: |
| Sixth-Sense test, the markers (identities) | **82% / 74%** | 2.5 s | 39% |
| ... and in the camera's crop | 77% / 66% | 1.85 s | 12% |
| Sixth-Sense crop, linked: train / val / test | 54 / 67 / 70% at 1 s | 1.0 / 1.5 / 1.5 s | 12 / 15 / 5% |
| Sixth-Sense test, full circle, linked | 79% / 74% | 2.2 s | 39% |
| DROW / FROG / JRDB test | 61 / 69 / 70% at 1 s | 5.9 / 4.1 / 2.7 s | 61 / 43 / 37% |

The head pans, so on the crop a person stays in view a median 1-1.5 s and rarely 5 s. A person who walked on while
the head was away comes back elsewhere; an object that does not move comes back where it was. What that does to the
memory is in `performance-log.md` (phase 4, "Why the memory loses on the crop").

Temporal filling has almost nothing to add on either view: the interpolation bound over stage 2's candidates adds
1.0 pp on the test crop (84.7 to 85.7% at 1 s), 0.3 on val and 0.8 on the full circle (1.7 at 10 s); 7.2% of the
test crop's people are on trajectories stage 2 never finds at all, against 0.5% on the full circle.

## Sixth-Sense's test file: the front laser is frozen for its first 140 s (2026-12-05)

*keywords: frozen front laser, stale scan, scan_raw repeated, robot-fixed cell, label support, what sets test apart, reshuffle*

On rows 1-1,400 of `lab_2025_01_29-16_39_36`, the test recording, `scan_raw` holds one scan: none of its 572 beams
changes for 140 s while the rear laser runs and the robot drives 19.9 m (odometry and OptiTrack's pose of the robot
agree). From row 1,401 it is live. No other recording has a row with half its front beams repeating the row before
(at most 0.2% of rows). The fused scan carries it: 40-46% of its rays repeat there, 1-3% elsewhere.

| inside the camera window | test, frozen rows | test, the rest | val | train |
| --- | ---: | ---: | ---: | ---: |
| labels with a return within 0.4 m, OptiTrack / tracker | 21.4 / 27.3% | 99.3 / 98.5% | 99.7% | 97.9% |
| person-like old-slot objects a 1,000 frames, OptiTrack / tracker | 533 / 531 | 83 / 31 | 17 | 21 |

(Objects: stage 2 >= 0.95, slots of 5 s and over, 1-3 m, on no one; the memory fed the full circle, seed 1.)

- **What set test apart is on these rows**: the people the laser does not show, and the "fixed objects" stage 2
  takes for people -- the frozen scene, at fixed places in the robot's frame (49% of them in one 0.1 m cell, 2.2 m
  ahead and 1.0 m left, its returns bit-identical for 140 s). A differential-drive robot cannot drive and keep a
  world-fixed object at a fixed bearing; that is how it was found.
- **The room is not what differs.** By the robot's speed and turning, the head's panning, the people in view, the
  median return and the returns at 1-3 m on no one, the test lab sits inside training's range: open (4.6 m median
  return) and turning (6 deg/s), as training's lab (4.5 m, 8 deg/s) and break area (3.8 m, 9 deg/s) are.
- **So it is not a property to balance across splits**: it is a sensor fault in one file, and a model trained on it
  would learn a stuck laser. A robot can measure it on itself.
- **How to check a file**: per row, the share of the valid front beams (`scan_raw`, 0.05-10 m) equal to the row
  before's, exactly; over 0.5 marks a frozen row. What it does to each model's scores is in `performance-log.md`.

## Training labels at range, every dataset: where the range paste can reach (2026-12-10)

`class_confusion.py --ranges` counts every class's labels on each split band by band, with no network
(`results/label_ranges_<dataset>.json`, official partitions, within each loader's own range: FROG and Sixth-Sense
10 m, JRDB 25 m, DROW 29.99 m). The range paste (`step2 --paste`) lends a training scan objects from within 2 m,
pushed out to 2-7 m, so what it answers is how few labels a class has at 2-7 m.

**A label is not an example.** FROG labels every scan at 40 Hz, so consecutive labels 25 ms apart are near copies.
DROW labels one scan in five inside its bursts, 0.39 s apart. So each count is also given as **labelled time**: the
labels times the stretch of recording each one stands for (DROW 0.394 s, Sixth-Sense 0.100 s, JRDB 0.069 s, FROG
0.025 s).

| training split | <2 m | 2-4 m | 4-7 m | 7-10 m | >=10 m | at 2-7 m | as time | the paste on stage 2's test AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DROW walker | 514 | 668 | 636 | 155 | 74 | **1,304** | **0.14 h** | **+9.80 pp, 5 of 5 seeds** (`official`); +7.79 (`balanced`, seed 0) |
| DROW wheelchair | 4,208 | 4,625 | 3,772 | 1,370 | 480 | 8,397 | 0.92 h | **+3.35 pp, 4 of 5**; -1.62 |
| DROW pedestrian | 4,884 | 6,071 | 6,659 | 3,487 | 2,805 | 12,730 | 1.39 h | **+5.23 pp, 5 of 5**; -0.31 |
| Sixth-Sense | 5,364 | 17,424 | 9,225 | 662 | 0 | 26,649 | 0.74 h | a tie, seed 0: -0.12 / -1.38 / -0.75 pp (crop, circle, tracker crop); circle 4-7 m 3.88 -> 9.73% |
| Sixth-Sense `geometry-balanced` | 4,768 | 13,056 | 3,833 | 233 | 0 | 16,889 | 0.47 h | +1.01 pp, seed 0, inside the spread; up in every band (2-4 m +2.34) |
| JRDB | 21,930 | 85,619 | 68,257 | 27,216 | 6,469 | 153,876 | 2.97 h | -1.32 pp, seed 0, a tie |
| FROG | 74,977 | 138,298 | 142,308 | 66,980 | 0 | **280,606** | **1.95 h** | **-0.44 pp**, seed 0, against a retrained control (spread +-0.10); 2-4 m +1.11, 7-10 m -1.84 |

**What it says.**
- **Every DROW class gains on `official` over five seeds** (2026-12-10). The pedestrian's worst pasted seed (61.32%)
  beats its best seed without the paste (60.64%). `balanced` was read at seed 0 alone, where the pedestrian and
  wheelchair lost a little. At seed 0 alone this table first put the line between the walker and the wheelchair; the
  seeds moved it.
- **So the line lies past DROW's pedestrian**: a class with 12,730 labels, or 1.39 h, at 2-7 m gains. JRDB, with
  153,876 labels or 2.97 h, tied at one seed. The two counts now disagree on both untested datasets:
  - **FROG** lies past JRDB by labels (280,606), so labels predict a tie. By time (1.95 h) it lies between DROW's
    pedestrian and JRDB, unresolved. A FROG gain would refute counting labels.
  - **Sixth-Sense** lies between the two by labels (26,649), unresolved. By time (0.74 h) it lies inside the gain, so
    time predicts a gain. **It tied** (seed 0, 2026-12-10), but not in a way that refutes counting time. Its crop test
    sits 93% within 4 m, and stage 2 finds nobody past 4 m on the crop with or without the paste (AP 0.07 / 0.08% on
    200 people). The one view with people at range, the wrapped circle, gained there (3.88 -> 9.73% on 1,277 people at
    4-7 m) and lost 2.2 pp at 2-4 m. So the paste can show only where the test holds people at range.
    `geometry-balanced` changes the test: 1,359 of its 9,057 test people are at 4-7 m, against official's 162 of
    3,715 on the same tracker crop, with 16,889 training labels at 2-7 m (0.47 h).
- **That makes the test's own range a second condition.** FROG's test is 59% at 4-10 m (36% at 4-7 m).
- **FROG loses 0.44 pp** (seed 0, against a control retrained the same day; 2026-12-10), more than its seeds' spread.
  It gains at 2-4 m (+1.11) and loses past 7 m (-1.84), beyond the 2-7 m the paste pushes objects to. Neither count
  is refuted: labels predicted no gain, and time now puts its line between DROW's pedestrian (1.39 h) and FROG
  (1.95 h).
- **`geometry-balanced` Sixth-Sense gains +1.01 pp**, up in every band but inside the spread, so it splits nothing.
  **Read across all five:** the paste gains where a class has few distant training labels (clearly at DROW's
  1.3-12.7k, slightly at 16.9k) and not at 27-281k. Labelled time orders the datasets the same way, except official
  Sixth-Sense, whose test holds almost nobody at range. On these four datasets the condition picks DROW alone.
  **Decided 2026-12-10**: counted in labels; a drop-in, on for DROW and recommended for Sixth-Sense, whose
  official test holds too few people at range to show it (`../docs/ARCHITECTURE.md`, the range-paste row).
- Every dataset's distant share is ordinary (53-82% of a class's labels at 2-7 m). What is scarce is the count, not
  the share: DROW's walker is 64% distant, more than DROW's pedestrian.

## What is not measured yet

- **Whether temporal *ordering* carries information about the label at all**, model-free. The 0.5pp shuffle result tested one architecture with a known-weak spatial backbone; it is not evidence about the data.
- **Whether missed people leave sub-threshold evidence.** If the 21% of people a detector misses mostly produce weak-but-persistent responses, a temporal model has recall headroom that a tracker which only filters cannot reach. A tracker that *rescores* from track confidence can (CBMOT, `../docs/RESEARCH.md` section 9.3), so that part of the headroom is not exclusive to an architecture, and E14-E15 measure how much of it a rule reaches.
- **JRDB's displacement horizons and phantoms**: only its forecast, its in-view spans and its stage-2 fit are measured
  (the section above); `motion_analysis.py` and `phantom_analysis.py` have not been run on it.
- **The horizon questions on any venue but FROG's and DROW's.** JRDB and Sixth-Sense have their detector readings,
  their forecasts and their in-view spans (the sections above), not the displacement horizons.
