# Long-horizon temporal evidence for person detection in 2D range data

**Working draft.** Started 2026-09-10.
Every number here is measured in this repository and traceable to a `CHANGELOG.md` entry; published numbers are cited, never re-derived (`memory/performance-log.md`).
This document holds the argument. The evidence behind each claim lives in `memory/`, the history in `CHANGELOG.md`, the open work in `TODO.md`.
The detector this argument leads to is **TAKHeLiPeD** — **T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector), *TA-KHé-Li-PeD*, named 2026-09-23 and called *the three-horizon detector* everywhere written before that date. Its design is [`PROPOSAL.md`](PROPOSAL.md).
Every detector on every dataset, each published figure with its source, is one table: [`COMPARISON.md`](COMPARISON.md).

---

## Theory

A 2D LiDAR mounted at knee height returns a single 720-point range slice in which a person's legs and a chair's legs are very nearly the same object: two narrow, roughly parallel returns about 20 cm apart. A detector given one such slice must therefore either miss people or fire on furniture, and the published state of the art does the latter at a rate of **1.4 to 3.4 false positives per frame** — from one phantom person for every two real ones to more phantoms than people. This is invisible on the field's own benchmark because average precision is a ratio: with three to four annotated people in every scored frame, 1.4 phantoms still leaves 63% precision, and the FROG benchmark contains no frame in which those phantoms would be the *entire* output. Our first contribution is to show that the phantom rate does not depend on whether anyone is present at all: separating duplicate detections on already-detected people from genuine phantoms, LFE-Peaks produces **1.387** phantoms per populated frame against **1.391** per person-free frame, and LFE-PPN **3.416** against **3.174** — agreement to within 0.3% and 7.6% respectively, on scenes that share nothing but the sensor. The benchmark is therefore not merely incomplete but structurally unable to charge for the dominant error mode, because a ratio conceals a constant. Our second contribution is to characterise what those phantoms are, since that determines what could remove them: they are **persistent**, not transient — 88.3% of LFE-Peaks' and 77.6% of LFE-PPN's recur within 0.3 m in the very next frame, against 99.8% for genuine people — so they are static scene structure correctly identified as leg-like, and no confirm-then-report filter can suppress them without suppressing people too. This is the crux of the argument. Over a window of a second or two a standing person and a chair are *both* stationary and *both* leg-shaped; there is no evidence in that window that separates them, which is precisely why destroying the temporal ordering of a five-frame window costs a temporal detector only **0.5 percentage points** of AP, and why — as we show below — a standard tracker buys a 13% phantom reduction for 1.5pp of AP and nothing better at any price. The evidence that does separate them is that a person eventually displaces and a chair never does, a fact that only becomes available over tens of seconds. We therefore argue that the useful temporal signal for knee-height person detection lives at a horizon one to two orders of magnitude longer than the 0.2–2 s windows the literature uses, that exploiting it requires an architecture whose receptive field in time is measured in tens of seconds rather than in frames, and that demonstrating it requires an evaluation protocol charging for absolute false positives rather than diluting them in a ratio.

## Problem statement

**Reduce the number of false-positive detections in knee-height 2D LiDAR person detection by introducing temporal information, without giving up single-frame accuracy.**

Stated this way the problem is measurable on a quantity the field's benchmark does not report — false positives per frame, at a fixed operating point — and it admits a clean negative result: any method that lowers the phantom rate only by detecting fewer people has not solved it. Every table below therefore reports false negatives per frame and the FP:FN ratio alongside, so that a method paying for precision with recall cannot hide.

## Dataset restructuring and experimental design

The FROG dataset comprises six ~30-minute recordings from one venue, of which the published benchmark uses only three: two chosen, in the authors' own words, "around the time of greatest attendance (around noon, maximizing the number of person annotations)" for training and validation, and one for test. The benchmark files are additionally pre-filtered — "scans with empty lists of person annotations are excluded" — so every scored frame contains at least one person, while the three unused recordings are the raw, unfiltered originals and are 34.8–39.2% person-free. That filtering is a defensible choice for a detection benchmark, and it trades environment diversity for annotation density -- a trade the paper makes by its criterion rather than acknowledges, since it never says which of its six annotated sequences the benchmark uses, nor why the other three are left out ([`PROPOSAL.md`](PROPOSAL.md) section 2.1 sources this). Either way it is exactly what makes the dominant error invisible. We therefore reorganised the same six recordings into two partitions plus one additional evaluation split, selectable at load time. **`official`** reproduces the published protocol frame-for-frame (the paper's own `split == 0` half for training, `frog_16-41` for test) and exists so our numbers stay comparable to theirs. **`balanced`** is our own partition, pairing one populated-only recording with one raw recording in each of train, val and test so that all three see crowded, sparse and empty scenes in near-identical proportion (20.6 / 19.8 / 19.1% person-free); it assigns whole recordings rather than interleaved blocks, so no temporal window can bridge a split, and it places `frog_16-41` and `frog_15-53` in test specifically because neither appears in any published baseline's training data. **`transferred`** is not a third dataset but an extra *evaluation* split on the `official`-trained model — its train and validation halves are bit-identical to `official`'s by construction, so one checkpoint serves both — consisting of the 72,533 person-free frames of the three unused recordings. On it, average precision is not merely low but *undefined*: with no true positives, precision is zero at every threshold and recall has no denominator, so the metric there is a false-positive count, which is well-defined precisely because every detection is a false positive. The experiments below evaluate the two published single-frame FROG detectors, LFE-Peaks and LFE-PPN, using their authors' own released ONNX weights and their own operating threshold of 0.3, reporting average precision, false positives per frame, false negatives per frame and their ratio — the same quantities on both splits, so that the only thing differing between the columns is whether the scene contains people.

**DROW and JRDB are reported the same way: the published split first, so that a number compares with published ones, then a fixed split, with the flaw it removes.**
The detector's results on both are in section "The same detector on DROW and JRDB".

**DROW** (Beyer et al.) publishes train, val and test as three directories of recordings, and measured on its files that partition has three flaws.
*Places cross splits*: some recordings are cut into lettered segments, and sister segments of one recording sit in train and in val, so that 26% of val's people stand in a scene training has seen and the split that chooses every checkpoint partly measures recall of the training data.
*Train and test see different rooms*: calling a scan *enclosed* when its median return within 10 m is under 2.08 m, the training split's 10th percentile, 9.9% of training scans are enclosed, 54.2% of val's and 72.3% of test's.
*The classes are not shared out*: walkers are 5.1% of training labels, 2.5% of val's and 12.8% of test's, so the class test weighs most heavily against the published average is the one val barely holds.
**`balanced`** is our repartition of the same recordings, solved as an exact integer program.
A recording's segments never cross a split; every split is 23-24% enclosed; every split's share of persons, wheelchairs and walkers lies within 3, 3 and 2 percentage points of DROW's overall 53.8 / 40.9 / 5.3%; the published composition is kept, the staged, lunch and turning recordings in train and driving runs alone in val and test; every split is within 5% of its published size; and among the partitions meeting all of that, the program takes the one moving the fewest annotated scans, 7,396 of 24,012.

**JRDB** (Martín-Martín et al.) releases its 2D lasers with its 2019 training split only, so every published 2D-laser figure on it, DROW3's and DR-SPAAM's (Jia et al.), is read on 10 of those recordings held out as test.
Its flaw is in model selection rather than in the split: DR-SPAAM's released code uses the same 10 recordings as validation and as test, so its checkpoint is chosen on the data it is scored on.
**We keep that test exactly and hold three of the 17 training recordings out as val**, so that no checkpoint is chosen on test, at the price of training on 14 recordings rather than 17.
Ground truth is DR-SPAAM's: the labels the laser sees, those with more than five returns within 0.4 m of their centre.

**Sixth-Sense** (Arreghini et al.) fuses two planar lasers into one 360-ray scan at 1 deg and 10 Hz, and labels its training recordings with an RGB-D body tracker on the robot's head camera, so its training labels exist only inside the camera's view, which moves as the head pans.
Its one test recording is labelled by OptiTrack over the full circle.
So the network trains on the camera's 64 rays and is read on all 360.
Measured on its files, the published split has two flaws and its test file two faults.
*Val is a near-replay of training*: val is the session of a training recording made 18 minutes earlier in the same room, while test is a new session a day after its training one.
*Test's room is not training's*: calling a scan enclosed by DROW's rule, at training's 10th percentile of 2.28 m, Sixth-Sense is 7.8% enclosed and its test recording 0%, and test's room is 2.9% of the training rows.
*The test file's front laser freezes*: for its first 140 s, 16.8% of its rows, the front laser repeats one scan while the robot drives; no other recording has such a row.
*OptiTrack loses markers*: one of the test's three people is unlabelled on 37.9% of its rows, so a detection of them counts against the detector.
**`balanced`** keeps the published test and moves val to a corridor session, a room training sees on a day it does not, which is test's own relation to training; no session crosses a split.
**`geometry-balanced`** also lets test change: no session crosses a split and every split is 6.5-8.1% enclosed, so its test is a corridor day plus the OptiTrack recording, read against the body tracker's labels, which cover both.
**The frozen rows are left unscored** in every Sixth-Sense figure here (`-stall-unscored`); the lost markers are not corrected, and cost every detector alike.

## Results

Published FROG detectors, authors' own ONNX weights, objectness threshold 0.3, AP at an association distance of 0.5 m.

| | AP<br>populated | FP/frame<br>populated | FN/frame<br>populated | FP:FN<br>populated | AP<br>person-free | FP/frame<br>person-free | FN/frame<br>person-free | frames with<br>a phantom |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LFE-Peaks** | 65.2% *(pub. 65.6%)* | 1.76 | 0.63 | 2.77 | undefined ¹ | 1.39 | 0 by construction ² | **51.0%** |
| **LFE-PPN** | 69.5% *(pub. 69.2%)* | 5.03 | 0.38 | 13.4 | undefined ¹ | 3.17 | 0 by construction ² | **64.0%** |

¹ Average precision is undefined on a person-free split, not low: no true positives means precision is 0 at every threshold and recall has no denominator. A number here would name something the quantity is not.
² A false negative needs something to miss. With no annotated people, `FN / (TP + FN)` has a zero denominator — which is itself informative: the person-free split cannot see the *cost* of any false-positive reduction, so the populated columns must be read beside it.

*Populated: `frog_16-41`: AP over every annotated frame (50,088), as the next section's table reads this project's detector; the error columns over every 5th (10,034 frames, 30,737 annotated people), as is every column of the tracker table further down. Person-free: all 72,533 such frames of `frog_10-31`, `frog_14-57`, `frog_15-53` — 30.2 minutes at 40.1 Hz, so the FP columns are 56 and 127 phantoms per second respectively. Published figures are the FROG benchmark's `d = 0.5 m` column, not its leading mAP-over-[0.3:0.05:0.5] column. Detections are matched to people one-to-one by Hungarian assignment gated at 0.5 m, so a second detection on an already-matched person is a false positive rather than a second true positive.*

**The LFE-PPN row was re-measured on 2026-09-11 and every figure in it moved.** Its `nms_radius` was recalibrated from the paper's implied 0.8 m to 0.30 m — the value that actually reproduces its published AP at *both* association distances the benchmark reports — and the false-positive tables were never re-run against it. A smaller suppression radius keeps more detections, so LFE-PPN now resolves adjacent people its old radius merged (its miss rate falls) while emitting far more phantoms and duplicates. LFE-Peaks is unaffected: its own recalibration, 0.40 m to 0.30 m, changes its detection count by 3%. `CHANGELOG.md` carries the full correction.

**The two false-positive columns are not quite measuring the same thing, and separating them sharpens the result.** On a populated split a *second* detection on an already-matched person counts as a false positive; on a person-free split no such duplicate can exist. Decomposing the populated column accordingly:

| | true positives | duplicates | **genuine phantoms** | **phantoms, person-free** | agreement |
| --- | --- | --- | --- | --- | --- |
| LFE-Peaks | 2.429 | 0.372 | **1.387** | **1.391** | 0.3% |
| LFE-PPN | 2.689 | 1.609 | **3.416** | **3.174** | 7.6% |

**The genuine phantom rate barely depends on whether anyone is in the room** — to within 0.3% for LFE-Peaks and 7.6% for LFE-PPN, on scenes that share nothing but the sensor. Empty scenes do not provoke the failure; they merely stop concealing it. Both detectors now merge at 0.30 m, the right scale for joining one person's two legs, and neither is at the 0.8 m person-diameter the paper's own sentence implies — which is why both now emit duplicates, LFE-PPN heavily.

**Three further things this table shows.**

1. **AP and false-positive burden rank the two detectors oppositely.** LFE-PPN wins on AP — by 3.6pp in the authors' own figures, 69.2% against 65.6% — while emitting **42% more phantoms per frame** and firing in 64.0% of empty frames against 51.0%. AP rewards the recall it holds at high thresholds and never charges for absolute phantom count, so a ranking taken from the published benchmark is not a ranking for deployment.
2. **Both miss more than a fifth of the people present** at their own operating threshold, so the phantoms are not the price of exhaustive recall — both errors are large at once.
3. **Half to two-thirds of person-free frames contain a phantom**, which at 40 Hz is a detector reporting a person who is not there 56 to 127 times per second of empty corridor.

## The detector this argument leads to

Every row below is FROG `official` test, three training seeds, the final architecture measured on 2026-12-03 ("phase 4");
`wp-AUC` is the person-class curve at a 0.5 m association distance, which is the column the published figures above also use.
The architecture is [`PROPOSAL.md`](PROPOSAL.md) as [`ARCHITECTURE.md`](ARCHITECTURE.md) finalised it: per-beam features, a
single-frame ConvNeXt U-Net with a DROW-style vote head (**stage 2**), and an object memory of 64 slots in room coordinates
carrying a learned per-slot state (**stage 3**). **Stage 2 reads one scan per call** — it has no temporal input of any kind —
so every temporal claim below belongs to the memory.

> **FINAL, measured 2026-12-03, three seeds** (`CHANGELOG.md`, phase 4).
> Stage 2 is the network frozen on 2026-10-30, and its three seeds are the freeze's own checkpoints: aggregator-free, trained against a **soft Gaussian** per-beam target (σ = 0.3 m).
> The memory keeps the freeze's structure, a **64-wide** state, **4** heads and a **minGRU** recurrence, with no slot exchange, no learned matching, no coasting head and no chunk curriculum.
> Three things about it changed on 2026-11-25.
> It trains on **out-of-fold** candidates, each training recording's from a stage 2 that never saw that recording, so that it learns to rescore candidates as good as the ones it meets on test rather than ones stage 2 has fitted.
> It reads each candidate's score and place but not stage 2's decoder features, which a fold network does not share with the full one.
> And it holds **64** slots where the freeze held 256, which tie.
> Our wp-AUC is **87.56%** (87.54 / 87.68 / 87.47), sample sd **0.11 pp**, over its own stage 2's **82.79%** (82.76 / 82.70 / 82.90), every annotated test frame; the memory's score is calibrated on val, which moves the operating point and never AP.
>
> **The 86.29% this section quoted before is the freeze's, superseded rather than wrong**: the same stage 2 under an in-fold, 256-slot memory that read the decoder features.
> Out-of-fold training moved the memory's gain over identical candidates from +3.49 to **+4.77 pp**.
> **Argument 2's tracking comparison and the analysis of which phantoms survive were measured on the freeze**, and are quoted below for it.

| | wp-AUC | phantoms per person-free frame | frames holding a phantom | ms/frame, CPU (4 threads) |
| --- | --- | --- | --- | --- |
| LFE-Peaks, authors' weights | 65.2% | 1.39 | 51.0% | 1.10 |
| LFE-PPN, authors' weights | 69.5% | 3.17 | 64.0% | 2.08 |
| DROW3 `T=1`, **trained here** by the authors' protocol ⁶ | 71.75% *(published 73.9%)* | not read | not read | 144.64 ⁶ |
| DR-SPAAM, **authors' published FROG figures** ¹ | 73.7% (`T=1`), 75.6% (`T=5`) | not reported | not reported | 176.85 ² |
| **stage 2 alone**, one scan per call | **82.79%** | 1.64 ³ | not read | 6.52 + 1.48 ⁴ |
| **stage 2 + object memory** | **87.56%** | **0.353** ³ | **22.0%** | **10.55** *(p99 13.12)* ⁵ |

*¹ Cited, not measured here: these are the authors' FROG numbers. ² Measured here, the released network in its
**streaming** form, the published algorithm: one scan encoded a frame against a carried template, one forward pass **per
beam**, which is where the order of magnitude goes. Its windowed form, re-encoding ten scans a frame, reads 938.42 ms.
Every speed in this table and the paper comes from **one matched session on 2026-12-21** ([`COMPARISON.md`](COMPARISON.md),
"How the speed was taken"): the same 2,000 consecutive FROG test scans, in order, batch 1, at the four threads the header
states, every detector under PyTorch's stock CPU wheel, two interleaved rounds on an otherwise idle host. The two
networks retrained afterwards, DROW3 here and DR-SPAAM on JRDB, were timed the same way on 2026-12-22 beside an unchanged
cell that read within 0.5% of the session.*

*³ Each detector at its own operating threshold, over all 72,533 person-free frames: the LFE rows at their authors' 0.3,
ours at the threshold its calibration fixes, 0.5. The whole detector's three seeds read 0.328 / 0.367 / 0.365 (sd 0.022).
The freeze, uncalibrated, read 0.675 at 0.3 from 2.13 candidates. ⁴ The stage-2 and decoding phases of the whole
detector's run, medians of each, not a separately timed run. ⁵ Every seed's whole detector, network, candidate decoding
and the memory, streamed one scan at a time; the median over three seeds and two rounds, in the same session as the
baseline rows, so the rows compare. ⁶ Trained on FROG's training split as the FROG authors' section 5.2.3 describes, one
seed: 2.2 pp under their figure, the closest of DROW3's three retrains here to its published one
([`COMPARISON.md`](COMPARISON.md)). Its released `T=5` form, five times the cutouts, costs 360.09 ms.*

**Three results carry the argument.**

**1. The memory removes phantoms, which is what the problem statement asked for.**
On the 72,533 person-free frames stage 2 alone emits **1.64** detections per frame at its operating threshold — worse than LFE-Peaks, because it is tuned for recall where people exist — and the memory takes that to **0.353**, a **78.5%** cut, a quarter of LFE-Peaks' 1.39 and a ninth of LFE-PPN's 3.17.
A phantom appears in **22.0%** of empty frames, against the published detectors' 51.0% and 64.0%.
What survives was characterised on the freeze, uncalibrated, which cut 2.13 candidates to 0.675 at 0.3, and it holds for that model.
At a 0.9 confidence threshold the contrast was categorical: the published detectors still hallucinate in a third to a half of empty frames, and the freeze did so in **0.15%** of them — 318 detections across three seeds and 217,599 scored frames, one of the three emitting **none at all**.
It is not an artefact of remembering people who have just left: 42.4% of those frames fall within the slots' 10 s fade of someone in view, and restricted to the 41,797 frames beyond that horizon the cut is **larger** (−73.5%, to 0.524 per frame).
What survives is furniture, as the theory says it must — the memory's remaining phantoms recur in the next frame **93.6%** of the time, against **85.8%** for the candidates it filtered and 99.8% for real people (that last figure is the 2026-10-09 measurement and has not been repeated).

**2. The gain is the learned memory, not association.** Every row shares one detector's candidates — the freeze's stage 2,
three seeds, every 5th annotated frame, re-run on 2026-10-31 — so the only difference is what reads them.

| what reads stage 2's candidates | wp-AUC, 3 seeds | against the candidates |
| --- | --- | --- |
| nothing | 82.80% | — |
| SORT, `min_hits = 1` | 82.85% | +0.03 / +0.03 / +0.08 |
| ByteTrack as published | 81.46% | −1.32 / −1.43 / −1.27 |
| the memory's own fade and coast rules, applied *after* the threshold | 74.00% | −9.24 / −9.09 / −8.07 |
| ByteTrack + CBMOT, tuned on validation | 84.13% | +1.37 / +1.26 / +1.35 |
| **the object memory** | **86.29%** | **+3.49 over its own candidates** |

The third row is the sharpest control available: the memory's *own* bookkeeping — the same fade time, coast floor and
unmatched scaling, tuned over a 54-config grid on validation — loses **9 pp** when it runs as a post-hoc rescoring of
thresholded candidates instead of as learned state inside the model. The gain is not the rules; it is where they live.

On these candidates the memory beat a tuned published tracker by **+2.16 pp** (+1.98 / +2.34 / +2.16), with every seed's
bootstrap interval above zero, and GOSPA agreed (0.435 against 0.481). **Where it wins is where the task is hard.** On the
**occluded** stratum it recalls 78.2% of person-observations against the tuned tracker's 71.5% and the raw candidates'
58.8%; on the partially occluded, 90.4% against 86.6%; beyond 8 m, 95.2% against 91.6%. Inside 2 m, where every method is
easy, the tracker is ahead (95.2% against 92.7%). It is also **first to a person**: it detects them on their very first
frame 92.8% of the time against the candidates' 90.5% and the tuned tracker's 80.6%, and it never finds 8 of 672 people
where the tracker never finds 34 — so the tracker's AP is bought partly with latency a follow-me robot pays for. One
column does *not* favour the memory: at a matched false-positive rate the tuned tracker recalls 95.39% against the
memory's 95.17%, so the AP lead is curve shape and operating point, not uniform dominance.

**Phase 4's memory reads the same three stage-2 checkpoints**, so every row of that table but the last still stands.
Its own row would read 87.56%, +4.77 pp over the candidates and +3.43 over the tuned tracker, but scored on every annotated frame where the table scores every fifth, without bootstrap intervals, and with none of the strata above repeated.
Stage 2 reads 82.79% and 82.80% at the two strides, so the frame sample is unlikely to matter; the matched comparison is nonetheless the freeze's +2.16 pp until the replay is repeated on the phase-4 memory.

The ablations locate the mechanism: removing the slot-to-slot attention costs nothing and saves 43% of
the parameters, removing the learned matching costs nothing, and **removing the learned per-slot state is the only ablation that
costs anything** — −1.60 pp of recall at a matched false-positive rate, at 1.9 times its three-sigma bar. Feeding the memory's
state back into stage 2 was measured null in three configurations, including one with a ground-truth prior and no competitor,
and the cause was measured: the prior carries 0.012–0.045% of its layer's input.

**3. It is a real-time detector on a CPU.**
Streamed one scan at a time on four CPU threads at batch 1, against FROG's own 25 ms frame period: **10.55 ms** at the median and **13.12 ms** at the 99th percentile, 42% and 52% of the period — stage 2 6.52 ms, its decoding 1.48 ms and the memory 2.57 ms.
The 64 slots are part of that room: on DROW the memory phase fell from 5.94 ms at 256 slots to 4.23 ms at 64 in phase 4's sweep, under the slower CPU build that session used.
A GPU is no faster at batch 1 — 11.89 ms on FROG in the same session — because a single scan leaves it waiting on kernel launches, so the CPU figure is the one that decides a deployment.
On DROW, JRDB and Sixth-Sense, whose scans arrive more slowly, the 99th percentile is 13%, 25% and 12% of the period (sections "The same detector on DROW and JRDB" and "The same detector on Sixth-Sense").
On the same CPU, a FROG frame costs DROW3's cutout network 145 ms at one scan and 360 ms in its released five-scan form, and DR-SPAAM's streaming form 177 ms: 14, 34 and 17 times as much.

**What the design still owes the reader, and the bound that answers it.** The memory's advantage shrinks as stage 2 improves —
**+5.68 pp** over candidates scoring 77.66%, **+3.69** over candidates scoring 82.2%, and **+2.76** over candidates of the same
82.25% whose stage 2 also reads time — about 2 pp of gain per 4.5 pp of detector improvement, with a straight line reaching zero
near **90.6%**.
Those are in-fold memories, trained on candidates their stage 2 had fitted.
The out-of-fold memory gains **+4.77 pp** over candidates scoring 82.79%, above that line rather than on it, so how fast the gain shrinks is open again for the memory this draft proposes.
Where that extrapolation stops being true is measurable, because a person whose own returns are blocked is not in
the scan and no single-frame detector finds them however good it gets. **A flawless one would reach 99.04% recall here**, so the
memory's irreplaceable territory is the 1.0% of people who are mostly occluded: of its +1.33 pp of recall at a matched
false-positive rate, **+1.22 is on people a better detector could also have found and +0.11 is not**, and the entire
occlusion-only prize is **0.32 pp**. The recall argument for memory is therefore nearly spent, and we do not rest the case on it.
What survives is ranking — the +3.69 pp of AP against +1.33 of recall, and GOSPA at 0.454 against 0.492 — the phantom rate on
empty scenes, and **identity**, which no single-frame detector provides at any quality and which a follow-me behaviour consumes
directly. Room coordinates, the design's central claim, hold under odometry drift: with the pose drifting at a fixed
rate up to 0.1 m/s and 0.5 deg/s, the room-frame memory reads 83.79-84.01% against 83.99% on clean odometry, above the
sensor-frame ablation's 82.57% at every rate, so there is no crossover in that range; the adopted memory moves by
under 0.25 pp. Training with jittered poses costs 0.83 pp and buys nothing. (An earlier reading put a crossover at about
0.015 m/s; its perturbation's rate grew with elapsed time, `../CHANGELOG.md` 2026-11-28.) And the coasting head, which reported a remembered person no candidate supports, fired **0.001 times per
frame** on this recipe: it is described here because the architecture contains it, not because it acts.

## The same detector on DROW and JRDB

FROG is where the architecture was chosen ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 1); DROW and JRDB are where it is tested.
Each is reported on its published split, then on our fixed one, with the flaw that split removes stated in section "Dataset restructuring and experimental design".
Person AP at 0.5 m, every annotated test frame, mean ± sd over seeds where there are several; the whole detector is each seed's calibrated memory on its own stage 2.

| dataset, split | seeds | stage 2 alone | whole detector | the memory's gain | CPU median / p99 | scan period |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FROG, published | 3 | 82.79 ± 0.10% | **87.56 ± 0.11%** | +4.77 pp | 10.55 / 13.12 ms | 25.0 ms |
| FROG, `balanced` | 3 | 77.97 ± 0.20% | **83.75 ± 0.37%** | +5.77 pp | 9.18 / 11.77 ms | 25.0 ms |
| DROW, published, with the range paste ⁷ | 5 | 63.19 ± 1.36% | **76.67 ± 1.06%** | +13.48 pp | 8.58 / 10.33 ms | 78.7 ms |
| DROW, published, without it | 5 | 57.96 ± 2.10% | 73.48 ± 2.61% | +15.52 pp | as above ⁷ | 78.7 ms |
| DROW, `balanced`, with the range paste ⁷ | 3 | 62.78 ± 2.60% | **75.77 ± 2.84%** | +12.99 pp | 8.52 / 10.63 ms | 78.7 ms |
| DROW, `balanced`, without it | 1 | 60.27% | 75.91% | +15.64 pp | as above ⁷ | 78.7 ms |
| JRDB, DR-SPAAM's test, val held out | 3 | 71.25 ± 1.09% | **76.03 ± 1.01%** | +4.78 pp | 14.48 / 17.00 ms | 66.7 ms |

*Speeds: the CPU median and 99th percentile over every seed of the row, two rounds each, in the comparison table's one session (2026-12-21).
The fixed splits are three seeds each since 2026-12-18; DROW `balanced` without the paste stays the one seed it was read at, a screen of whether the fix moves the number.*
*⁷ The range paste, DROW's drop-in since 2026-12-10 ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 4.1), lays training objects from within 2 m out at 2-7 m; it is training-only, so the network and its speed are unchanged.
Each seed is read against the same seed without it, and every one gains, +1.72 to +6.80 pp.
On `balanced` it is neutral: three pasted seeds read 75.77 ± 2.84% against 75.91% for one seed without it.*

**The recipe differs by dataset, and the difference is a stated rule rather than a search per dataset.**
On DROW and JRDB, stage 2 uses ConvNeXt's own per-position LayerNorm in place of the scan-wide normalisation, a depthwise kernel of 5 in place of 7, and a wall augmentation in training: a synthetic room on JRDB, and on DROW a real empty DROW scan laid under the training scan.
The condition for these three is a property of the deployment: **the test places are not in the training recordings**.
It holds for DROW and JRDB and not for FROG, where the same parts cost 0.5-1.8 pp, and every scan statistic we tried as a cheaper test failed to separate the three datasets ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 4.1).
DROW adds what its annotation asks for: a softmax head over its three classes, beam roll, and labels interpolated between its annotated scans.
JRDB's scan is a full circle, so its convolutions pad circularly.
The memory is the same on all three.

**DROW.**
On the published split the whole detector reads **76.67%** over five seeds with the range paste, DROW's drop-in, and 73.48% without it.
The published figures there are DROW3's 71.7% (Beyer et al.), DR-SPAAM's 70.3% (Jia et al.) and Li2Former's 76.4% (Yang et al.), which this now reaches: 0.3 pp above it, inside the seed spread, where without the paste it sat 2.9 pp under.
Those went through their authors' pipelines; through ours, on the same frames, DR-SPAAM's released weights read 69.08% and DROW3's 66.48%, and trained here on DR-SPAAM's DROW recipe, one seed each, DR-SPAAM reads 67.40% and DROW3 at one frame 63.20%.
This pipeline therefore appears to cost published models 1-5 pp, and the like-for-like margins are wider than the published ones.
A DROW seed is worth far more than a FROG one, sd 1.06 pp against 0.11, and 2.61 without the paste; the spread is mostly stage 2's, which the paste narrows too (2.10 to 1.36 pp).
The memory adds 13.5 pp here (15.5 without the paste) against 4.8 on FROG, over the weakest stage 2 of the three datasets, which is the direction FROG's in-fold memories showed as their stage 2 improved.

**DROW did not start here, and how it got here is part of the result.**
The architecture as frozen on FROG, given DROW's own sensor range and label radii and nothing else, read **28.92%** at stage 2 over five seeds and 43.82% whole over two, where DROW3's cutout retrained here at one frame reads 63.20%.
The harness was not the cause: DROW3's released weights read 66.48% through both of our scoring paths.
Nor was fitting: our stage 2 reached 63.6% on DROW's training recordings and 29.5% on its test ones, a ratio of 2.16 against the cutout's 1.05, and networks 15 and 58 times smaller kept a ratio near 2, so capacity is not what memorised.
Read by range the ratio climbed from 1.6 under 2 m to 15.5 past 10 m, where the cutout's stayed between 1.1 and 1.8: past 10 m our stage 2 scored 60.5% AP on the *training* scans against the cutout's 35.0%, and 3.9% on the test scans against its 19.6%, so it was reaching far people with context from the training scenes that the test scenes do not share.
The cause was a deviation from ConvNeXt in our own blocks: each normalised over its channels *and every beam of the scan*, so every beam was rescaled by statistics of the whole training scene, which a new recording does not share and FROG's same-venue test does.
ConvNeXt's own per-position norm took stage 2 from 29.03% to 37.95% on two seeds, and at a kernel of 5 to 40.05% over five, for 1.5 pp on FROG.
The train/test geometry shift was most of what remained: on the geometry-balanced repartition the same stage 2 reaches 0.90 of the cutout on two seeds, against 0.63 on the published split.
The softmax head (+2.7 pp at five seeds), the background transplant, beam roll and the interpolated labels then took seed 0 to 60.64%, and phase 4's five seeds read 57.96%.
Last came the range paste, which lays training objects from within 2 m out at 2-7 m, where DROW's training scans hold few: 63.19% over the same five seeds, every one up.
Several repairs did not hold, each inside DROW's seed spread or worse: a range normalised per scan (28.59%), a per-scan logit level (27.84%), half the training scans cropped to a random window of the scan (26.0%), a field of view gated in metres, a corridor-shaped synthetic room, a coarse temporal convolution in stage 2, whose gain the memory took back, and 35 s training chunks.
More training places of DROW's kind would not have closed the gap either: half of the training places read 31.3% and all of them 29.0%, a flat curve.
One instrument failed rather than a repair: blanking everything beyond 0.75 m of a person at inference, to measure how much the network leans on context, moved the two seeds in opposite directions and raised FROG's scores, because a scan that is mostly "no return" lies outside anything either model trained on; no conclusion is drawn from it.
What remains is not ours alone: LFE, trained on DROW by its authors' own code, reads 22.7% (LFE-PPN) and 17.9% (LFE-Peaks) on test at train / test ratios of 1.55 and 1.77, where its released weights hold 1.13 and 1.10 on FROG and our adopted stage 2 reads 1.70 on DROW, against the cutout's 1.05.
**DROW stays a fair test of cross-recording transfer** — its test places are not its training places, which is the deployment question — and it is the dataset on which this architecture had to change to pass it.

**On DROW's `balanced` split the person result holds and one class does not.**
With the range paste the whole detector reads 75.77 ± 2.84% over three seeds, against the published split's 76.67 ± 1.06%; without it, 75.91% on one seed, inside the published split's five-seed range without it, 69.79-75.93%.
So removing the leak, the geometry shift and the class imbalance together does not move the person result.
The paste, which gains 3.19 pp on the published split, is neutral here.
The other classes are read at stage 2, since the memory takes person candidates only.

| DROW, stage 2 | pedestrian | wheelchair | walker | any class |
| --- | ---: | ---: | ---: | ---: |
| published split, 5 seeds, with the range paste | 63.19% | 80.99% | 55.63%, 581 test walkers | not read |
| published split, 5 seeds, without it | 57.96% | 77.63% | 45.83%, 581 test walkers | 67.83% |
| `balanced`, 3 seeds, with the range paste | 62.78 ± 2.60% | 70.83 ± 3.66% | **20.51 ± 4.41%**, 390 test walkers | 70.01 ± 3.02% |
| `balanced`, 1 seed, without it | 60.27% | 69.55% | **7.64%**, 390 test walkers | 67.99% |

**DROW's walker AP measures how near a split's walkers are.**
DROW's walkers come from 25 places, but each split's test draws them from two or three: 97% of the published test's 581 walkers come from one recording, 78% of `balanced`'s 390 from another, and 62% of `geometry-balanced`'s 179 from a third.
Stage 2 reads a walker near the sensor on every split and loses it further out on every split, and the published test is the one whose walkers are near:

| test walkers found as walkers | within 2 m | 2-4 m | 4-7 m | past 7 m | walker AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| published split | 84% of 210 | 35% of 274 | 1% of 88 | 0 of 9 | 47.46% |
| `balanced` | 93% of 28 | 17% of 88 | 1% of 160 | 0 of 114 | 7.64% |
| `geometry-balanced` | 67% of 12 | 58% of 33 | 17% of 48 | 0 of 86 | 4.72% |

Stage 2 at seed 0, the per-class merge radii, each label paired with a detection of its own class first, at the scorer's threshold of 0.3.
36% of the published test's walkers lie within 2 m, against 7% of either repartition's: its recording keeps one walker user 1-3 m from the robot.
Within 2 m `balanced`'s model reads a recording it never trained on no worse than the published model reads its own: recall 93% against 76%, 0.033 false walkers a frame against 0.061.
Its walker AP there is still 42.23% against 69.68%, because its test holds a seventh as many near walkers (0.012 a frame against 0.086) among as many near pedestrians and wheelchairs, so the same false walkers weigh seven times as much.
Past 2 m the wheelchair takes the class: 39% of the published test's walkers at 2-4 m and 56% of `balanced`'s.
So neither the walking aid nor the labelling sets the published test's recording apart; its walkers are near.
Nor does the side of the user the sensor sees: 68% of that recording's walkers show their user from behind, against 17% of `balanced`'s test recording, and within 2 m the published model finds that recording's walkers from behind, the side and the front alike (81, 89 and 89%).
On the beams a labelled walker covers, the softmax gives the walker 5% of its mass on `balanced`'s test, against 25% on the published split.
Past 2 m the class does not carry: on its own training split stage 2 finds 92% of the walkers at 2-4 m and 77% at 4-7 m (five seeds), against 36% and 2% of the held-out test's.
The beams are there: `balanced`'s held-out walkers at 2-4 m take in as many beams as its training walkers at that range (16.9 against 16.7) and are found 17% of the time against 97%.
So what stage 2 learns of a distant walker is its training walkers, not the class, and on a recording it has not seen the softmax hands that walker to the pedestrian and the wheelchair (at 2-4 m the walker's mass falls from 0.67 to 0.18).
Only past 7 m do the beams run short, and there even training walkers are found a fifth of the time.
Over the five seeds the published test's walker AP reads 65.03 +- 7.27% within 2 m, 58.31 +- 4.06% within 4 m, 47.53 +- 4.20% within 7 m and 45.83 +- 3.88% overall.
A pedestrian in a walker's place is the minority outcome. DROW labels a walker's user as a person too, mostly 0.3-0.8 m from the walker's own label: 77-97% of walkers have a person label within 0.8 m, 0-12% within 0.3 m. That pedestrian detection belongs to the person.

**JRDB.**
On DR-SPAAM's test, with val held out of training, the whole detector reads **76.03%** over three seeds.
The published figures on the same 10 recordings are DR-SPAAM's 84.9% and DROW3's 82.9% (Jia et al., *ICRA* 2021, Table II), 7-9 pp above, trained on 17 recordings where ours trains on 14 and with the checkpoint chosen on test.
Li2Former's 81.4% is not comparable: it is read on a slice cut from JRDB's 3D point cloud, not on its 2D lasers.
The like-for-like reference, DROW3's cutout retrained here on these files under DR-SPAAM's own JRDB recipe, reads 71.71% at one seed: level with stage 2 alone and 4.3 pp under the whole detector.
DR-SPAAM itself, trained here on its authors' own JRDB recipe -- ten scans, its 17-beam attention window wrapped round the circle, 20 epochs, last weights -- reads 70.91% in its streaming form at one seed: 0.8 pp under DROW3's one-scan retrain and 5.1 pp under the whole detector, where on DROW its ten scans added 4.2 pp.
The authors' 84.9% stands 14.0 pp above it, and their DROW3 figure 11.2 pp above DROW3's retrain: the same gap for both, which reads as their training and checkpoint choice, not as one detector's.
**JRDB is also the one dataset that labels identities.**
Passed through a gallery that hands a lost identity to a newcomer who appears soon after and near where it was lost, its radius and wait chosen on val, the memory's slots reach an IDF1 of **51.08 ± 1.49%** against SORT's 50.84 ± 0.36% under its own val-chosen gallery: a tie on identity, with the memory ahead on detection, MOTA 42.83% against 34.69%.

**What the three datasets agree on.**
The memory adds to every one: 4.8, 15.5 and 4.8 pp on the published splits, 6.3 and 15.6 on the fixed ones.
The detector runs inside every sensor's scan period on four CPU threads, at 27-75% of it at the 99th percentile.
Where a fixed split moves a number, it is not DROW's person result.
On DROW it is the walker class, and what moves it is range: every split reads a walker within 2 m and loses it past, and the published test is the one whose walkers are near.
On FROG it is the test's composition: 19.1% of `balanced`'s test frames hold nobody and can only cost precision, and on the freeze, read on identical frames, 2.44 of the 3.80 points that `balanced` cost were that composition ([`../memory/performance-log.md`](../memory/performance-log.md)).

## The same detector on Sixth-Sense

Sixth-Sense is read with JRDB's recipe: trained on the camera's crop, the crop-trained weights wrapped circularly and read on the full circle.
**Its memory is fed the full circle**, with its loss kept inside the camera's view, where the training labels are.
That is the one change from phase 4's recipe, and the reason is measured below.
Person AP at 0.5 m on the published split, three seeds, the test's frozen rows unscored.

| view of the test | stage 2 alone | whole detector | the memory's gain | the authors' model |
| --- | ---: | ---: | ---: | ---: |
| the full circle, OptiTrack | 69.36 ± 2.77% | **74.50 ± 4.11%** | +5.14 ± 2.49 pp | 71.68% |
| inside the camera's view, OptiTrack | 56.62 ± 2.59% | 58.99 ± 4.40% | +2.37 ± 2.46 pp | 64.53% |
| inside the camera's view, the body tracker's labels | 71.79 ± 2.48% | 76.12 ± 3.61% | +4.34 ± 2.66 pp | -- |

On the full circle, the view the robot deploys, the whole detector sits 2.8 pp above the authors' released model scored the same way, and inside the camera's view 5.5 pp under it.
It costs 10.81 ms a scan on four CPU threads against their 2.65 ms; at the 99th percentile it takes 12% of the 100 ms scan period.

**Why the memory is fed the full circle.**
Trained on the crop, as phase 4 trained it, the memory lost on the test's crop on every seed while gaining on val; with the frozen rows unscored its gain reads -0.70 ± 6.20 pp inside the camera's view and +2.95 ± 6.54 on the circle.
Two causes were measured without training.
*The frozen rows*: a scene that keeps its place relative to the robot looks to the memory like a still object kept in view, so its slots grow old and the memory lifts them; it made 57-78% of the test's person-like objects on old slots, and leaving those rows unscored took most of the loss away.
*The panning head*: on every other dataset a candidate's precision rises with its slot's age (DROW 3.3% to 13.3%, FROG 10.9% to 46.6%, JRDB 15.7% to 25.0%), and the memory's gain rests on people on old slots.
On the crop it is the reverse: a person stays in view a median 1-1.5 s and returns on a new slot, while a fixed object is found where its slot left it, so at 1-3 m the test's old-slot candidates are 16-18% people against 46-50% over the full circle.
Fed the full circle, the memory sees people keep their slots, and gains on eight readings of nine at under half phase 4's seed spread; the ninth, seed 0 inside the camera's view, reads -0.44 pp.
A lever discounting slot age was not built, since it would cost every dataset where an old slot is evidence for a person.

**The fixed splits**, three seeds each, read as the published split is, the memory fed the full circle and the frozen rows unscored:

| split | view | stage 2 alone | whole detector | the memory's gain |
| --- | --- | ---: | ---: | ---: |
| `balanced` | the full circle, OptiTrack | 68.29 ± 0.69% | **75.71 ± 1.04%** | +7.42 ± 0.54 pp |
| `geometry-balanced` | inside the camera's view, the body tracker's labels | 74.58 ± 0.71% | **79.16 ± 0.56%** | +4.58 ± 0.83 pp |

`balanced` lies inside the published split's spread for the same memory (74.50 ± 4.11% on the circle), and its val reads stage 2 at 87.42%, as easy as the published val: the 18-minute near-replay was a real flaw and not the cause of the test's gap.
`geometry-balanced` changes test, so it compares with no published figure.
On both, the memory gains on every seed, where phase 4's crop-trained memory, at one seed, read 73.02% and 74.56% whole, -1.01 pp under stage 2 on `geometry-balanced`.

**The range paste is recommended for Sixth-Sense, and its test cannot show it.**
On the published test, stage 2 with the paste ties in every view, but that test holds 162 of its 3,715 tracker-labelled people at 4-7 m, and stage 2 finds nobody past 4 m on the OptiTrack crop with or without the paste.
`geometry-balanced`'s test holds 1,359 of 9,057 there, and with the paste stage 2 gains +1.01 pp, up in every range band, at one seed and inside the spread.
Both screens predate the frozen rows' treatment and were read with them scored.

**Against the third parties, this is the one row TAKHeLiPeD does not lead.**
Each third party was trained here at one seed by its own recipe and read as the row is, on the full circle against OptiTrack with the frozen rows unscored.
DROW3 and DR-SPAAM were trained the way TAKHeLiPeD's memory is, on the full circle with the loss inside the camera's window; LFE on the camera's crop, since trained the window way its Peaks head collapses to 35.88%, a cause not yet found.

| detector | person AP at 0.5 m |
| --- | ---: |
| DR-SPAAM, streaming | 79.69% |
| DROW3 | 79.25% |
| LFE-Peaks | 78.33% |
| **TAKHeLiPeD**, three seeds | **74.50 ± 4.11%** |
| the authors' released model | 71.68% |
| LFE-PPN | 42.54% |

**The gap lives outside the camera's window.**
Cut on the same 6,934 frames, with each detector's detections from the pass its cell came from, TAKHeLiPeD trails DR-SPAAM by 0.7 pp and LFE-Peaks by 2.7 inside the window, where the labels it trained on are, and by 6.2 and 4.0 outside it, where 86% of the test's people stand.
All three learnt people from the window's labels alone; outside it each reads beams no label taught it about, and TAKHeLiPeD carries least of what it learnt there.
The cut says where the gap lives, not why: a stage 2 trained the window way, as its memory and DR-SPAAM were, is the run that would separate the training regime from the model (`../memory/performance-log.md`).

## Model extensions: temporal reasoning on top of a frozen detector

Before proposing an architecture, the cheapest possible use of temporal information: leave the published detectors and their weights untouched, and add a stage *after* them. We built three such stages — a standard tracker, a world-location persistence map, and a background model from raw scan returns — together with one non-temporal control, the detector's own merge radius, and two oracles that bound what any stage of this kind could reach.

**All of them are priced in one currency.** Every stage below trades false positives for false negatives along a monotone curve with no interior optimum, so no single operating point summarises it and average precision alone hides which side paid. We therefore report, beside AP, the **exchange rate**: false positives removed per false negative added, measured on populated frames, where a filter can destroy a person as well as a phantom.

### A standard tracker

We use **SORT** (Bewley et al., *ICIP* 2016) with its track management followed exactly — confirmation requires `min_hits` *consecutive* matches, `hit_streak` resets on any missed frame, coasted tracks are not reported, and the early-frame grace period is preserved — over a constant-velocity Kalman filter. Two deviations, both forced by the setting rather than chosen: association uses Euclidean distance rather than IoU, because these detections are points on the ground plane and have no bounding boxes (circle IoU is a monotone function of centre distance, so it is the same gate relabelled); and track state is compensated for the robot's own motion each frame from odometry, because SORT assumes a static camera while this robot translates 1.88 cm and rotates up to 0.4° per frame. The tracker is fed **every raw frame at the sensor's full rate**; only the scored subset reaches the metric.

| | min_hits | AP | FP/frame | FN/frame | FP:FN | FP/frame<br>person-free | frames with<br>a phantom |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **LFE-Peaks** | *none* | 65.1% | 1.76 | 0.63 | 2.77 | 1.39 | 51.0% |
| | 1 | 65.1% | 1.64 | 0.65 | 2.53 | 1.33 | 50.5% |
| | 3 | 63.6% | 1.43 | 0.72 | 1.98 | 1.21 | 49.1% |
| | 5 | 62.3% | 1.30 | 0.78 | 1.65 | 1.13 | 48.1% |
| | 10 | 59.5% | 1.07 | 0.92 | 1.16 | 1.00 | 45.9% |
| | 20 | 53.7% | 0.83 | 1.16 | 0.71 | 0.84 | 42.1% |
| | 50 | 40.1% | 0.55 | 1.66 | 0.33 | 0.57 | 32.6% |
| **LFE-PPN** | *none* | 69.6% | 5.03 | 0.38 | 13.42 | 3.17 | 64.0% |
| | 1 | 69.5% | 4.92 | 0.38 | 12.98 | 3.09 | 63.6% |
| | 3 | 68.5% | 4.40 | 0.44 | 10.03 | 2.77 | 62.1% |
| | 5 | 67.3% | 3.95 | 0.52 | 7.64 | 2.52 | 60.8% |
| | 10 | 62.6% | 3.03 | 0.75 | 4.03 | 2.05 | 57.8% |
| | 20 | 50.6% | 1.88 | 1.27 | 1.48 | 1.41 | 51.9% |
| | 50 | 22.4% | 0.72 | 2.29 | 0.32 | 0.57 | 34.7% |

*Both detectors at their recalibrated merge radius of 0.30 m (`CHANGELOG.md`, 2026-09-11).
Every column here, AP included, is read on every 5th populated frame, so the `none` rows read 65.1 / 69.6% where the results table's AP over every annotated frame reads 65.2 / 69.5%.*

**There is no operating point to find.** Both curves are monotone: false positives fall and false negatives rise without turning, so `min_hits` is not a parameter with an optimum but an exchange rate — and the rate *worsens* the harder it is pushed. For LFE-Peaks it buys 3.85 false positives per false negative added at `min_hits = 3`, 2.39 at 10, and 1.18 at 50.

**What tracking buys, priced in AP** (phantoms removed is the reduction in person-free false positives per frame, from the rows above):

| min_hits | LFE-Peaks<br>phantoms removed | LFE-Peaks<br>AP cost | LFE-PPN<br>phantoms removed | LFE-PPN<br>AP cost |
| --- | --- | --- | --- | --- |
| 1 | 4.3% | <0.1 pp | 2.5% | 0.1 pp |
| 3 | 12.9% | 1.5 pp | 12.6% | 1.1 pp |
| 5 | 18.7% | 2.8 pp | 20.5% | 2.3 pp |
| 10 | 28.1% | 5.6 pp | 35.3% | 7.0 pp |
| 20 | 39.6% | 11.4 pp | 55.5% | 19.0 pp |
| 50 | 59.0% | 25.0 pp | 82.0% | 47.2 pp |

**Halving the phantom rate costs 19 to 25 points of AP.** And even at `min_hits = 50` — 1.9 seconds of unbroken confirmation, which is also 1.9 seconds of latency before a real person is first reported — **32.6% and 34.7% of person-free frames still contain a phantom**, at a cost of 25.0 and 47.2 points of AP. The phantom rate cannot be driven toward zero by temporal association at any price; it can only be exchanged for detections.

This is the quantitative form of the persistence result. A confirm-then-report rule can only remove a phantom that fails to reappear, and 88.3% of LFE-Peaks' phantoms reappear in the very next frame — so the reduction available cheaply (13% for 1.5 pp) is close to the transient fraction, and everything beyond it is bought by discarding real detections rather than by discriminating between the two classes.

**Two expectations we got wrong, recorded because they constrain the next step.** First, we predicted LFE-PPN would benefit *more* from tracking, having the larger transient fraction (22% against 12%). It does not: up to a third of phantoms removed, the two detectors pay almost exactly the same AP per point of reduction (5.6 pp for 28.1%, 7.0 pp for 35.3% — 0.20 pp per point on both), and LFE-PPN is cheaper only beyond that. **The transient fraction does not predict how much a tracker helps.** *(An earlier draft reported LFE-PPN benefiting less, and proposed phantom density as the mechanism; that was measured at LFE-PPN's pre-recalibration merge radius of 0.8 m and does not survive re-measurement.)* Second, we repeated the whole sweep with a deployment-oriented tracker variant that confirms on total rather than consecutive hits and reports coasted tracks; at matched false-positive rates the two trace the same curve to within about a point of AP. **The result is not an artifact of the tracker's design.** A third check, with a 2022 tracker, sharpens rather than overturns it: ByteTrack (Zhang et al., *ECCV* 2022), which starts tracks only from confident detections and lets weak ones extend them, trades **27.6** false positives per false negative on LFE-PPN at `min_hits = 1` against SORT's 10.4, and about as SORT does on LFE-Peaks (4.4 against 4.1) -- still below the merge radius on both (`RESEARCH.md` §7.4.7).

### A non-temporal control: the merge radius

The detector's own merge radius — the distance below which two centroids are read as one person — trades the same two quantities along the same monotone curve, and it trades them far better. At **matched false-positive reduction** for LFE-Peaks, roughly 0.33 phantoms per frame, SORT at `min_hits = 3` adds 0.087 false negatives per frame while widening the merge radius from 0.30 m to 0.40 m adds **0.015** — an exchange rate of **21.9** against SORT's **3.8**, and **5.8x cheaper** in false negatives. LFE-PPN agrees: the radius removes 0.941 FP/frame for 0.015 FN/frame (~63 per false negative) where SORT removes 0.626 for 0.064 (9.8). Across radii from 0.20 m to 0.50 m recall moves only 1.8 percentage points while duplicate detections fall eighteen-fold.

This does not rescue the single-frame setting — the radius saturates exactly as the tracker does, leaving well over a phantom per frame at any setting, and it has no optimum either — but it does establish that association is not merely insufficient, it is *dominated* at its own job by a post-processing constant. **Whatever the case for temporal reasoning is, it cannot be that a stage after the detector is the cheapest available way to remove a false positive**, and every stage below is held to this price rather than to doing nothing.

### How far any such stage could reach: two oracles

The tracking result bounds what *association* can achieve; it does not bound what temporal reasoning could achieve, and conflating the two would let a weak method stand in for a class of methods. We therefore measure the second directly, with an oracle that is agnostic to mechanism: treating every annotated person as a trajectory, a miss counts as recoverable if that same trajectory was detected both before and after it within a horizon `h`; treating every prediction on a person-free frame as a trajectory, a phantom counts as removable if its longest consecutive trail is shorter than `h`. Sweeping `h` separates two horizons the literature has always reported as one. **Gap-bridging saturates early** — 90% of the available recall gain is reached by **5 s** and 95% by **10 s**, lifting LFE-Peaks from 75.9% to 85.5% recall and LFE-PPN from 83.8% to 90.5% — whereas **trail-rejection is still climbing where the other has finished**, reaching 79.8% of LFE-Peaks' phantoms at 10 s, 89.7% at 20 s and completing only at **30 s**. The recall half stops where it does for a reason that is a property of the venue rather than of any model: ground-truth person trajectories have a median duration of **4.5 s** and only **0.9%** survive 30 s — carrying 5.5% of all person-observations — so beyond that horizon there is nothing left to bridge. The phantom side inverts under the correct weighting — **3.0%** of LFE-Peaks' phantom trajectories reach one second, but those carry **62.7%** of its phantom detections, and the 0.2% reaching ten seconds still carry 20.2% — so almost every phantom *trajectory* is a single-frame flicker while almost every phantom *detection* belongs to a handful of very long-lived ones, and **the object that must be remembered longest is never a person**. This is not an artifact of the observation window: the person-free run is 200 s long and the longest trail in it is 24.0 s.

**The precision half of that oracle bounds removal, not discrimination, and the difference turned out to be most of the story.** It was measured on person-free frames, where every detection is a phantom and a filter cannot destroy a true positive. We therefore re-measured it where it must discriminate: on all 50,088 populated frames of the test recording, with trails built by nearest-neighbour association over every detection and the filter charged for every person it removes.

| acausal filter, LFE-Peaks | best exchange rate | at |
| --- | --- | --- |
| trail length, no gap tolerated | **2.37 FP per FN** | 0.10 s |
| **world-frame displacement** | **2.58** | 0.10 m |

Displacement is the right feature — the separating claim was always that *a person eventually moves and a chair never does*, which is displacement rather than persistence — and at 0.30 m it removes 36.0% of phantoms for 10.7% of true positives. But even with perfect hindsight on the right feature, **the best filter does not even match a standard tracker, and is 8.5 times worse than a post-processing constant.** *(Both rows were 2.43 and 4.20 in earlier drafts. The trail-length row moved with the frame-rate correction; the 4.20 is not reproducible: neither the heading-wrap fix (0.05 of the fall) nor LFE-Peaks' earlier merge radius (2.47 at 0.40 m) brings it back, and the code it was read with was never committed — `CHANGELOG.md` 2026-10-10 and 2026-11-27.)* And the ceiling is **association-limited**: in FROG's crowds (~3.9 people per frame) nearest-neighbour association merges a person's detections into a nearby phantom's trail, which then carries the phantom's low displacement, so a filter aimed at the chair destroys the person. A trail cannot be filtered better than it can be formed.

The recall half is untouched by this correction: it follows annotated identities, so its association is perfect by construction, and its +9.6 and +6.7 points of recall remain the largest measured headroom in this study.

### Remembering where the furniture is

If the phantoms are furniture, the obvious remedy is to remember where furniture is: accumulate evidence per world location over tens of seconds and suppress detections standing where something has persisted. The oracle above had already lowered the ceiling on this; we built it anyway, twice, because a location-keyed map needs no trails and no association and so is not bound by the association limit.

| mechanism | keyed on | best exchange rate,<br>LFE-Peaks | LFE-PPN |
| --- | --- | --- | --- |
| **persistence map** — exponentially forgetting count of detections per ego-compensated world cell | world cell | **0.57** | — |
| **background model** — raw scan returns per world cell, background if hit *rate* and observed *span* both exceed thresholds | world cell | **1.90** | **3.32** |

The persistence map fails because **people revisit locations**. On person-free frames, at 0.50 m cells and a 30 s horizon, it removes 77.5% of phantoms; on populated frames the same setting removes 73.8% of *all* detections and takes recall from 79.3% to 23.2%. It is not discriminating; it is suppressing whatever it has seen before, and museum visitors queue at the same exhibits and walk through the same doorways.

The background model was designed against exactly that failure. It accumulates **returns** rather than detections — a chair reflects a beam whether or not anything detects it — and requires both a high hit *rate* and a long observed *span*, so that each of the three confusable cases is excluded by a different condition: a busy corridor cell has a long span but a low rate, someone standing still for five seconds has a high rate but a short span, and only a chair has both. It still fails:

| min span | min rate | phantoms removed | true positives lost | exchange rate |
| --- | --- | --- | --- | --- |
| 1 s | 0.95 | 45.4% | 45.5% | 0.72 |
| 10 s | 0.95 | 5.3% | 2.0% | **1.90** |
| 30 s | 0.30 | 11.3% | 6.4% | 1.29 |
| 100 s | any | **0.0%** | 0.0% | — |

*LFE-Peaks, all 50,088 populated frames of the test recording. LFE-PPN's best is 3.32, removing 3.5% of phantoms for 2.0% of true positives, and 2.53-2.85 wherever removal is substantial.*

The reason is structural, and the table shows it directly: requiring a location to have been under observation for 30 s admits only **11.3%** of phantoms, and requiring 100 s admits none. **On a robot that drives past its environment rather than watching it, how long something has been at a location measures how long the robot looked, not whether the object is furniture** — and "briefly observed" is precisely what a person is too. This also explains the 89.7% that motivated the attempt: removing everything short-lived is safe only on frames containing nobody to destroy. The failure is one of mobility rather than of physics, and a stationary or slowly patrolling platform, whose observation span is set by the scene instead of by its own path, would change the premise.

### What the extensions establish

| stage after the detector | causal | LFE-Peaks | LFE-PPN |
| --- | --- | --- | --- |
| persistence map over detections | yes | 0.57 | — |
| background model over scan returns | yes | ~1.80 | 2.92 |
| trail-length filter | **no** — oracle | 2.37 | — |
| **displacement filter** | **no** — oracle | **2.58** | — |
| SORT, `min_hits = 3` | yes | **4.06** | withdrawn ³ |
| **merge radius, 0.30 → 0.40 m** | yes | **21.9** | **~63** |

*False positives removed per false negative added, populated frames, best setting of each.*
*³ LFE-PPN's SORT rate was derived from figures measured before its `nms_radius` was recalibrated, and the claim built on it — that LFE-PPN benefits less from tracking — did not survive the re-run (`CHANGELOG.md` 2026-09-11). It is withdrawn rather than corrected.*

**Nothing built on top of a frozen detector beats a post-processing constant, and no temporal stage — not even an acausal oracle on the right feature — beats a plain tracker.** The ordering is the same on both detectors wherever both were measured, and the restatement of 2026-10-10 strengthened it: the displacement oracle, which earlier drafts put above SORT at 4.20, is **2.58** against SORT's 4.06 once it is measured on detections from the recalibrated detector. Every temporal stage tried on a frozen detector therefore sits between 0.57 and 4.06, while simply widening the merge radius returns **21.9**.

The failures share two causes, and neither is the horizon. **Association:** the tracker's single match radius cannot be tight enough for FROG's crowds and loose enough for one person's own motion at once, and the best displacement filter is capped by exactly that association. **Keying:** memory indexed by world location, on a platform that moves through its world, records the robot's path rather than the scene's structure. The horizon argument survives both — the separating evidence still lives at tens of seconds, and the recall half of the oracle, which assumes neither a radius nor a location, is still worth +9.6 points — but the negative results constrain what can reach it. **The memory must be keyed by object rather than by place, its association must be learned rather than set by a radius, and its evidence must reach the detector before the threshold rather than after it**: a stage after the threshold can only delete detections or coast tracks, while a fifth of LFE-Peaks' misses (4.4 points of recall) sit in the 0.1-0.3 band of its own probability map, where evidence from memory could lift them. Thirty seconds at FROG's 26.2 Hz is **786 frames**, which is infeasible as a feed-forward window over 720 beams and unremarkable as a recurrent state over a handful of objects — and that arithmetic, rather than any appeal to expressiveness, is our argument for a recurrent architecture. The design that follows from these constraints is [`PROPOSAL.md`](PROPOSAL.md).

## Limitations

What this study cannot claim, in one place. These bound the claims above; the design-time risks that are not
results -- a person who has not moved yet cannot be judged by movement, and odometry drift limits how long a slot's
position stays trustworthy -- are in [`PROPOSAL.md`](PROPOSAL.md) sections 11 and 14, and how to read any individual
number is in [`../memory/interpreting-evaluation.md`](../memory/interpreting-evaluation.md).

**Scope.**
Four datasets: FROG, DROW, JRDB and Sixth-Sense, each on its published split and on the fixed splits the dataset section describes.
The argument from theory to the model extensions is FROG's, on its published split unless a row says `balanced`.
Sixth-Sense's test is one recording with three people, labelled by OptiTrack, which loses a person's marker on 37.9% of its rows; its first 140 s are left unscored for a frozen laser.
FROG and DROW carry **no identities**, so the FROG tracking comparison is a detection comparison against trackers; the only identity metrics here are JRDB's.

**Evidential strength.**
The headline rows are phase 4's: three seeds on FROG, JRDB and Sixth-Sense and five on DROW, mean ± sd.
Each fixed split is **one seed**, a screen of whether the fix moves the number rather than a finalised figure.
The architectural and design-rule screens were made on the freeze, **one seed each against its three-seed control** (86.11 / 86.33 / 86.43, sd 0.17 pp), so "inside the range" means *no evidence of a difference* and never equivalence; the bar is 1.32 pp and nine questions tie inside it.
The design-rule screen additionally ran with the `selective` recurrence, which ties with the adopted minGRU within 0.52 pp ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 2).

**Speed.** Every `ms/frame` is this host, one session (2026-12-21; the two networks retrained after it, 2026-12-22), CPU at four threads and batch 1.
Published figures are their authors' hardware and are quoted, never compared directly; a GPU number does not stand in for a CPU one.

**The baselines.**

- **Whether LFE's 65% is its architecture or its training**, which this study cannot currently separate and states as a limitation. Their published recipe never shuffles its training frames and early-stops on a validation loss computed over frames drawn from the recordings it trains on, so the gap may be partly theirs to close rather than ours to claim. A port of their network -- released as an inference graph only -- was attempted and dropped: 29 convolutions reproduce in order, but two blocks' dataflow did not resolve without a shape-inference pass over the graph. Until that is done, every comparison here is against LFE **as published and as released**, which is the fair comparison to make and not the only one worth making.
- A residual +2.1pp on our LFE-Peaks reproduction was traced to our own merge radius and closed; a residual mislocalisation in our LFE-PPN decoder, visible only at the 0.3 m association distance, remains open.
- **Li2Former has no FROG number, ours or theirs, and the reason is now measured rather than asserted.** It is the
  strongest published figure on DROW (**76.4%** AP at 0.5 m, 72.5% at 0.3 m) and its authors never evaluated it on
  FROG, so the cell can only be filled by training their network here. Their code is released (GPL-3.0, so it is
  downloaded and called rather than vendored) with **no weights and no training recipe**, and trained here on DROW
  under their own configuration it reaches **48.1%** at 0.5 m and **40.5%** at 0.3 m -- 28.3 and 32.0 points short of
  their own published figures. One inference pass scored four ways, crossing our decoder and metric with theirs,
  prices the entire decode-and-score path at **+0.1 pp** and **+0.5 pp**, so the gap is in the weights and the
  training rather than in this harness. A FROG number from a port that misses its own DROW figure by 28 points would
  not be Li2Former's, so this draft quotes their DROW figures as published and makes no FROG claim for them. Their
  regression objective also turns out to carry an escape basin past 0.70 m of vote error, which is reported as a
  property of the released objective and not fixed (`../memory/performance-log.md`).
  Their own recipe, batch 16 for 40 epochs, was probed on DROW last: it fits this GPU only with its activations
  recomputed, then took ~27 minutes a step and ran the host out of committed memory, twice, the second time on a
  host freed of every other job, and would need up to ~150 h
  where it could run. Li2Former is therefore an honest skip on FROG, JRDB's 2D lasers and Sixth-Sense, each cell
  left empty with that reason (`COMPARISON.md`).

---

## Future work

**Detectors specialised by range** (owner, 2026-11-28). On every dataset the detector reads best between 1.5 and
5 m and worst under 1 m, where the band trails the best one by at least 10 pp; beyond 5 m it degrades on DROW and JRDB, whose
scans are sparsest there. The near and the far band fail differently -- on JRDB the near band over-reports (false
positives beside and away from people) while the far band misses -- and an input sized in degrees sees a near person
over a hundred beams and a far one over a handful. One network across the whole scan is the design argued for here;
whether a near-range and a far-range detector, or a range-conditioned head, would serve each band better is left as
a proposal. It was not pursued because the measured gaps are moderate, the near band beats the cutout baseline on
DROW, and the input-side and decode-side repairs screened for the near band moved it by about a point at stage 2 and
tied end to end. Split by cause, the errors are the same in every band: people whose candidate scored below the
threshold, and confident detections on no one, a ranking failure rather than a geometric one; only where the scan is
thinnest -- under 1 m on DROW -- do people go missing for want of any candidate.

## Reproducing every number in this document

Setup, once:

```bash
pip install ./library                     # library + FROG/DROW data + bundled LFE ONNX weights
pip install -r utils/requirements.txt
```

Use `.venv/Scripts/python.exe` directly on Windows; `python3` resolves to a Store stub here (`memory/gotchas.md`). All commands run from `utils/`.

| What it produces | Command |
| --- | --- |
| **Both result tables** in full — AP, FP/frame, FN/frame, FP:FN on the populated split, FP/frame and phantom-frame rate on the person-free one, for every tracker setting | `python tracker_sweep.py --tracker sort --max-age 1 --min-hits 1 2 3 5 10 15 20 30 50` |
| The same sweep with the coasting variant — the tracker-design robustness check | `python tracker_sweep.py --tracker simple --max-age 5` |
| **The phantom / duplicate decomposition** and the **persistence** figures | `python phantom_analysis.py` |
| **Both horizon curves**, the trajectory-duration tables and the saturation points | `python horizon_sweep.py --detector lfe-peaks` (and `--detector lfe-ppn`) |
| **Recall stratified by range**, the sub-threshold miss budget and the close-pair residual | `python range_probe.py` |
| **The scale-vs-capacity answer** and the Cover & Hart bracket | `python repr_probe.py` |
| **The merge-radius exchange rates** against SORT | `python nms_sweep.py --skip lfe_ppn --score-by operating-point` |
| **The displacement and trail-length oracles** on populated frames | `python horizon_sweep.py --discrimination` (add `--max-gap 26` for the gap-tolerant row) |
| **The persistence map** | `python persistence_map.py` |
| **The background model** | `python persistence_map.py --background` |
| **AP against the published figures** on the benchmark split | `python evaluate.py --dataset frog --frog-mode official --split test --eval-stride 5 --lfe-peaks --lfe-ppn --no-bench` |
| **False positives on person-free frames**, swept over operating thresholds | `python evaluate.py --dataset frog --frog-mode transferred --split test --lfe-peaks --lfe-ppn --no-bench` |
| **AP at the tighter association distance** the benchmark also reports | add `--eval-r 0.3` to either `evaluate.py` command |
| **The shuffled-history ablation** (temporal ordering is worth 0.5pp) | `python evaluate.py --dataset frog --split test --spacetime-cnn <ckpt> --eval-history-mode shuffle --no-bench` |
| **Dataset composition** for every partition | `python -c "from takheliped.datasets import FROG_Dataset; [FROG_Dataset(split=s, mode=m) for m in ('official','transferred','balanced') for s in ('train','val','test')]"` |
| **DROW's fixed partitions**, regenerated by the integer program, with each split's size, enclosed share and class labels | `python drow_geometry_partition.py` |
| **The detector at its final seeds** on every dataset: training, calibration, every score, the phantoms, JRDB's identities and the matched CPU sweep | `python queue_phase4.py` (a `run_queue.py` chain; `--list` names its jobs) |
| **DROW `balanced`**, one seed, trained and read as phase 4 read the other splits | `python queue_drow_balanced.py` |
| **Sixth-Sense's memory fed the full circle**, seeds 0 and 2 beside the screened seed 1, read in every view without the frozen rows | `python queue_sixth_sense_window_seeds.py` |
| **A trained detector scored on a split**, the way every row of the DROW and JRDB table was read | `python train_takheliped.py score --dataset drow --frog-mode balanced --stage2 <ckpt> --memory <ckpt> --test-strides 1` |

Three things worth knowing before running these.

- **`tracker_sweep.py` caches detections to disk** (`utils/.tracker_cache/`) on first run and replays them through every tracker setting, so the first invocation takes several minutes and later ones are fast. `--no-cache` forces re-detection.
- **`horizon_sweep.py` also caches** (`utils/.horizon_cache/`): it runs the detector once, then sweeps both horizon axes analytically over the cached tracks, so only the first invocation per detector is slow.
- **`range_probe.py`, `repr_probe.py` and `persistence_map.py` cache too** (`utils/.range_cache/`, `utils/.repr_cache/`, `utils/.persist_cache/`). `range_probe.py` reports recall at a **single operating point** (`--thresh`, default 0.3), which is not AP and must never share a column with one.
- **`--eval-stride 5` thins what is *scored*, never what the tracker sees.** A tracker is a deployment-time filter and is always fed every raw frame, in order, with ego-motion compensation.
- **State the association distance with any FROG AP.** The benchmark reports AP at 0.5 m and at 0.3 m *and* an mAP averaged over [0.3 : 0.05 : 0.5]; its leading column is that mAP, not AP at either distance. Everything here is 0.5 m unless stated.

## Status of this draft

**This section is draft progress, not limitations** -- what is written and what is not. What the study cannot
claim is collected above, in the "Limitations" section.

Written and measured: the theory, the dataset design on all three datasets, the baseline table, every model extension — tracker, merge radius, both oracles, persistence map and background model — with a negative result for each, and **the detector itself** at its final seeds: on FROG stage 2 at 82.79% and the whole detector at **87.56%** (three seeds, sd 0.11 pp), on DROW **76.67%** (five, with the range paste; 73.48% without it), on JRDB **76.03%** (three), on Sixth-Sense's full circle **74.50%** (three), every fixed split the comparison table holds at three seeds, its phantom rate on empty scenes, its cost against each sensor's period, and the ablations, made on the freeze, that locate its mechanism.

**Two `balanced` figures were removed from this draft on 2026-10-10, because the measurement behind them never happened.** It carried LFE-Peaks at 59.8% and LFE-PPN at 63.5% on `balanced` test, with the claim that "the target any temporal architecture of ours must beat is fixed". No `CHANGELOG.md` entry and no file under `memory/` holds those numbers, `TODO.md` still listed the measurement as pending, and the owner confirms **nothing has ever been run on `balanced`** — the partition exists in the loader and has never been exercised. The figures are gone rather than corrected, and this note stays in their place: a number that reaches a draft without a measurement behind it is the failure this document's traceability rule exists to prevent, and it got as far as being quoted in a claim about what our own architecture must beat.

> **Re-measured 2026-11-03, and both values reproduce exactly: LFE-Peaks 59.8%, LFE-PPN 63.5%.** The first
> run ever made on `balanced` returns the two numbers that were deleted for having no measurement behind
> them, to a tenth of a point each, so a run did happen in 2026-10 and nothing recorded it. The deletion was
> still right -- an untraceable number is unpublishable whatever it later turns out to equal -- and the figures
> are now traceable (`../memory/performance-log.md`, `CHANGELOG.md` 2026-11-03). **They remain out of the
> argument above**, which reads `balanced` for this project's detector only; what has changed is that the cell is measured
> rather than empty, and that these two numbers are not comparable with the `official` ones without the
> composition caveat the performance log states.

Not yet written, and not yet measured:

- ~~**Why one DROW recording's walkers are readable and five others' are not.**~~ **Answered**: they are all readable within 2 m, and that recording's are near (section "The same detector on DROW and JRDB"). Past 2 m the class does not carry: stage 2 finds its training walkers there and loses held-out ones that return as many beams. Whether a lever makes it carry is not tried.
- **The tracking comparison on phase 4's memory.** Argument 2 is the freeze's; the trackers read the same stage-2 checkpoints, and only the replay of the memory's row and its strata is missing.
- ~~**Sixth-Sense**, held out of this draft until its results are understood.~~ **Written** (section "The same detector on Sixth-Sense"): the memory fed the full circle gains on eight readings of nine, and the test's frozen rows are left unscored.
- ~~**Every speed in the comparison table, timed again in one matched session.**~~ **Timed** on 2026-12-21 on an idle host: CPU and GPU, every detector and seed, on each dataset's own scans (`COMPARISON.md`, "How the speed was taken").
- **The third parties after the move**: why LFE collapses when trained on Sixth-Sense's circle with its loss in the window.
  DROW3 retrained on FROG beside its authors' 73.9% and DR-SPAAM retrained on JRDB's 2D lasers beside its authors' 84.9% are **measured**: 71.75% (the FROG table above) and 70.91% (section "The same detector on DROW and JRDB").
- ~~**The third parties on every dataset.**~~ **Measured** where the host and calendar allowed (`COMPARISON.md`): retrained here on FROG, DROW, JRDB and Sixth-Sense, with Li2Former an honest skip. TAKHeLiPeD leads every cell measured here but on Sixth-Sense (section "The same detector on Sixth-Sense"); on JRDB the authors' published DROW3 and DR-SPAAM figures stand 7-9 pp above it, trained on more recordings and chosen on test.
- ~~**The weights.**~~ **Exported**: every seed's stage 2 and memory on every row and sub-row, 26 pairs, and the third parties' networks trained here, kept outside git until each dataset's licence is checked (`ARCHITECTURE.md`).
- ~~**Anything at all on `balanced`.**~~ **Measured**: on FROG `balanced` the whole detector reads 83.75 ± 0.37% and on DROW `balanced` 75.77 ± 2.84% with the range paste, three seeds each (section "The same detector on DROW and JRDB"), Sixth-Sense's two fixed splits likewise (section "The same detector on Sixth-Sense"), and the published LFE pair 59.8% and 63.5% on FROG `balanced`.
- ~~Any result for a temporal *architecture*.~~ **Measured**: the theory predicted short-window models would not fix this and long-horizon ones would, and both halves now have numbers — a five-frame window costs 0.5 pp when shuffled and a tuned tracker buys +1.32 pp, against the memory's +3.68 over the same candidates, with 95% of that gain available within 10 s of history (`memory/slot-design-evidence.md`). What is **not** measured is whether the advantage survives a stronger single-frame detector: it has already fallen from +5.68 to +3.68 pp as stage 2 went from 77.66% to 82.2%.
- ~~The architecture itself.~~ **Built, measured and now in this document** (section "The detector this argument leads to"). [`PROPOSAL.md`](PROPOSAL.md) carries the design derived from the extensions' failures (`../memory/performance-log.md`: stage 2 alone 82.2% and the whole detector 85.9% on the recipe adopted 2026-10-06 (77.7% and 83.3-83.9% before it); its stage 2 reads one frame since its coarse temporal convolution was dropped, 2026-10-08), and this draft does not yet describe it.
- ~~**Why stage 2 alone already beats DR-SPAAM and LFE**~~, which a reviewer will ask before anything about memory. **Answered by the attribution ladder, completed 2026-10-11; what follows is that answer, not an open question.** Measured (`../memory/static-detector-diagnosis.md`): not the decoder (DR-SPAAM's own decoder on our outputs scores ~2.6 pp *higher*), not capacity against the cutout detectors (half their parameters), not compute (fewer scans seen than any baseline); the gain is far and isolated people, and the close-pair and 1-4 m deficits seen through our own vote-grid decoder vanish under NMS, which also lifts stage 2 to ~80%. The attribution ladder (2026-10-09) then rules out the input, the size and the training protocol as the main cause: LFE's `1 - r/10` as the only input costs nothing once weights are averaged (82.34% against 82.20%), LFE's widths (64k parameters) cost ~1.4 pp, all on people beyond 6 m, and DR-SPAAM's protocol costs 1.84 pp, two thirds of it from testing the last weights rather than the best on held-out recordings -- and every arm still scores 80-82%. What remains is the network's form (a ConvNeXt U-Net with whole-scan aggregation) and its training recipe; LFE retrained with its own code, shuffling fixed, would separate LFE's architecture from LFE's training.
