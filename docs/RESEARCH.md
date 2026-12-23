# TAKHeLiPeD: long-horizon temporal evidence for person detection in knee-height 2D LiDAR

The research write-up: the problem, the finding it starts from, the datasets and how they were split, the idea, how the design was reached and what was tried on the way, what the results show and where they stop, how the published detectors were reproduced, the related work, and what is left.
The detector as built is [`ARCHITECTURE.md`](ARCHITECTURE.md); every detector on every dataset, with each published figure and its source, is [`COMPARISON.md`](COMPARISON.md).
Every number here is measured in this repository and traceable to [`../CHANGELOG.md`](../CHANGELOG.md) and [`../memory/performance-log.md`](../memory/performance-log.md); published numbers are cited, never re-derived.
The detector was called *the three-horizon detector* until it was named TAKHeLiPeD on 2026-09-23, and older entries of the record use that name.

## Summary

**The problem.** A knee-height 2D LiDAR sees a person as two short arcs, and a chair's or a table's legs look much the same, so a detector that reads one scan at a time reports people who are not there.
The field's benchmark cannot see these phantoms: it scores only frames that contain people.
On FROG's person-free frames the two published FROG detectors put at least one phantom into 51% and 64% of the frames (section 2).

**The idea.** What separates a person from furniture is time: over seconds a person stays the same person through missed scans, and over tens of seconds people move while furniture never does (section 4).
TAKHeLiPeD reads one scan at a time and carries what it has seen as state, at a constant cost per frame however long the robot runs.
Stage 1 turns each beam into 10 features with no parameters; stage 2, a single-scan network of 0.96 M parameters, proposes candidate detections; stage 3, an object memory of 64 slots fixed in room coordinates and 44 k parameters, rescores them from what it remembers of each place ([`ARCHITECTURE.md`](ARCHITECTURE.md)).

**The results**, person AP at a 0.5 m match radius, mean ± sd over seeds, with the median CPU time per frame on four threads:

| dataset | TAKHeLiPeD | CPU ms/frame (scan period) | the memory's gain over stage 2 alone | the strongest other figure |
| --- | --- | --- | --- | --- |
| FROG | **87.56 ± 0.11%** (3 seeds) | 10.55 (25) | +4.8 pp | DR-SPAAM `T=5`, 75.6% *(published)* |
| DROW | **76.67 ± 1.06%** (5) | 8.58 (78.7) | +13.5 pp | Li2Former, 76.4% *(published)* |
| JRDB | 76.03 ± 1.01% (3) | 14.48 (66.7) | +4.8 pp | DROW3 and DR-SPAAM retrained here, 83.29% and 83.04%; DR-SPAAM 84.9% *(published)* |
| Sixth-Sense | 74.50 ± 4.11% (3) | 10.81 (100) | +5.1 pp | DR-SPAAM, DROW3 and LFE-Peaks retrained here, 78-80% |

**What they show.**
TAKHeLiPeD leads clearly on FROG and is level with the best published figure on DROW (section 6).
It trails on JRDB, by about 7 points, against cutout detectors decoded as their authors decode, a gap that lies between 3 and 10 m, where its stage 2 fits the training recordings as well as the cutout does and loses twice as much on new ones (section 6.4); and on Sixth-Sense, where the gap lies outside the camera's window that every training label comes from (section 6.5).
On every dataset the temporal gain is the memory's, and on FROG it bought +3.49 pp where a tuned ByteTrack + CBMOT on the same candidates bought +1.33, measured on the architecture frozen 2026-10-30 (section 6.1).
Every row fits its sensor's scan period on four CPU threads, the worst at 52% of FROG's 25 ms at the 99th percentile; on the same CPU the per-beam cutout detectors DROW3 and DR-SPAAM take 67 to 290 ms a frame and miss every sensor's period but Sixth-Sense's ([`COMPARISON.md`](COMPARISON.md)).

---

## 1. The problem

### 1.1 The sensor and the task

A mobile robot carries a 2D LiDAR mounted at knee height, about 40 cm off the ground.
The scanner rotates in a horizontal plane and returns one array of **N range measurements** per revolution, one distance `r_i` for each beam angle `phi_i`, uniformly spaced across its field of view.
On the datasets here: FROG 720 beams at 0.25 deg over 180 deg and 40 Hz; DROW 450 beams at 0.5 deg over 225 deg and 12.7 Hz; JRDB two lasers merged into 1,091 beams over 360 deg at 15 Hz; Sixth-Sense two lasers fused into 360 rays at 1 deg and 10 Hz.

A person appears as two short arcs, their legs, and a chair or table as a few short arcs too.
The task is **per-beam classification with a vote**: for every beam of every scan, a score for each annotated class (a person, and on DROW also a wheelchair and a walker) and a 2D offset toward the nearest annotated centre.
The positive beams' votes are then grouped into discrete detections, which avoids predicting the number of people directly.

| challenge | description |
| --- | --- |
| **scale** | a person at 2 m subtends about 12 beams at 0.5 deg; the same person at 8 m about 3 |
| **sparse targets** | people occupy under 5% of the beams of a typical indoor scan |
| **ambiguity** | the sensor measures range, not shape; a thin pole and a leg look alike locally, and so do a chair's legs and a person's |
| **motion** | the robot moves between scans, so consecutive scans are in different frames |
| **imbalance** | background beams outnumber positive beams by about 20 to 1 |

### 1.2 The metric, and what it cannot see

The standard metric is **average precision (AP) at a 0.5 m matching radius** in Cartesian space: detections are matched one to one to annotated people by Hungarian assignment within 0.5 m, a second detection on an already-matched person is a false positive, and AP is the trapezoidal area under the resulting precision-recall curve.
Every accuracy figure in this write-up is the person class's AP at 0.5 m unless it says otherwise.

AP is a ratio, and that hides the error that dominates deployment.
With three to four annotated people in every scored frame, 1.4 false detections a frame still leave 63% precision, and a benchmark that scores only frames containing people never sees a frame in which the false detections are the entire output.
So beside AP this work reports **false positives per person-free frame** and the share of person-free frames holding any, and prices every filter by its **exchange rate**: false positives removed per false negative added, on frames with people, where a filter can remove a person as well as a phantom.

### 1.3 The problem statement

**Reduce the number of false-positive detections in knee-height 2D LiDAR person detection by introducing temporal information, without giving up single-frame accuracy.**

Stated this way the problem is measurable on a quantity the field's benchmark does not report, false positives per frame at a fixed operating point, and it admits a clean negative result: a method that lowers the phantom rate only by detecting fewer people has not solved it.
Every table of filters below therefore reports false negatives per frame beside the false positives, so that a method paying for precision with recall cannot hide.

---

## 2. The finding the work starts from: phantoms the benchmark cannot see

The two published single-frame FROG detectors, LFE-Peaks and LFE-PPN, were scored with their authors' released ONNX weights at their own operating threshold of 0.3, on FROG's populated test recording and on its 72,533 person-free frames, the same quantities on both, so that the only difference between the columns is whether the scene holds people.

| | AP<br>populated | FP/frame<br>populated | FN/frame<br>populated | FP:FN<br>populated | AP<br>person-free | FP/frame<br>person-free | FN/frame<br>person-free | frames with<br>a phantom |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LFE-Peaks** | 65.2% *(pub. 65.6%)* | 1.76 | 0.63 | 2.77 | undefined ¹ | 1.39 | 0 by construction ² | **51.0%** |
| **LFE-PPN** | 69.5% *(pub. 69.2%)* | 5.03 | 0.38 | 13.4 | undefined ¹ | 3.17 | 0 by construction ² | **64.0%** |

¹ Average precision is undefined on a person-free split, not low: no true positives means precision is 0 at every threshold and recall has no denominator.
² A false negative needs something to miss, so the person-free split cannot see the cost of any false-positive reduction, and the populated columns must be read beside it.

*Populated: `frog_16-41`, AP over every annotated frame (50,088), the error columns over every 5th (10,034 frames, 30,737 annotated people).
Person-free: all 72,533 such frames of `frog_10-31`, `frog_14-57` and `frog_15-53`, 30.2 minutes at 40.1 Hz, so the FP columns are 56 and 127 phantoms a second.
Published figures are the FROG benchmark's `d = 0.5 m` column, not its leading mAP over [0.3 : 0.05 : 0.5].
Both detectors merge at 0.30 m, the radius that reproduces LFE-PPN's published AP at both association distances the benchmark reports; LFE-PPN's row was re-measured on 2026-09-11 when that radius replaced the paper's implied 0.8 m, and every figure in it moved.*

**The two false-positive columns do not measure quite the same thing, and separating them sharpens the result.**
On a populated split a second detection on an already-matched person counts as a false positive; on a person-free split no such duplicate can exist.

| | true positives | duplicates | **genuine phantoms** | **phantoms, person-free** | agreement |
| --- | --- | --- | --- | --- | --- |
| LFE-Peaks | 2.429 | 0.372 | **1.387** | **1.391** | 0.3% |
| LFE-PPN | 2.689 | 1.609 | **3.416** | **3.174** | 7.6% |

**The genuine phantom rate barely depends on whether anyone is in the room**: to within 0.3% for LFE-Peaks and 7.6% for LFE-PPN, on scenes that share nothing but the sensor.
Empty scenes do not provoke the failure; they stop concealing it.
The benchmark is therefore not merely incomplete but structurally unable to charge for the dominant error, because a ratio conceals a constant.

Three further things the table shows:

1. **AP and false-positive burden rank the two detectors oppositely.** LFE-PPN wins on AP, by 3.6 pp in the authors' own figures, while emitting 42% more phantoms per frame and firing in 64.0% of empty frames against 51.0%.
   A ranking taken from the published benchmark is not a ranking for deployment.
2. **Both miss more than a fifth of the people present** at their own operating threshold, so the phantoms are not the price of exhaustive recall.
3. **Half to two-thirds of person-free frames contain a phantom**, which at 40 Hz is a detector reporting a person who is not there 56 to 127 times a second of empty corridor.

**What the phantoms are decides what could remove them, and they are persistent, not transient.**
88.3% of LFE-Peaks' phantoms and 77.6% of LFE-PPN's recur within 0.3 m in the very next frame, against 99.8% for genuine people, so they are static scene structure correctly identified as leg-like, and no confirm-then-report filter can suppress them without suppressing people too.
This is the crux of the argument.
Over a window of a second or two, a standing person and a chair are both stationary and both leg-shaped; there is no evidence in that window that separates them, which is why destroying the temporal order of a five-frame window costs a temporal detector only 0.5 pp of AP (section 5.1), and why a standard tracker buys a 13% phantom reduction for 1.5 pp of AP and nothing better at any price (section 5.2).
The evidence that does separate them is that a person eventually moves and a chair never does, a fact that only becomes available over tens of seconds.
**The useful temporal signal for knee-height person detection therefore lives at a horizon one to two orders of magnitude longer than the 0.2-2 s windows the literature uses**, exploiting it needs an architecture whose reach in time is tens of seconds rather than a few frames, and demonstrating it needs an evaluation that charges for absolute false positives rather than diluting them in a ratio.

---

## 3. Datasets and splits

Each dataset is reported on its published split first, so that a number compares with published ones, and then on a fixed split, with the flaw that split removes.
How every split is built, and what a rebuild invalidates, is [`../memory/data-model.md`](../memory/data-model.md).

### 3.1 FROG

FROG (Amodeo, Pérez-Higueras, Merino & Caballero, *Frontiers in Robotics and AI* 2025) is six annotated recordings of about 30 minutes from a robot in a science museum, 720 beams at 40 Hz (a 24.99 ms mean period; the often-quoted 26.2 Hz is the median of bunched timestamps and is wrong by 1.53x), every scan annotated with person positions and no identities across frames.
It was the development dataset for four reasons: its rate, the fastest here by far, so that "what was here a moment ago" is a real question and is annotated on every frame; a large venue, 670-1,260 m of path per recording across a floor 120-250 m wide, so that a static object keeping its room coordinate across a long traversal is a strong statement; hand-made annotations of real public behaviour, crowds, queues and people standing at exhibits; and published baselines on the same split.
Its caveat is that it is one venue.

**Why the published benchmark uses three of the six recordings.**
The paper sources training and validation from two sequences "recorded around the time of greatest attendance (around noon, maximizing the number of person annotations)", split 90:10 in the files' own `split` field, and the test set "from another different sequence", with no reason given for which.
It excludes "scans with empty lists of person annotations" without justification.
It never names which of its six annotated sequences the benchmark uses (its Table 1 lists them by start time, 10:31, 11:36, 12:43, 14:57, 15:53 and 16:41, across four days), so which three they are had to be recovered from the files, and it never says why the other three are left out.
Measured on the files, the three the benchmark uses (11-36, 12-43, 16-41) are 0% person-free, and the three it leaves out are 37.4%, 39.2% and 34.8% person-free: a rule that maximises person annotations selects the first three and discards the second three arithmetically.
Nothing in the paper argues that the unused recordings are worse data, and on these measurements they are not: same venue, same sensor, same annotation procedure, and 3.2-3.7 people per populated frame against the benchmark's own 3.1-3.9.

**Why this project puts them back.**
The criterion optimises annotation density, which is the right objective for a detection benchmark and silent about the error this work targets: a benchmark whose every scored frame contains a person cannot score a false positive raised in a room with nobody in it.
The three unused recordings are not spare data of lower quality; they are the only frames in FROG that carry the negative class at all.
The same six recordings are therefore reorganised into two partitions and one extra evaluation split, selectable at load time.

- **`official`** reproduces the published protocol frame for frame (the paper's own `split == 0` half for training, `frog_16-41` for test), so numbers stay comparable with theirs.
- **`balanced`** pairs one populated-only recording with one raw recording in each of train, val and test, the pairing of the six that most nearly equalises the person-free share: 20.6 / 19.8 / 19.1%.
  Whole recordings are assigned rather than interleaved blocks, so no temporal window can bridge a split. `frog_16-41` and `frog_15-53` form the test because neither appears in any published baseline's training data; `balanced`'s val does contain 11-36, half of `official`'s training, so a published baseline's number is never reported on it. 16-41 is kept whole, so the published test is extractable from the same evaluation pass, verified frame for frame at 40,022 frames.
- **`transferred`** is not a third dataset but an extra evaluation split for the `official`-trained model, whose train and val halves are bit-identical to `official`'s: the 72,533 person-free frames of the three unused recordings.
  On it AP is undefined, so its metric is a false-positive count, which is well defined because every detection is a false positive.

**One caveat travels with every `balanced` number**: a split containing person-free frames scores lower for free, since those frames offer no true positive and can only cost precision, so a `balanced` figure is not comparable with an `official` one.
On the published detectors that difference is 5-6 points; on the frozen architecture, read on identical frames, 2.44 of the 3.80 points `balanced` cost were that composition.

**What training on the person-free recordings turned out to be worth.**
Counted on the same 21,149 person-free frames of `balanced`'s test (all of them `frog_15-53`'s, a recording in neither detector's training), a stage 2 trained on `balanced` emits 21% fewer candidates per empty frame than one trained on `official` (2.216 to 1.751 at 0.3), and 35% fewer where nobody has been in view for ten seconds.
**The assembled detector's output is unchanged**, because the memory's filtering is substitutive: it removes 68% of the worse stage 2's candidates and 61% of the better one's, so the upstream gain arrives at the output as nothing measurable (0.710 against 0.684, inside the run-to-run spread).
Training on person-free frames buys a cleaner stage 2, at a cost of 1.4 points of person AP on populated frames, and not a cleaner pipeline; what it shows is where the false positives come from: every surviving phantom is a stage-2 candidate the memory failed to suppress, never a detection the memory invented.

### 3.2 DROW

DROW (Beyer, Hermans & Leibe, 2016 and 2018) publishes train, val and test as three directories of recordings in a care facility, 450 beams at 12.7 Hz, people, wheelchairs and walkers annotated on every 5th scan in bursts.
Measured on its files, that partition has three flaws.

- *Places cross splits*: some recordings are cut into lettered segments, and sister segments of one recording sit in train and in val, so that 26% of val's people stand in a scene training has seen, and the split that chooses every checkpoint partly measures recall of the training data.
- *Train and test see different rooms*: calling a scan *enclosed* when its median return within 10 m is under 2.08 m, the training split's 10th percentile, 9.9% of training scans are enclosed, 54.2% of val's and 72.3% of test's.
- *The classes are not shared out*: walkers are 5.1% of training labels, 2.5% of val's and 12.8% of test's, so the class test weighs most heavily against the published average is the one val barely holds.

**`balanced`** is a repartition of the same recordings, solved as an exact integer program.
A recording's segments never cross a split; every split is 23-24% enclosed; every split's share of persons, wheelchairs and walkers lies within 3, 3 and 2 percentage points of DROW's overall 53.8 / 40.9 / 5.3%; the published composition is kept, the staged, lunch and turning recordings in train and driving runs alone in val and test; every split is within 5% of its published size; and among the partitions meeting all that, the program takes the one moving the fewest annotated scans, 7,396 of 24,012.
**`geometry-balanced`** balances the enclosed share alone.

### 3.3 JRDB

JRDB (Martín-Martín et al.) releases its 2D lasers with its 2019 training split only, so every published 2D-laser figure on it, DROW3's and DR-SPAAM's (Jia et al.), is read on 10 of those recordings held out as test.
Its flaw is in model selection rather than in the split: DR-SPAAM's released code uses the same 10 recordings as validation and as test, so its checkpoint is chosen on the data it is scored on.
**This project keeps that test exactly and holds three of the 17 training recordings out as val**, so that no checkpoint is chosen on test, at the price of training on 14 recordings rather than 17.
Ground truth is DR-SPAAM's: the labels the laser sees, those with more than five returns within 0.4 m of their centre.

### 3.4 Sixth-Sense

Sixth-Sense (Arreghini et al.) fuses two planar lasers into one 360-ray scan at 1 deg and 10 Hz, and labels its training recordings with an RGB-D body tracker on the robot's head camera, so its training labels exist only inside the camera's view, which moves as the head pans.
Its one test recording is labelled by OptiTrack over the full circle, so the network trains on the camera's 64 rays and is read on all 360.
Its lasers sit at ankle and shin height rather than knee height, and its training labels are self-supervised rather than annotated.
Measured on its files, the published split has two flaws and its test file two faults.

- *Val is a near-replay of training*: val is the session of a training recording made 18 minutes earlier in the same room, while test is a new session a day after its training one.
- *Test's room is not training's*: by DROW's rule at training's 10th percentile of 2.28 m, Sixth-Sense is 7.8% enclosed and its test recording 0%, and test's room is 2.9% of the training rows.
- *The test file's front laser freezes*: for its first 140 s, 16.8% of its rows, the front laser repeats one scan while the robot drives; no other recording has such a row.
- *OptiTrack loses markers*: one of the test's three people is unlabelled on 37.9% of its rows, so a detection of them counts against the detector.

**`balanced`** keeps the published test and moves val to a corridor session, a room training sees on a day it does not, which is test's own relation to training; no session crosses a split.
**`geometry-balanced`** also lets test change: no session crosses a split and every split is 6.5-8.1% enclosed, so its test is a corridor day plus the OptiTrack recording, read against the body tracker's labels, which cover both.
**The frozen rows are left unscored** in every Sixth-Sense figure (`-stall-unscored`); the lost markers are not corrected, and cost every detector alike.

---

## 4. The idea: three temporal horizons

The design follows from one observation: **the evidence that separates a person from furniture exists at three different time horizons, each supplying something the others cannot, and each needing a different kind of memory.**

| horizon | span | what it supplies | evidence | where it lives in the final design |
| --- | --- | --- | --- | --- |
| **calibration** | under 1 s | a clean, steady local shape: repeated scans of one surface average out noise | a short window adds +1.9 points of AP (*published*, DR-SPAAM with 5 frames against 1); shuffling the order of a 5-frame window costs only 0.5 points, so this horizon averages rather than sees motion | **nowhere**: both temporal convolutions built for it were removed by their ablations (section 5.3), so stage 2 reads one scan |
| **short** | 1 to a few seconds | continuity: a person stays the same person through missed scans, occlusion and walking | +9.6 points of recall recoverable, 90% of it within 5 s and 95% within 10 s (section 5.2); the median person stays in view 4.5 s | stage 3, the object memory |
| **long** | tens of seconds | permanence: people eventually move, furniture never does | movement over a trail's life is the only feature that came near a tracker (section 5.2); phantom trails last up to 24 s in a 200 s person-free run | stage 3, the same slots |

**Why the addressing changes with the horizon.**
Within the calibration horizon the robot moves at most about half a metre, so a memory could still be addressed by beam or angular sector, re-aligned for the robot's motion.
Beyond it a beam points somewhere else entirely, and a place is only watched while the robot passes it (section 5.2), so the short and long memories are addressed by *object*.
Replaying the data shows one continuous horizon rather than two separate timescales, so the short and long memories share one slot state.

**The design principles**, each with the measurement or constraint that set it:

| principle | reason |
| --- | --- |
| constant work per frame, however long the robot has been running | real time on a robot; the published detectors take 1.5 to 14 ms a frame on their authors' GPUs |
| long memory is carried as state, not as a window of past scans | 10 s is 400 frames at FROG's rate and 30 s is 1,200 |
| nothing is remembered per beam for more than a second or two | over 30 s the robot moves about 15 m, and a beam's memory would describe somewhere else |
| long memory is kept per object, not per place | memory keyed by place failed on a moving robot (section 5.2) |
| matching across frames is not one fixed distance | a single radius failed in crowds (section 5.2) |
| memory adds evidence and never deletes a detection on its own; the single-frame path stays intact | people standing still are already missed 1.6-2x more often than people walking |
| every comparison uses models trained on the same data | otherwise a gain from seeing empty rooms is credited to memory |
| settings are in physical units, seconds, metres and degrees | the same trained model should run at other frame rates |

---

## 5. How the design was reached

### 5.1 A first line of work: whole-scan networks over a window of scans

The project began from a different question: **can a network that processes the entire scan at once, with no per-beam cutout and no hand-set spatial extent, match or exceed the cutout detectors?**
DROW, DR-SPAAM and Li2Former all cut a fixed polar window around every beam and run a network on each window independently, which hardcodes the spatial context a beam can see.
Three constraints were set deliberately: only convolutional and temporal-convolutional layers, no recurrence and no attention, for cost; raw range as the only input, no Cartesian conversion; and the cutout detectors as the comparison, on the same data and pipeline.

Three architectures were proposed and built on that basis, each over a window of `T = 5` scans:

| architecture | what it did | status |
| --- | --- | --- |
| joint space-time CNN (`SpaceTimeCNNDetector`) | the window as a one-channel beam-by-time image: a stem and two dilated joint blocks, then multi-scale blocks along the beam axis and the time axis, with squeeze-and-excitation gating and residuals | kept in the code, so the decision made on it stays reproducible |
| causal TCN, then a spatial CNN (`FullScanTCNDetector`) | a causal temporal convolution over each beam's own history first, then dilated convolutions across beams | retired 2026-10-31 |
| a U-Net with time as input channels (`TemporalUNetDetector`) | a textbook 1-D U-Net given the `T` scans as channels, a controlled contrast with LFE | retired 2026-10-31 |

Two earlier variants, a dilated CNN followed by a GRU and a dilated CNN followed by beam self-attention, were removed when the no-recurrence constraint was stated; the attention one was also the slowest of the family, about 1.5 s a scan on the CPU.

**One measurement ended this line of work.**
The history ablation of 2026-09-10 on the joint space-time CNN found it was a five-frame *averager*: shuffling the order of its temporal window cost **0.5 pp**, while freezing the window to one repeated scan cost 4.1.
A `T`-frame architecture that does not care about the order of its frames is not a temporal model.
That result, with the persistence of the phantoms (section 2), is why the project rebuilt around an explicit memory instead of a wider window, and why the detector it arrived at reads **one** scan.

**What the line left behind is a method.**
Each architecture's borrowed components were audited against the paper they were credited to, and several citations did not survive: the joint blocks' kinship to C3D was withdrawn, since a beam-by-time convolution is not a volumetric one; the TCN was described as a simplified block rather than Bai et al.'s; and the U-Net "with LFE's backbone" turned out to be a textbook U-Net, since LFE's own backbone is three residual blocks of depthwise convolutions with a global aggregator.
The same audit, applied to TAKHeLiPeD, found its normalisation (section 6.2).
The full design record of the retired architectures is in the repository's history.

### 5.2 Temporal reasoning after a frozen detector

Before proposing an architecture, the cheapest possible use of temporal information was tried: leave the published detectors and their weights untouched, and add a stage after them.
Three such stages were built, a standard tracker, a world-location persistence map and a background model from raw scan returns, together with one non-temporal control, the detector's own merge radius, and two oracles that bound what any stage of this kind could reach.
Every one of them is priced by its exchange rate (section 1.2), since each trades false positives for false negatives along a monotone curve with no interior optimum.

#### A standard tracker

**SORT** (Bewley et al., *ICIP* 2016) with its track management followed exactly: confirmation requires `min_hits` consecutive matches, `hit_streak` resets on any missed frame, coasted tracks are not reported, and the early-frame grace period is kept, over a constant-velocity Kalman filter.
Two deviations, both forced by the setting: association uses Euclidean distance rather than IoU, because these detections are points on the ground plane (circle IoU is a monotone function of centre distance, so it is the same gate relabelled); and track state is compensated for the robot's own motion each frame from odometry, since SORT assumes a static camera.
The tracker is fed every raw frame at the sensor's full rate; only the scored subset reaches the metric.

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

*Every column here, AP included, is read on every 5th populated frame, so the `none` rows read 65.1 / 69.6% where AP over every annotated frame reads 65.2 / 69.5%.*

**There is no operating point to find.**
Both curves are monotone: false positives fall and false negatives rise without turning, so `min_hits` is an exchange rate, not a parameter with an optimum, and the rate worsens the harder it is pushed: for LFE-Peaks it buys 3.85 false positives per false negative added at `min_hits = 3`, 2.39 at 10 and 1.18 at 50.

| min_hits | LFE-Peaks<br>phantoms removed | LFE-Peaks<br>AP cost | LFE-PPN<br>phantoms removed | LFE-PPN<br>AP cost |
| --- | --- | --- | --- | --- |
| 1 | 4.3% | <0.1 pp | 2.5% | 0.1 pp |
| 3 | 12.9% | 1.5 pp | 12.6% | 1.1 pp |
| 5 | 18.7% | 2.8 pp | 20.5% | 2.3 pp |
| 10 | 28.1% | 5.6 pp | 35.3% | 7.0 pp |
| 20 | 39.6% | 11.4 pp | 55.5% | 19.0 pp |
| 50 | 59.0% | 25.0 pp | 82.0% | 47.2 pp |

**Halving the phantom rate costs 19 to 25 points of AP.**
Even at `min_hits = 50`, 1.9 seconds of unbroken confirmation and so 1.9 seconds of latency before a real person is first reported, 32.6% and 34.7% of person-free frames still contain a phantom.
The phantom rate cannot be driven toward zero by temporal association at any price; it can only be exchanged for detections.
This is the quantitative form of the persistence result: a confirm-then-report rule can only remove a phantom that fails to reappear, and 88.3% of LFE-Peaks' phantoms reappear in the very next frame.

**Two expectations were wrong.**
LFE-PPN, with the larger transient fraction (22% against 12%), was predicted to benefit more from tracking; it does not, since up to a third of phantoms removed both detectors pay about 0.20 pp of AP per point of reduction, so the transient fraction does not predict how much a tracker helps.
And a deployment-oriented variant that confirms on total rather than consecutive hits and reports coasted tracks traces the same curve to within about a point of AP, so the result is not an artifact of the tracker's design.
A 2022 tracker sharpens rather than overturns it: ByteTrack (Zhang et al., *ECCV* 2022) trades 27.6 false positives per false negative on LFE-PPN at `min_hits = 1` against SORT's 10.4, and about as SORT does on LFE-Peaks (4.4 against 4.1), still below the merge radius on both (section 9.3).

#### A non-temporal control: the merge radius

The detector's own merge radius, the distance below which two centroids are read as one person, trades the same two quantities along the same monotone curve, and far better.
At matched false-positive reduction for LFE-Peaks, about 0.33 phantoms a frame, SORT at `min_hits = 3` adds 0.087 false negatives a frame where widening the merge radius from 0.30 to 0.40 m adds 0.015: an exchange rate of **21.9** against SORT's 3.8.
LFE-PPN agrees: the radius removes 0.941 false positives a frame for 0.015 false negatives (about 63 per false negative) where SORT removes 0.626 for 0.064 (9.8).
The radius saturates exactly as the tracker does, so it does not rescue the single-frame setting, but **whatever the case for temporal reasoning is, it cannot be that a stage after the detector is the cheapest way to remove a false positive**, and every stage below is held to this price rather than to doing nothing.

#### How far any such stage could reach: two oracles

The tracking result bounds what *association* can achieve; it does not bound temporal reasoning, so the second was measured directly with an oracle that is agnostic to mechanism.
Treating every annotated person as a trajectory, a miss counts as recoverable if the same trajectory was detected both before and after it within a horizon `h`; treating every prediction on a person-free frame as a trajectory, a phantom counts as removable if its longest consecutive trail is shorter than `h`.
Sweeping `h` separates two horizons the literature has reported as one.
**Gap-bridging saturates early**: 90% of the available recall gain is reached by 5 s and 95% by 10 s, lifting LFE-Peaks from 75.9% to 85.5% recall and LFE-PPN from 83.8% to 90.5%.
**Trail-rejection is still climbing where the other has finished**: 79.8% of LFE-Peaks' phantoms at 10 s, 89.7% at 20 s, complete only at 30 s.
The recall half stops where it does for a property of the venue: person trajectories have a median duration of 4.5 s and only 0.9% survive 30 s.
The phantom side inverts under the correct weighting: 3.0% of LFE-Peaks' phantom trajectories reach one second, but they carry 62.7% of its phantom detections, and the 0.2% reaching ten seconds still carry 20.2%, so **the object that must be remembered longest is never a person**.

**The precision half of that oracle bounds removal, not discrimination, and the difference turned out to be most of the story.**
It was measured on person-free frames, where every detection is a phantom; re-measured on all 50,088 populated frames of the test recording, with trails built by nearest-neighbour association and the filter charged for every person it removes:

| acausal filter, LFE-Peaks | best exchange rate | at |
| --- | --- | --- |
| trail length, no gap tolerated | **2.37 FP per FN** | 0.10 s |
| **world-frame displacement** | **2.58** | 0.10 m |

Displacement is the right feature, since the separating claim was always that a person eventually moves and a chair never does, and at 0.30 m it removes 36.0% of phantoms for 10.7% of true positives.
**Even with perfect hindsight on the right feature, the best filter does not match a standard tracker, and is 8.5 times worse than a post-processing constant.**
The ceiling is association-limited: in FROG's crowds, about 3.9 people a frame, nearest-neighbour association merges a person's detections into a nearby phantom's trail, which then carries the phantom's low displacement, so a filter aimed at the chair destroys the person.
The recall half is untouched by this: it follows annotated identities, so its association is perfect by construction, and its +9.6 and +6.7 points of recall remain the largest headroom measured.

#### Remembering where the furniture is

If the phantoms are furniture, the obvious remedy is to remember where furniture is: accumulate evidence per world location over tens of seconds and suppress detections where something has persisted.
A location-keyed map needs no trails and no association, so it is not bound by the association limit, and it was built twice.

| mechanism | keyed on | best exchange rate,<br>LFE-Peaks | LFE-PPN |
| --- | --- | --- | --- |
| **persistence map**: an exponentially forgetting count of detections per ego-compensated world cell | world cell | **0.57** | -- |
| **background model**: raw scan returns per world cell, background if both the hit *rate* and the observed *span* exceed thresholds | world cell | **1.90** | **3.32** |

The persistence map fails because **people revisit locations**: at 0.50 m cells and a 30 s horizon it removes 77.5% of phantoms on person-free frames, and on populated frames the same setting removes 73.8% of all detections and takes recall from 79.3% to 23.2%.
The background model was designed against exactly that: it accumulates returns rather than detections, and requires both a high hit rate and a long observed span, so that a busy corridor cell (long span, low rate), someone standing still for five seconds (high rate, short span) and a chair (both) are each told apart by a different condition.
It still fails: requiring a location to have been observed for 30 s admits only 11.3% of phantoms, and 100 s admits none.
**On a robot that drives past its environment rather than watching it, how long something has been at a location measures how long the robot looked, not whether the object is furniture**, and "briefly observed" is what a person is too.
A stationary or slowly patrolling platform, whose observation span is set by the scene rather than by its own path, would change the premise.

#### What the extensions establish

| stage after the detector | causal | LFE-Peaks | LFE-PPN |
| --- | --- | --- | --- |
| persistence map over detections | yes | 0.57 | -- |
| background model over scan returns | yes | about 1.80 | 2.92 |
| trail-length filter | **no**, an oracle | 2.37 | -- |
| **displacement filter** | **no**, an oracle | **2.58** | -- |
| SORT, `min_hits = 3` | yes | **4.06** | withdrawn ³ |
| **merge radius, 0.30 -> 0.40 m** | yes | **21.9** | **about 63** |

*False positives removed per false negative added, populated frames, best setting of each. ³ LFE-PPN's SORT rate was derived from figures measured before its merge radius was recalibrated, and the claim built on it did not survive the re-run; it is withdrawn rather than corrected.*

**Nothing built on top of a frozen detector beats a post-processing constant, and no temporal stage, not even an acausal oracle on the right feature, beats a plain tracker.**
The failures share two causes, and neither is the horizon.
**Association**: one match radius cannot be tight enough for FROG's crowds and loose enough for one person's own motion, and the best displacement filter is capped by exactly that.
**Keying**: memory indexed by world location, on a platform that moves through its world, records the robot's path rather than the scene's structure.
The horizon argument survives both, since the separating evidence still lives at tens of seconds, but the negative results constrain what can reach it.
**The memory must be keyed by object rather than by place, its association must not rest on one fixed radius, and its evidence must reach the detector's scores before the threshold rather than after it**: a stage after the threshold can only delete detections or coast tracks, while a fifth of LFE-Peaks' misses (4.4 points of recall) sit in the 0.1-0.3 band of its own probability map.
Thirty seconds at FROG's rate is about 1,200 frames, which is infeasible as a feed-forward window over 720 beams and unremarkable as a recurrent state over a handful of objects; that arithmetic, rather than any appeal to expressiveness, is the argument for a recurrent memory.

### 5.3 From the proposal to the frozen architecture

**The design as proposed (2026-09-14)** was one network processing the scan stream frame by frame, with a memory for each horizon built inside it:

- **stage 1**, per-beam features independent of the robot's pose;
- **stage 2, a calibration memory**: a whole-scan convolutional U-Net reading the last ~1.3 s of its own features from caches, through a fine causal temporal convolution per beam (3 frames, ~0.08 s) and a coarse space-time convolution at the bottleneck (5 frames, ~1.3 s), the caches re-aligned for the robot's rotation and translation;
- **stage 3, a short and long memory**: 256 slots in room coordinates, matched to candidates by cross-attention, exchanging information by self-attention, each slot's state a selective diagonal recurrence whose decay times start spread between 1 and 60 s, managed by an accumulated value;
- **feedback**: the slots' predicted positions drawn into stage 2's bottleneck as extra input, so that memory could make a faint person visible before thresholding (after CenterTrack);
- **coasting**: a confident slot with no candidate reporting a person the detector missed.

Its first sizing was about 300 million multiply-adds and 1.5 million parameters a frame, with about 1.8 MB carried between frames.
Its building blocks were each taken from a published source: temporal convolutional networks and their streaming form (WaveNet; Bai, Kolter & Koltun; Rybakov et al.; Continual Inference Networks), the U-Net and ConvNeXt, LFE's global max aggregator, TimePillars' pose-corrected caches, DROW's vote head, MOTR's and TrackFormer's object queries, SambaMOTR's per-track state-space model, Mamba's and S5's selective recurrence, and CenterTrack's prior.

**Slot capacity was checked by replay before anything was trained.**
Replayed on every frame of the FROG test recording, with candidates down to a score of 0.01, against unlimited memory and an idealised rule that never replaces a slot holding an annotated person, 256 slots held LFE-Peaks' candidates at a mean of 21.6 and a maximum of 91, and LFE-PPN's denser field reached 256 with 2 annotated people's slots replaced in 50,088 frames; the value-ranked replacement rule performed as the idealised one.

**Every part the final design lacks was removed by its own measurement.**
Each architectural question was measured against a three-sigma bar of **1.32 pp** on FROG `official` test (three seeds of a control, every 5th frame), and two were load-bearing.

| question | verdict |
| --- | --- |
| **per-object addressability** | **load-bearing**: one global state keeps only 6% of the memory's gain |
| **object against spatial binding** | **load-bearing**: room-cell slots at the same capacity keep 44% |
| the fine temporal convolution in stage 2 | a tie at three seeds; **removed** 2026-09-17 |
| the coarse temporal convolution in stage 2 | end to end it lost 0.87 pp, and bought +0.59 pp only on people in their first second; **removed** 2026-10-08 |
| the feedback prior into stage 2 | null in three configurations, including a ground-truth prior with nothing to compete with it; the prior carried 0.012-0.045% of its layer's input; **removed** |
| slot-to-slot self-attention | costs nothing to remove, and saves 43% of the parameters; **removed** |
| learned cross-attention association | costs nothing to remove: 96.9-97.0% of annotated people already had a matching slot at every rule setting; **removed** |
| recurrence: selective, GRU, minGRU | a tie (0.52 pp across five runs) -> **minGRU**, because a citable cell beats a re-implemented one |
| association: mutual nearest against Hungarian | a tie on accuracy and on CPU -> mutual nearest |
| position refinement | a tie, coverage unchanged -> dropped |
| the 1 s chunk curriculum | a tie, 24% cheaper without it -> **removed** |
| the whole-scan aggregator in stage 2 | a tie (82.24% against 82.19%, and 86.20% against 86.40% whole), 16,384 parameters -> **removed** |
| slot-state width | a tie, and 28% less CPU in the memory -> **`dim 64`** |
| attention heads | a tie, no cost change -> 4 |
| stage 2's beam target | **+0.69 pp at three seeds** -> the soft Gaussian |
| the published voteless head | -7.4 pp even on its own objective -> dropped |
| block, widths, depth, kernel, expansion | all tie -> defaults kept |
| sensor-frame vote targets | worse -> the beam frame |
| a first layer reading a fixed metric width | 1.42 pp worse -> a fixed number of beams |
| Slot Attention's own update | **not trainable at this horizon, and 31.45 ms on the CPU** (below) |

**Nine ties are the finding about everything except the two load-bearing rows.**
Each was resolved toward the cheaper or simpler option, which is why the adopted model is smaller than the one the project started with.
**Removing the learned per-slot state is the one ablation that costs anything**: rescoring from the bookkeeping alone (value, age, time since match, displacement, hit rate) costs 1.60 pp of recall at matched false positives, 1.9 times its bar, and 13.80 pp of coasting precision; AP, at 1.40 against a 1.45 bar, does not clear it, so that claim is carried by recall.
The attention usually assumed necessary for a slot memory is not needed: rule-based association with a linear-time per-slot recurrence ties the full model on every metric at three seeds, with 43% fewer parameters and 18% less time per frame.
The coasting head fired 0.001 times a frame and removing it cost nothing measurable.

**`dim 64` was chosen on the CPU.**
In one matched CPU sweep on an idle host, the `dim 128` control took 22.34 ms at the median and 24.65 ms at p99 against the 25 ms frame period, 0.35 ms of headroom, where `dim 64` took 19.32 and 21.67 ms; the memory phase fell 10.08 -> 7.23 ms.
Both architectures fit the period; only one left room for a slow frame or a second node.

**The selective recurrence, which minGRU replaced, was principled and untested.**
It took Mamba's shape, a diagonal state whose decay is a function of the input, plus a real-time term that is not in Mamba, a decay in seconds rather than per step.
That term never acted on FROG: the stream's intervals spread 24.50-25.53 ms between the 5th and 95th percentiles, so the input it exists to read is a constant to within 1%.
Under dropped frames it was the most fragile of the three cells (-1.16 pp against minGRU's -0.40).
It stays a flag, `--recurrence selective`, for a stream whose rate varies.

**Slot Attention's own update is not a drop-in for a persistent memory** (measured 2026-10-28).
Published Slot Attention re-initialises its slots from a learned Gaussian on every input, so it backpropagates through `iterations` applications of `state = state + mlp(state)` and no more.
These slots persist, so over a 10 s chunk that residual is applied `iterations` times per frame for 399 frames, about 1,200 deep in one backward graph.
Replaying the failing batch on its own weights, the gradient arriving at the carried state grows 2.1x per frame, overflows to `inf` about 60 frames back and becomes `NaN` 40 frames after that, while the forward loss stays finite and the gradient clip, which runs after `backward`, cannot intervene.
A per-frame gradient bound on the state (`--state-grad-clip`) stabilises it with the forward bit-identical; a carried-state LayerNorm made the divergence faster (3.3x per frame), because LayerNorm's `1/sigma` backward removes the damping a growing state had provided.
**And it is unaffordable**: three iterations, the published setting, take 31.45 ms on the CPU against FROG's 25 ms period.

**The bookkeeping and training rules were screened the same way**, each one flag on top of the adopted configuration, one seed against the control's three:

| arm | what it changes | AP | FP/frame | recall | reading |
| --- | --- | ---: | ---: | ---: | --- |
| **adopted control**, 3 seeds | -- | **85.49-86.35%** | 0.849-1.239 | 81.17-87.76% | the range everything is read against |
| no rescore gate | a zero-initialised head instead of a scalar gate | 86.20% | 0.690 | 80.20% | inside |
| no coasting head | the coasting head removed | 86.08% | 0.885 | 82.63% | inside |
| coasting weight 3x | the coasting loss weighted up | 85.84% | 1.161 | 86.72% | inside |
| latest value | the latest score holds a slot, not the accumulated value | 85.76% | 1.052 | 85.57% | inside |
| plateau schedule | a plateau schedule instead of cosine | 85.72% | 1.118 | 86.01% | inside |
| metric gather | a first layer reading 1.66 m of arc, not 7 beams | 85.28% | 1.068 | 85.23% | 0.21 pp below the floor |
| fixed decay | one decay time for every slot instead of a learned one | 84.45% | 0.774 | 80.40% | **1.04 pp below the floor** |
| bounded rescoring | the correction clipped to +-4 logits | 82.22% | 3.045 | 93.37% | **4.13 pp below; the head is silent** |

**The decay must be learned and the rescoring must be unbounded**: the bound silences the head outright, and its AP is exactly its candidates'.
Everything else moves AP less than the control's own seed spread.
Two caveats apply to this screen: one seed against three is no evidence of a difference, not equivalence; and it ran with the selective recurrence, which minGRU replaced on a tie inside the control's 0.86 pp spread, so the fixed-decay row, a parameter only the selective cell has, cannot be re-measured on the current model.

**The architecture was frozen on 2026-10-30** at **86.29%** on FROG `official` over three seeds (86.11 / 86.33 / 86.43, sd 0.17 pp), 82.80% for its stage 2, with an in-fold, 256-slot memory that read stage 2's decoder features.
Its weights are kept in `weights_archive/frozen-frog-2026-10-30/`, and its calibrated companion in `weights_archive/frozen-frog-2026-10-31-calibrated/`; the analyses below that are marked "the freeze" were measured on them.

### 5.4 After the freeze: what the final training changed

Three things about the memory changed on 2026-11-25, and none changed what the architecture is:

- it trains on **out-of-fold** candidates, each training recording's from a stage 2 that never saw that recording, so that it learns to rescore candidates as good as the ones it meets on test rather than ones stage 2 has fitted;
- it reads each candidate's score and place, but not stage 2's decoder features, which a fold network does not share with the full one;
- it holds **64** slots where the freeze held 256, which tie.

On the freeze's own three stage-2 checkpoints, the final memory reads **87.56%** (87.54 / 87.68 / 87.47, sd 0.11 pp), +4.77 pp over its candidates where the freeze's memory gained +3.49.
The 86.29% is the freeze's, superseded rather than wrong.
The three-seed runs of 2026-12-03 then took the same recipe to every dataset, with the plug-in parts each dataset's data calls for ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 4.1).
One run carries a recorded departure: the first `balanced` memory (2026-11-04) trained with a 1 s -> 10 s chunk curriculum, which the adopted recipe drops on a tie.

### 5.5 Why stage 2 alone beats the published detectors

A reviewer will ask this before anything about memory, since stage 2 alone, one scan per call, reads 82.79% on FROG against DR-SPAAM's published 75.6%.
Measured ([`../memory/static-detector-diagnosis.md`](../memory/static-detector-diagnosis.md)): it is not the decoder (DR-SPAAM's own decoder on stage 2's outputs scores about 2.6 pp higher), not capacity against the cutout detectors (half their parameters), and not compute (fewer scans seen than any baseline); the gain is on far and isolated people.
The attribution ladder (2026-10-09) then rules out the input, the size and the training protocol as the main cause.
LFE's `1 - r/10` as the only input costs nothing once weights are averaged (82.34% against 82.20%); LFE's widths, 64 thousand parameters, cost about 1.4 pp, all on people beyond 6 m; and DR-SPAAM's protocol costs 1.84 pp, two thirds of it from testing the last weights rather than the best on held-out recordings, with every arm still at 80-82%.
What remains is the network's form, a ConvNeXt U-Net over the whole scan, and its training recipe; LFE retrained by its own code would separate LFE's architecture from LFE's training, and on FROG that is open (section 11).

---

## 6. What the detector shows on each dataset

The values and results of every dataset are tabled in [`ARCHITECTURE.md`](ARCHITECTURE.md) section 5, and every detector on every dataset in [`COMPARISON.md`](COMPARISON.md); this section is what those numbers mean, and where they stop.

### 6.1 FROG: the three results, and the bound

FROG is where the architecture was chosen, and three results carry the argument there.

**1. The memory removes phantoms, which is what the problem statement asked for.**
On the 72,533 person-free frames stage 2 alone emits **1.64** detections a frame at its operating threshold, worse than LFE-Peaks, since it is tuned for recall where people exist, and the memory takes that to **0.353**, a **78.5%** cut: a quarter of LFE-Peaks' 1.39 and a ninth of LFE-PPN's 3.17.
A phantom appears in **22.0%** of empty frames, against the published detectors' 51.0% and 64.0%.
What survives was characterised on the freeze, uncalibrated, which cut 2.13 candidates to 0.675 at 0.3.
It is not an artefact of remembering people who have just left: 42.4% of those frames fall within the slots' 10 s fade of someone in view, and restricted to the 41,797 frames beyond that horizon the cut is larger (-73.5%, to 0.524 a frame).
What survives is furniture, as section 2 says it must be: the memory's remaining phantoms recur in the next frame 93.6% of the time, against 85.8% for the candidates it filtered and 99.8% for real people.

**Calibration moves the phantom count, in both directions.**
The temperature and bias that fix the operating threshold ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 3.5) are monotone, so they cannot move an AP, but they move every number read at a fixed threshold.
Re-measured on the freeze's three seeds, stage 2's candidates are identical to four decimals, which is the control, and the whole detector's phantoms fall 11.8% at 0.3 (0.675 to 0.596 a frame) and rise eightfold at 0.9 (0.0015 to 0.0122), because dividing by a temperature below 1 pushes the bulk of the scores down and lifts the confident tail.
Uncalibrated, one seed had emitted **no** detection above 0.9 in all 72,533 frames; calibrated, it emits 767.
The qualitative claim survives, -98.2% against stage 2 at 0.9 rather than -99.8%, but the earlier figure is not the calibrated detector's.

**2. The gain is the learned memory, not association.**
Every row below shares one detector's candidates, the freeze's stage 2 at three seeds on every 5th annotated frame, so the only difference is what reads them:

| what reads stage 2's candidates | AP, 3 seeds | against the candidates |
| --- | --- | --- |
| nothing | 82.80% | -- |
| SORT, `min_hits = 1` | 82.85% | +0.03 / +0.03 / +0.08 |
| ByteTrack as published | 81.46% | -1.32 / -1.43 / -1.27 |
| the memory's own fade and coast rules, applied *after* the threshold | 74.00% | -9.24 / -9.09 / -8.07 |
| ByteTrack + CBMOT, tuned on validation | 84.13% | +1.37 / +1.26 / +1.35 |
| **the object memory** (the freeze) | **86.29%** | **+3.49** |

The fourth row is the sharpest control available: the memory's *own* bookkeeping, the same fade time, coast floor and unmatched scaling, tuned over a 54-configuration grid on validation, loses **9 pp** when it runs as a rescoring of thresholded candidates instead of as learned state inside the model.
The gain is not the rules; it is where they live.

On these candidates the memory beat a tuned published tracker by **+2.16 pp** (+1.98 / +2.34 / +2.16), with every seed's block-bootstrap interval above zero, and GOSPA agreed (0.435 against 0.481).
**Where it wins is where the task is hard**: on the occluded stratum it recalls 78.2% of person-observations against the tuned tracker's 71.5% and the raw candidates' 58.8%; on the partially occluded, 90.4% against 86.6%; beyond 8 m, 95.2% against 91.6%.
Inside 2 m, where every method is easy, the tracker is ahead (95.2% against 92.7%).
It is also **first to a person**: it detects them on their very first frame 92.8% of the time, against the candidates' 90.5% and the tuned tracker's 80.6%, and it never finds 8 of 672 people where the tracker never finds 34, so the tracker's AP is bought partly with latency a follow-me robot pays for.
One column does not favour the memory: at a matched false-positive rate the tuned tracker recalls 95.39% against the memory's 95.17%, so the AP lead is curve shape and operating point, not uniform dominance.

The final memory reads the same three stage-2 checkpoints, so every row of that table but the last still stands.
Its own row would read 87.56%, +4.77 pp over the candidates and +3.43 over the tuned tracker, but scored on every annotated frame where the table scores every fifth, without bootstrap intervals and with none of the strata repeated; stage 2 reads 82.79% and 82.80% at the two strides, so the frame sample is unlikely to matter, and the matched comparison stays the freeze's +2.16 pp until the replay is repeated (section 11).

**3. It is a real-time detector on a CPU.**
Streamed one scan at a time on four CPU threads at batch 1, against FROG's 25 ms frame period, it takes 10.55 ms at the median and 13.12 ms at the 99th percentile.
On the same CPU a FROG frame costs DROW3's cutout network 143 ms at one scan and 360 ms in its released five-scan form, and DR-SPAAM's streaming form 177 ms: 14, 34 and 17 times as much.

**The bound.**
The memory's advantage shrank as stage 2 improved among the in-fold memories, +5.68 pp over candidates scoring 77.66%, +3.69 over 82.2% and +2.76 over candidates of 82.25% whose stage 2 also read time, about 2 pp of gain per 4.5 pp of detector improvement, a straight line reaching zero near 90.6%.
The out-of-fold memory gains +4.77 pp over candidates scoring 82.79%, above that line rather than on it, so how fast the gain shrinks is open again.
Where an extrapolation of that kind stops being true is measurable, because a person whose own returns are blocked is not in the scan and no single-frame detector finds them however good it gets.
**A flawless single-frame detector would reach 99.04% recall here**, so the memory's irreplaceable territory is the 1.0% of people who are mostly occluded: of its +1.33 pp of recall at a matched false-positive rate, +1.22 is on people a better detector could also have found and +0.11 is not, and the whole occlusion-only prize is **0.32 pp**.
The recall argument for memory is therefore nearly spent, and the case does not rest on it.
What survives is ranking (+3.69 pp of AP against +1.33 of recall, and GOSPA 0.454 against 0.492), the phantom rate on empty scenes, and **identity**, which no single-frame detector provides and which a follow-me behaviour consumes directly.

**Room coordinates hold under odometry drift.**
With the pose drifting at a fixed rate up to 0.1 m/s and 0.5 deg/s, the room-frame memory reads 83.79-84.01% against 83.99% on clean odometry, above the sensor-frame ablation's 82.57% at every rate, so there is no crossover in that range; the adopted memory moves by under 0.25 pp.
Training with jittered poses costs 0.83 pp and buys nothing.
An earlier reading put a crossover near 0.015 m/s; its perturbation's rate grew with elapsed time, and it was withdrawn.

### 6.2 DROW: where the architecture had to change

DROW is the test of cross-recording transfer, since its test places are not its training places, which is the deployment question; and it is the dataset on which the architecture had to change to pass it.

**Where it started.**
The architecture as frozen on FROG, given DROW's own sensor range and label radii and nothing else, read **28.92%** at stage 2 over five seeds and 43.82% whole over two, where DROW3's cutout, retrained here at one frame, reads 63.20%.
The harness was not the cause: DROW3's released weights read 66.48% through both of this project's scoring paths.
Nor was capacity: stage 2 reached 63.6% on DROW's training recordings and 29.5% on its test ones, a ratio of 2.16 against the cutout's 1.05, and networks 15 and 58 times smaller kept a ratio near 2.
Read by range the ratio climbed from 1.6 under 2 m to 15.5 past 10 m, where the cutout's stayed between 1.1 and 1.8: past 10 m stage 2 scored 60.5% on the *training* scans against the cutout's 35.0%, and 3.9% on the test scans against its 19.6%, so it was reaching far people with context from the training scenes that the test scenes do not share.

**The cause was a deviation in this project's own blocks.**
Each normalised over its channels *and every beam of the scan* ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 3.2), so every beam was rescaled by statistics of the whole training scene, which a new recording does not share and FROG's same-venue test does.
How it got in: the project's earlier U-Nets used `GroupNorm` in place of `BatchNorm` for a stated reason, since `BatchNorm` degrades at batch size 1, which is how a robot runs a detector (Wu & He, *ECCV* 2018); when the ConvNeXt blocks were written, `GroupNorm(1, C)` stood in for LayerNorm, a common shortcut for channels-first tensors.
The audit of every borrowing in stage 2 (section 5.1) described it on 2026-10-19 as the same normalisation on a 1-D tensor, which was wrong.
It stayed wrong until 2026-11-10, when a receptive-field measurement that convolutions could not explain found it while looking for the cause of the DROW gap: measured by gradient, every output beam read all 450 input beams, in the headline network and equally at kernel 3 with no bottleneck blocks, where ConvNeXt's own normalisation reads 256.
The record does not show the deviation being chosen for that behaviour.

| | scan-wide (`GroupNorm(1, C)`) | per position (ConvNeXt's), kernel 7 | per position, kernel 5 |
| --- | ---: | ---: | ---: |
| DROW, stage 2, two seeds | 29.03% | 37.95% | **41.79%** |
| FROG, stage 2, two seeds, same-day controls | **81.30%** | 79.90% | 79.80% |
| FROG, whole detector (the freeze), three seeds | **86.29%** | -- | 84.51% |
| CPU, whole detector (the freeze), median / p99 | **19.00 / 20.92 ms** | -- | 20.04 / 22.08 ms |

*At five seeds the DROW row reads 28.92% against 40.05% for kernel 5 (sd 2.16 pp); seeds 0-1, the two-seed column, were the high pair.
Kernel 5 is the per-position network's best field on DROW, the smaller fields within 0.7 pp of it.
The CPU row is the freeze's, from a session before the final one.*

**The standard normalisation is better where the test scenes differ from the training ones, and the deviation is better where they do not.**
DROW's test recordings are enclosed (a median return of 1.74 m) where its training recordings are open (4.33 m), while FROG's test and training scenes match (3.72 against 3.61 m).
Geometry is not the whole story, since rebalancing DROW's recordings by geometry did not by itself close the scan-wide network's train-test gap by the rule written before that run.
What the scan-wide statistics give FROG is not measured; the reading consistent with the numbers is that a scene-level statistic is information where test scenes resemble training scenes, and a shift the network was never trained to absorb where they do not.
That is a hypothesis, not a finding, and it is why the per-position normalisation became a plug-in keyed to that condition rather than a new default ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 4.1).

**From there to the final recipe.**
DROW's results, seed 0 except where stated, the same scorer and frames throughout:

| configuration | stage 2 alone | whole detector | the memory's gain |
| --- | ---: | ---: | ---: |
| the frozen FROG architecture with DROW's values (seeds 0-1) | 29.84% | 43.82% | +13.98 pp |
| per-position norm, kernel 5, softmax head, synthetic room | 51.95% | 65.76% | +13.82 pp |
| the same with the transplant in place of the room | 55.38% | 73.66% | +18.28 pp |
| transplant + beam roll + densified bursts, out-of-fold memory, 256 slots | 60.64% | 75.09% | +14.45 pp |
| the same at 64 slots with the 45-epoch floor | 60.64% | 75.48% | +14.84 pp |
| **the same with the range paste, five seeds** | **63.19 +- 1.36%** | **76.67 +- 1.06%** | +13.48 pp |

The train/test geometry shift was most of what remained after the normalisation: on the geometry-balanced repartition the same stage 2 reaches 0.90 of the cutout on two seeds, against 0.63 on the published split.
The softmax head gained +2.7 pp at five seeds; the background transplant, beam roll and the interpolated labels took seed 0 to 60.64%; and the range paste, which lays training objects from within 2 m out at 2-7 m, where DROW's training scans hold few, raised every one of five seeds, +1.72 to +6.80 pp.
A DROW seed is worth far more than a FROG one, sd 1.06 pp against 0.11; the spread is mostly stage 2's, which the paste narrows too (2.10 to 1.36 pp).

**Several repairs did not hold**, each inside DROW's seed spread or worse: a range normalised per scan (28.59%), a per-scan logit level (27.84%), half the training scans cropped to a random window (26.0%), a field of view gated in metres, a corridor-shaped synthetic room, a coarse temporal convolution in stage 2, whose gain the memory took back, and 35 s training chunks.
More training places of DROW's kind would not have closed the gap either: half of the training places read 31.3% and all of them 29.0%, a flat curve.
One instrument failed rather than a repair: blanking everything beyond 0.75 m of a person at inference, to measure how much the network leans on context, moved the two seeds in opposite directions and raised FROG's scores, because a scan that is mostly "no return" lies outside anything either model trained on; no conclusion is drawn from it.

**Against the published detectors.**
The published DROW figures are DROW3's 71.7%, DR-SPAAM's 70.3% and Li2Former's 76.4%, which the whole detector now reaches: 0.3 pp above it, inside the seed spread.
Those went through their authors' pipelines; through this one, on the same frames, DR-SPAAM's released weights read 69.08% and DROW3's 66.48%, and retrained here on DR-SPAAM's DROW recipe, one seed each, DR-SPAAM reads 67.40% and DROW3 at one frame 63.20%.
This pipeline therefore appears to cost published models 1-5 pp, and the like-for-like margins are wider than the published ones.
**The difficulty is not this architecture's alone**: LFE, trained on DROW by its authors' own code, reads 22.7% (LFE-PPN) and 17.9% (LFE-Peaks) at train / test ratios of 1.55 and 1.77, where its released weights hold 1.13 and 1.10 on FROG.
The memory adds 13.5 pp here against 4.8 on FROG, over the weakest stage 2 of the four datasets, which is the direction the in-fold memories showed on FROG as their stage 2 improved.

### 6.3 DROW's classes, and its `balanced` split

**On DROW's `balanced` split the person result holds and one class does not.**
With the range paste the whole detector reads 75.77 +- 2.84% over three seeds, against the published split's 76.67 +- 1.06%; one seed without the paste reads 75.91%, inside the published split's five-seed range without it, 69.79-75.93%.
So removing the leak, the geometry shift and the class imbalance together does not move the person result, and the paste, which gains 3.19 pp on the published split, is neutral here.
The walker class, read at stage 2 since the memory takes person candidates only, falls from 45.83% on the published split to 7.64% on `balanced` without the paste, and 20.51 +- 4.41% with it.

**DROW's walker AP measures how near a split's walkers are.**
DROW's walkers come from 25 places, but each split's test draws them from two or three: 97% of the published test's 581 walkers come from one recording, 78% of `balanced`'s 390 from another and 62% of `geometry-balanced`'s 179 from a third.
Stage 2 reads a walker near the sensor on every split and loses it further out on every split, and the published test is the one whose walkers are near:

| test walkers found as walkers | within 2 m | 2-4 m | 4-7 m | past 7 m | walker AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| published split | 84% of 210 | 35% of 274 | 1% of 88 | 0 of 9 | 47.46% |
| `balanced` | 93% of 28 | 17% of 88 | 1% of 160 | 0 of 114 | 7.64% |
| `geometry-balanced` | 67% of 12 | 58% of 33 | 17% of 48 | 0 of 86 | 4.72% |

*Stage 2 at seed 0, without the range paste, the per-class merge radii, each label paired with a detection of its own class first, at the scorer's threshold of 0.3.*

- 36% of the published test's walkers lie within 2 m, against 7% of either repartition's: its recording keeps one walker user 1-3 m from the robot.
- Within 2 m `balanced`'s model reads a recording it never trained on no worse than the published model reads its own: recall 93% against 76%, 0.033 false walkers a frame against 0.061.
  Its walker AP there is still 42.23% against 69.68%, because its test holds a seventh as many near walkers (0.012 a frame against 0.086) among as many near pedestrians and wheelchairs, so the same false walkers weigh seven times as much.
- Neither the walking aid, the labelling nor the side of the user the sensor sees sets the published test's recording apart: 68% of its walkers show their user from behind, against 17% of `balanced`'s, and within 2 m the published model finds them from behind, the side and the front alike (81, 89 and 89%).
- **Past 2 m the class does not carry.** On its own training split stage 2 finds 92% of the walkers at 2-4 m and 77% at 4-7 m (five seeds), against 36% and 2% of the held-out test's.
  The beams are there: `balanced`'s held-out walkers at 2-4 m take in as many beams as its training walkers at that range (16.9 against 16.7) and are found 17% of the time against 97%.
  So what stage 2 learns of a distant walker is its training walkers, not the class, and on a recording it has not seen, the softmax hands that walker to the pedestrian and the wheelchair (at 2-4 m the walker's share falls from 0.67 to 0.18).
- Only past 7 m do the beams run short, and there even training walkers are found a fifth of the time.
- A pedestrian in a walker's place is the minority outcome.
  DROW labels a walker's user as a person too, mostly 0.3-0.8 m from the walker's own label, and that pedestrian detection belongs to the person.

Whether a lever makes a distant walker carry to an unseen recording is not tried.

### 6.4 JRDB

**Against the published figures.**
On DR-SPAAM's test, with val held out of training, the whole detector reads 76.03 +- 1.01%.
The published figures on the same 10 recordings are DR-SPAAM's 84.9% and DROW3's 82.9% (Jia et al., *ICRA* 2021, Table II), 7-9 pp above, trained on 17 recordings where this project trains on 14.
Li2Former's 81.4% is not comparable at all: its paper (Section IV-A1) synthesises JRDB's 2D input from a 10 cm knee-height slice of the 3D point cloud and ignores labels under four points; on a slice of its own, one seed of this project's recipe reads 78.01%.

**Against the same detectors trained here.**
DROW3's cutout retrained on these files under DR-SPAAM's JRDB recipe, and DR-SPAAM itself on its authors' own JRDB recipe (ten scans, its 17-beam attention window wrapped round the circle, 20 epochs, last weights), at one seed each:

| JRDB test, person AP at 0.5 m | the vote grid as it was | the vote grid grown | the authors' suppression | published |
| --- | ---: | ---: | ---: | ---: |
| DROW3, retrained here | 71.71% | 80.61% | **83.29%** | 82.9% |
| DROW3, the authors' released weights | 70.80% | | 80.63% | 82.9% |
| DR-SPAAM, retrained here, streaming | 70.91% | | **83.04%** | 84.9% |
| DR-SPAAM, the authors' released weights, streaming | 71.00% | | 80.87% | 84.9% |
| TAKHeLiPeD, three seeds, `nms-mean` | 76.03% +- 1.01 | | | |

**The retrains reach the published figures once decoded as their authors decode, and lead TAKHeLiPeD on JRDB by about 7 pp.**
`evaluate.py` decodes a cutout network with DROW's vote grid, which cast votes into a fixed grid sized for DROW's forward-facing scan, x in [-15, 15) and y in [-5, 15) m, and dropped the rest.
On JRDB's full circle 13.0% of the test's people stood outside it, nearly all more than 5 m behind the robot, so the grid could never detect them.
Decoded by their authors' suppression, each beam's vote kept in order of confidence and every vote within 0.5 m of a kept one dropped, the same passes read 83.29% and 83.04%; the authors' own released weights read 80.63% and 80.87% that way.
**The grid now grows**, frame by frame on the same lattice, to every vote within 30 m of the laser: through it DROW3 reads 80.61%, so of the 11.6 pp the extent was 8.9 and the grid's blur, which merges close neighbours, the remaining 2.7.
JRDB's two cells carry the authors'-decoder figures (decided 2026-12-23), the decoder their published AP was read with, and their speeds are timed with it.
TAKHeLiPeD decodes the whole circle by `nms-mean`, that same suppression with each detection at its votes' mean, so until then the row had set it against two third parties that could not see behind the robot.
On the other datasets' test splits nobody stands outside the old grid; what its merging of close neighbours costs there is not measured for these two detectors.

**How the recipe got there**, seed 0, before circular padding was retrained in:

| configuration | stage 2 alone | whole detector | the memory's gain |
| --- | ---: | ---: | ---: |
| the frozen FROG architecture with JRDB's values | 59.78% | 59.34% | -0.37 pp |
| per-position norm, kernel 5 | 65.47% | 64.96% | -0.48 pp |
| + synthetic room, in-fold memory, the 45-epoch floor | 71.11% | 72.87% | +1.86 pp |
| + out-of-fold memory, 256 slots | 71.11% | 77.57% | +6.56 pp |
| the same at 64 slots | 71.11% | 77.32% | +6.31 pp |

The first row's memory stopped at epoch 1; seeds 1-2 add 8 to 12 pp once trained.
**Out-of-fold training, on score and place alone, is worth +4.70 pp on JRDB**, the most it is worth on any dataset (+1.26 on FROG, a tie on DROW): an in-fold memory learns to rescore candidates stage 2 has fitted, which are better than the ones it meets on test.

**JRDB's false positives are the detector's, not the labels'.**
Its false positives a frame are the highest of the datasets.
Read against the rosbags' stitched panorama and Velodyne clouds, those on no one sit on structure edges and furniture, as the cutout's do; almost none sit on a person the 3D labels missed, since only 0.9% of JRDB's 2D boxes have no 3D label, and false positives land on labelled people's bearings at or below chance.
One mode is TAKHeLiPeD's own: static structure within 1.5 m of a parked robot, which the cutout does not fire on.

**The cutout's lead on JRDB lies between 3 and 10 m, not near the robot.**
Read band by band of range at stride 1, labels and detections cut alike, the final seed 0 against DROW3's retrain decoded by its authors (2026-12-24):

| JRDB test, person AP at 0.5 m | share of the people | DROW3, retrained here | TAKHeLiPeD, seed 0 | its stage 2 alone |
| --- | ---: | ---: | ---: | ---: |
| 0-1 m | 2.4% | 66.68% | 65.14% | 58.81% |
| 1-1.5 m | 4.9% | 74.43% | 72.00% | 68.53% |
| 1.5-3 m | 30.6% | 81.83% | 79.55% | 76.01% |
| 3-5 m | 29.5% | **80.38%** | 69.52% | 66.81% |
| 5-10 m | 29.2% | **71.26%** | 62.10% | 56.15% |
| beyond 10 m | 3.3% | 25.25% | **42.38%** | 34.99% |
| every range | 100% | 83.29% | 75.58% | 71.81% |

Under 3 m, 37.9% of the people, TAKHeLiPeD trails by 1.5-2.4 pp; between 3 and 10 m, 58.7% of them, by 9.2-10.9 pp; beyond 10 m it leads by 17.1.
A band's AP is read across its row, not against the pooled figure, since a person and the detection on them can fall either side of an edge.
The near gap quoted before, 4.8 pp under 1.5 m (75.44% against 80.26%), set the seed-0 detector before circular padding against the cutout read through the vote grid as it was.
The near band still fails by over-reporting: under 1 m, each detector at its own peak-F1 threshold, TAKHeLiPeD misses fewer people than the cutout (0.050 against 0.073 a frame) and reports 0.099 false positives against 0.025, half of them beside a person.
Beyond 3 m both miss mostly by having a candidate and ranking it low, TAKHeLiPeD 1.87 of its 2.20 misses a frame and the cutout 1.43 of its 1.68, and each leaves under 0.15 people a frame with no candidate within 1 m: the gap there is ranking, as on every dataset (section 6.6).
Wider median windows and drawing near scans more often were screened at stage 2 and do not move the near band; a merge radius widening near the robot ties (JRDB 77.65% retrained against 77.32%, DROW 75.58% against 75.48%) and stays an off plug-in; circular padding, adopted for full circles, gains +2.8 / +11.8 pp under 1.5 m at stage 2.
Read on every dataset in finer bands, the 0-1 m band trails the best band by 10-17 pp on FROG, DROW, JRDB and Sixth-Sense alike, and the cutouts trail there too, DROW's and JRDB's (66.68% against its 81.83% at 1.5-3 m), so **the near range is hard for every detector, not a limit of the full-scan architecture**; on DROW the whole detector beats the cutout in every band, by +21.4 pp under 1 m, where a person no longer fits one cutout.

**Both fit JRDB's training recordings alike, and stage 2 loses twice as much on new ones.**
The same bands on train, each detector through the decoder its cell is read with, stage 2's val-best weights against DROW3's last:

| JRDB, person AP at 0.5 m | DROW3 train | test | lost, pp | stage 2 train | test | lost, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-1 m | 66.87% | 66.68% | 0.19 | 61.55% | 58.81% | 2.74 |
| 1-1.5 m | 84.43% | 74.43% | 10.00 | 75.00% | 68.53% | 6.48 |
| 1.5-3 m | 91.50% | 81.83% | 9.67 | 90.66% | 76.01% | 14.65 |
| 3-5 m | 91.47% | 80.38% | 11.09 | 89.26% | 66.81% | 22.45 |
| 5-10 m | 87.72% | 71.26% | 16.45 | 87.94% | 56.15% | 31.79 |
| beyond 10 m | 54.06% | 25.25% | 28.81 | 72.23% | 34.99% | 37.23 |
| every range | 93.73% | 83.29% | **10.44** | 94.42% | 71.81% | **22.61** |

Between 1.5 and 10 m the two fit the training recordings within 2.3 pp in every band, and on the test's recordings stage 2 loses 1.5 to 2 times what the cutout loses, the more the farther the band.
Under 1.5 m stage 2 is lower on train too, a shortfall of fit rather than of transfer; beyond 10 m it is ahead on both.
At the 0.3 operating threshold both detectors' false positives a frame double from train to test (DROW3 4.96 to 11.06, stage 2 6.68 to 14.19), and only stage 2's misses do (0.34 to 0.69, against DROW3's 0.44 to 0.45): in new rooms stage 2 loses people as well as precision, the cutout only precision.
This is DROW's pattern (section 6.2), milder after the per-position normalisation: a train / test ratio of 1.31 against the cutout's 1.13, where DROW's had been 2.16 against 1.05, and on both datasets stage 2's ratio climbs with range faster than the cutout's, on JRDB 1.19 to 1.57 between 1.5 and 10 m against 1.12 to 1.23.
It is what the reading that a cutout transfers because it sees only a metre of one scan, here DR-SPAAM's 1.0 m wide and 0.5 m deep, predicts, and it does not isolate the cause: a field bounded in metres, the cutout's depth clip and a cutout-like local branch, each built into stage 2, tied on DROW or JRDB ([`../memory/rejected-ideas.md`](../memory/rejected-ideas.md), [`../memory/performance-log.md`](../memory/performance-log.md)).
One seed each.

**Identity.**
JRDB is the one dataset that labels identities.
Passed through a gallery that hands a lost identity to a newcomer who appears soon after and near where it was lost ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 3.6), the memory's slots reach an IDF1 of 51.08 +- 1.49% against SORT's 50.84 +- 0.36% under its own val-chosen gallery: a tie on identity, with the memory ahead on detection, MOTA 42.83% against 34.69%.
With both trackers galleried, what separates them is mostly what each one reports, not how it links it.

### 6.5 Sixth-Sense

Sixth-Sense is read with JRDB's recipe: stage 2 trained on the camera's crop, its weights wrapped circularly and read on the full circle, and the memory fed the full circle with its loss inside the camera's view.

**Why the memory is fed the full circle.**
Trained on the crop, as the other datasets' recipe would have it, the memory lost on the test's crop on every seed while gaining on val; with the frozen rows unscored its gain read -0.70 +- 6.20 pp inside the camera's view and +2.95 +- 6.54 on the circle.
Two causes were measured without training.

- *The frozen rows*: a scene that keeps its place relative to the robot looks to the memory like a still object kept in view, so its slots grow old and the memory lifts them; it made 57-78% of the test's person-like objects on old slots, and leaving those rows unscored took most of the loss away.
- *The panning head*: on every other dataset a candidate's precision rises with its slot's age (DROW 3.3% to 13.3%, FROG 10.9% to 46.6%, JRDB 15.7% to 25.0%), and the memory's gain rests on people on old slots.
  On the crop it is the reverse: a person stays in view a median 1-1.5 s and returns on a new slot, while a fixed object is found where its slot left it, so at 1-3 m the test's old-slot candidates are 16-18% people, against 46-50% over the full circle.

Fed the full circle, the memory sees people keep their slots, and gains on eight readings of nine at under half the crop-trained memory's seed spread; the ninth, seed 0 inside the camera's view, reads -0.44 pp.
A lever discounting slot age was not built, since it would cost every dataset where an old slot is evidence for a person.

**The plug-ins are on here against their condition, and win.**
Sixth-Sense's test room is in training (`lab`, the day before), as FROG's is, so the condition of [`ARCHITECTURE.md`](ARCHITECTURE.md) section 4.1 says the per-position norm, kernel 5 and the room should be off.
The frozen FROG stage 2 was run end to end with everything else unchanged, one seed, before the memory was fed the full circle:

| reading, seed 0 | JRDB's recipe | the frozen FROG stage 2 | difference |
| --- | ---: | ---: | ---: |
| stage 2, test crop | 38.44% | 41.37% | -2.93 |
| stage 2, inside the camera's window / outside it | 42.79 / 63.32% | 42.77 / 60.15% | +0.02 / +3.17 |
| **whole detector, full circle** | **67.94%** | 61.91% | **+6.03** |

**Read part by part, the condition holds per view, not per recording**: on the crop, the view training saw, the frozen stage 2 leads by 2.9 pp, as on FROG; inside the camera's window the two tie to 0.02 pp; outside it lie 296 deg of rays the crop-trained network never had as input, and there the parts buy 3.2 pp.
That reading is one seed's: an observation, not a rule.

**The fixed splits** agree: `balanced` reads 75.71 +- 1.04% on the circle, inside the published split's spread, and its val reads stage 2 at 87.42%, as easy as the published val, so the 18-minute near-replay was a real flaw and not the cause of the test's gap.
On both fixed splits the memory gains on every seed, where the crop-trained memory, at one seed, read 73.02% and 74.56% whole, and -1.01 pp under stage 2 on `geometry-balanced`.

**The range paste is recommended for Sixth-Sense, and its test cannot show it.**
The published test holds 162 of its 3,715 tracker-labelled people at 4-7 m, and stage 2 finds nobody past 4 m on the OptiTrack crop with or without the paste; `geometry-balanced`'s test holds 1,359 of 9,057 there, and with the paste stage 2 gains +1.01 pp, up in every range band, at one seed and inside the spread.

**Against the third parties, this is the one row TAKHeLiPeD does not lead.**
Each was trained here at one seed by its own recipe and read as the row is, on the full circle against OptiTrack with the frozen rows unscored: DR-SPAAM streaming 79.69%, DROW3 79.25%, LFE-Peaks 78.33%, against TAKHeLiPeD's 74.50 +- 4.11% and the authors' released model's 71.68%.
**The gap lives outside the camera's window.**
Cut on the same 6,934 frames, TAKHeLiPeD trails DR-SPAAM by 0.7 pp and LFE-Peaks by 2.7 inside the window, where the labels it trained on are, and by 6.2 and 4.0 outside it, where 86% of the test's people stand.
All three learnt people from the window's labels alone; outside it each reads beams no label taught it about, and TAKHeLiPeD carries least of what it learnt there.
The cut says where the gap lives, not why: a stage 2 trained the window way, as its memory and DR-SPAAM were, is the run that would separate the training regime from the model (section 11).

### 6.6 What the datasets agree on

- **The memory adds to every one**: 4.8 pp on FROG, 13.5 on DROW, 4.8 on JRDB and 5.1 on Sixth-Sense's circle on the published splits, and 5.8, 13.0, 7.4 and 4.6 on the fixed ones.
- **The detector runs inside every sensor's scan period** on four CPU threads, at 12-52% of it at the 99th percentile.
- **Where a fixed split moves a number, it is not the person result.** On DROW it is the walker class, and what moves it is range; on FROG it is the test's composition: 19.1% of `balanced`'s test frames hold nobody and can only cost precision, and on the freeze, read on identical frames, 2.44 of the 3.80 points `balanced` cost were that composition.
- **Every band fails by ranking, not by grouping or reach.** Split by cause at each detector's own peak-F1 threshold, the same two causes lead under 1 m, between 1 and 3 m and beyond 3 m on all four datasets: a person with a candidate inside 0.5 m that scored below the threshold (63-94% of the misses past 1 m), and a confident detection on no one (56-99% of the false positives).
  Displaced detections, duplicates and people with no candidate at all are each a few percent.
  The exceptions are where the scan gives too little: under 1 m on DROW, where both detectors miss mostly by having no candidate, and beyond 3 m on Sixth-Sense (29% absent).
  No range-specific mechanism is indicated, which is why range-specialised detectors are future work (section 11).

---

## 7. The published detectors, and how faithfully they are reproduced

Every detector compared against falls into one of three provenance categories, and the category decides how a number from it reads: a published figure is the authors', a released network scored here is their weights through this project's pipeline, and a retrain is their network under a recipe run here.
Every figure in [`COMPARISON.md`](COMPARISON.md) carries its category in its mark and footnote.
Each reproduction was audited line by line against its official source, code where public and the paper otherwise; what each audit found is below.
Released code is scored as released: a defect found in it is reported, not patched.

### 7.1 DROW3 (Beyer, Hermans & Leibe, 2016; Beyer et al., *RA-L* 2018)

**The cutout.** For each beam, a window of 48 neighbouring ranges, fixed in metres at the beam's own range (1.66 m wide, 1.0 m deep), is resampled and centred on the beam, and one shared 1-D CNN classifies each window independently, with no communication across beams; a vote head regresses the offset to the person's centre.
With `T` scans, each scan's window is encoded separately, rotated into the current frame by odometry, and the features are **summed** before the heads, so every frame weighs the same.
Its weaknesses are the ones this project's whole-scan design started from: no cross-beam context during feature extraction, a hand-set spatial extent, and a fixed temporal weighting.

**Released weights.** The network is a direct port of the official notebook release and loads its checkpoint (`DROW3x`, `T = 5`, odometry rotation, trained on train and validation) strictly, so every layer shape matches; the definition is character for character the official `DROWNet3LF2p`.
One preprocessing deviation stands: the official cutout downsamples with box-filter averaging and upsamples linearly, where this project's cutout resamples linearly in both directions, which changes the input slightly at close range, where windows downsample.
Scored here on DROW's test, the released weights read 66.48% against the authors' 71.7%.

**Retrained**, at `T = 1`, one seed each: 63.20% on DROW by DR-SPAAM's DROW recipe; 71.75% on FROG by the FROG authors' protocol (their section 5.2.3), 2.2 pp under their 73.9% and the closest of the retrains to its published figure; 83.29% on JRDB by DR-SPAAM's JRDB recipe, decoded by its authors' suppression, against Jia et al.'s 82.9% (71.71% through this project's vote grid as it was, 80.61% grown to the scan's reach; section 6.4); and 79.25% on Sixth-Sense, trained the way TAKHeLiPeD's memory is.

**DROW's annotations are sparse, and it costs coverage, not label noise.**
About 5% of DROW's recorded scans are annotated (17,665 of 341,147 training scans, matching the paper's 24k of 464k), at a regular one-in-five cadence in bursts.
Loss is computed only at annotated frames, and the temporal window ending at one is real consecutive sensor data, as in the official loader, so unannotated frames never act as false negatives.
The limitation is quantity: DROW's training split has 6.1 times fewer annotated frames than FROG's and 2.9 times fewer people per frame, about 17.8 times fewer person annotations in all.

### 7.2 DR-SPAAM (Jia, Hermans & Leibe, *IROS* 2020)

DR-SPAAM keeps the cutout and the per-beam CNN, and replaces the fixed temporal sum with an **auto-regressive spatial attention**: after the first two conv blocks each beam's features attend to the features of its neighbours (11 beams on DROW, 17 wrapping round the circle on JRDB) in a template carried from the last frame, and the template becomes an even blend of the current features and the attended ones.
It is therefore a recurrent memory inside a 2D-LiDAR detector, per beam and spatial, spanning about 0.15 s (section 9.2).
Its *streaming* form, one scan encoded a frame against the carried template, is the published algorithm; its windowed form re-encodes ten scans a frame, costs about five times as much and is reported only for speed.

**The fidelity gap, root-caused and fixed.**
DR-SPAAM's released weights first read **25.8%** on DROW through this pipeline, far below the 70.3% its authors report.
Four explanations were tested directly: the cutout's sample count (correct), the construction arguments (matching the official config), the vote-clustering settings (the official ones gave 26.2%, no change), and the window depth (the official config uses ten scans, not five; fixed, no change).
The cause, found by diffing the official `scans_to_cutout()` against this project's: DR-SPAAM's config uses a narrower, shallower cutout than DROW's (1.0 m wide and 0.5 m deep against 1.66 and 1.0), and the official code **divides** the centred window by its depth, a step this project's cutout lacked.
For DROW's own weights, at a depth of 1.0, the division is a no-op, which is why DROW3 looked fine throughout; for DR-SPAAM's, at 0.5, every feature was halved, inside a depth tunnel twice too wide.
With the division and DR-SPAAM's own cutout, the released weights read **69.08%** in streaming form, just under their paper's 70.3% and above DROW3's, the paper's ordering.

**One training-only deviation**: this project's training pass detaches the template on every step but the last, where the official training code back-propagates through the whole chain.
It does not affect inference with the released weights, and every DR-SPAAM retrain here carries it.

**Retrained**, one seed each, by its own recipes: 67.40% on DROW (40 epochs, last weights, 1.7 pp under its released weights through the same pipeline; ten scans and the attention add 4.2 pp over DROW3's one-scan retrain); 83.04% on JRDB by its authors' suppression, 70.91% through the vote grid as it was (ten scans, the wrapped 17-beam window, 20 epochs, last weights; Jia et al. 84.9%, section 6.4); and 79.69% on Sixth-Sense.
On FROG its cell is the FROG authors' published 75.6% (`T = 5`), with the released network timed on FROG's scans.

### 7.3 Li2Former (Yang et al., *IEEE TIM* 2024)

Li2Former keeps the cutout and replaces DR-SPAAM's spatial attention with a **temporal Transformer** over each beam's `T` cutouts, plus, in training only, a batched spatial encoder that attends across the samples of a mini-batch (after BatchFormer, Hou, Yu & Tao, *CVPR* 2022).
Its paper's DROW figure, **76.4%** person AP at 0.5 m (72.5% at 0.3 m), is the strongest published one on DROW.

**Two classes, and only one is Li2Former.**
`Li2FormerDetector` was written from the paper's prose before the authors' code was found; it has one temporal encoder layer and no cross-beam path, so it is **not** the published architecture, and nothing measured from it fills a Li2Former cell.
`OfficialLi2FormerDetector` wraps the authors' own code, `ai-winter/Li2Former-v1` at commit `a19e134`, GPL-3.0 and so downloaded at install rather than vendored into this MIT repository.

**What their released code contains.**
It is a ROS deployment copy: no weights and no training recipe.
Its `MODE` is the architecture, and only two of its four values are the paper's: `TEMPORAL`, the value in its only published config, runs the temporal encoder alone, where the paper's Omni-Dimension Aggregation is `SERIAL` or `PARALLEL`.
Two shapes in its heads and losses matter more than anything in the backbone.

- **A clamp.** The regression head ends in a ReLU, so both vote channels are non-negative, while their own coordinate transform produces a signed lateral offset and their own augmentation negates it on a coin flip; against a zero-mean symmetric target the best non-negative constant is 0, and the ReLU's dead zone has zero gradient.
- **An escape basin in the adaptive focus mechanism**, which the paper credits with the difference between 76.4% and 74.8%.
  It weights each positive beam's vote error `e` by a bell over the error itself, `w(e) = a * exp(ln(1/3) * (e/r - 1)^2)` with `a = 1.5` and `r = 0.525 m`, and averages `e * w(e)`.
  That product peaks at `e = 1.34 r = 0.70 m` and **decreases monotonically for every larger error** (0.051 at 1.5 m, 7e-7 at 2.5 m), so past 0.70 m moving a vote *further* from its target lowers the loss.
  The loss therefore has two zeros, every vote on target or every positive beam escaped, and the classification term cannot tell them apart.
  The basin is crossed by the tail, not the mean, so the collapse is abrupt and late: watch the error, not the loss.

Their decoder projects each beam's vote and suppresses greedily within 0.5 m, and their metric is a greedily matched `sklearn` AP; one inference pass scored all four ways, crossing their decoder and metric with this project's, prices the whole decode-and-score path at +0.1 pp at 0.5 m and +0.5 pp at 0.3 m.

**What their paper settles** (checked against the published version):

- the architecture: a 1-D convolutional backbone over cutouts, three cascaded ODA blocks each a temporal Transformer encoder, the batched spatial encoder in a training-only auxiliary stream, a learned mix of average and max pooling over time, and two-layer heads;
- the recipe, which the repository lacks: Adam at batch 16 for 40 epochs, the rate decayed exponentially each iteration from 1e-4 to 1e-6, `T = 5`, the focus mechanism at alpha 1.5 and delta 0.33, the cutout of DROW and DR-SPAAM;
- their DROW val AP is 55.3%, which they attribute to val holding more distant people, the val-test asymmetry section 3.2 measures;
- **their JRDB is not this project's**: they synthesise 2D input from a 10 cm knee-height slice of the 3D cloud, and their JRDB baselines were scored on that input too, so their 81.4% cannot be set against any number read from JRDB's 2D lasers;
- their baseline rows come from Jia et al. 2021's pseudo-label work, not from DROW3's and DR-SPAAM's own papers;
- their speeds are GPU figures (28.6 FPS on an RTX 2060 laptop), and their stated limits are more parameters and a lower frame rate than CNN detectors, and trouble with fast pedestrians.

**Why it has no number here.**
Trained here on DROW at batch 1 for 12 epochs, the only setting that fit at the time, their network read **48.1%** at 0.5 m and 40.5% at 0.3 m, 28.3 and 32.0 points short of their figures; at batch 1 the batched spatial encoder has nothing to attend across, so the mechanism the paper adds never trained.
Their own recipe was then probed on DROW: it fits this GPU only with its activations recomputed, took about 27 minutes a step, and ran the host out of committed memory at its second step, twice, the second time on a host doing nothing else; where it could run, training would take up to about 150 hours.
A number from a port that misses its own DROW figure by 28 points would not be Li2Former's, so Li2Former is an honest skip on every row, its DROW and knee-slice JRDB figures quoted as published.

### 7.4 LFE-Peaks and LFE-PPN (Amodeo et al., *Frontiers in Robotics and AI* 2025)

The FROG authors' own detectors, and the closest prior work to this project's stage 2: a fully convolutional network over the **whole** scan, no cutout, reading one scan's ranges as `1 - r/10`, with no temporal input and no odometry.
They differ in the head: LFE-Peaks finds peaks in a per-beam probability map and merges nearby centroids ("Centroids that are close together are interpreted as legs or part of legs, and merged together into final person detections using a NMS-like process", their section 5.2.4); LFE-PPN predicts, for each of 120 six-beam sectors, a score and an offset for each of 30 depth anchors, then suppresses greedily by distance.

**Released weights.** The authors' ONNX exports are run as released through ONNX Runtime, so the network is exact; the decoding around it is this project's, and three things in it had to be recovered from the graph and the published figures.

- **LFE-Peaks' merge step** was missing at first, so a person whose legs gave two peaks scored as two detections; it now merges, and its radius is chosen as LFE-PPN's is.
- **LFE-PPN's anchors** are 30, endpoint-inclusive from 0.2 to 10 m (the graph's own output shape, not the 31 the paper's formula suggests), and both offset channels are normalised by their own anchor cell's extent, which the first decoder had wrong (raw metres 50.5% against 65.8-68.5%).
- **Both merge at 0.30 m**, the radius that reproduces LFE-PPN's published AP at both association distances the benchmark reports; LFE-Peaks then reads 65.2% against its published 65.6% and LFE-PPN 69.5% against 69.2%.

A residual mislocalisation in the LFE-PPN decoding, visible only at 0.3 m, remains open (section 11).
An early evaluation bug computed LFE's recall against its own detections rather than against the annotations, inflating LFE-Peaks to 86.2%; it was found because a same-network, same-weights figure 21 points above the paper's is implausible, and LFE now goes through the same precision-recall code as every other detector.

**The architecture, read out of the graph.**
The paper's prose does not give LFE-Peaks' network, and its ONNX graph does: 29 convolutions and 53,258 parameters, a 1x1 lift of the scan to 32 channels beside a kernel-9 convolution, then five residual blocks of depthwise and pointwise convolutions, the later ones concatenating the beams' **maximum**, broadcast back, to their features before widening to 64 and then 128 channels, and a sigmoid head.
A port built to that order reproduced the convolution inventory exactly, and stopped at blocks 4 and 5, whose dataflow reaches 128 channels through an `Expand` whose semantics did not fall out of the node list; guessing it would have produced a network that could not be called LFE's, so the port was dropped.

**Retrained by its authors' own code**, as released, one seed each: 22.70% (PPN) and 17.91% (Peaks) on DROW, 5.45% and 43.70% on JRDB, and 42.54% and 78.33% on Sixth-Sense, where trained on the full circle with its loss in the window instead its Peaks head collapses to 35.88%.
The collapse comes from what the circle holds outside the window, not from the masked loss: with every training ray outside the window blanked to no return, the same loss and the same test circle, Peaks reads 74.23% and PPN 46.86%.
Every ray's prediction sees the whole circle through the beams' broadcast maximum, and the people outside the window are labelled nowhere in training; the model fires on that content at test, 8.27 confident detections a frame outside the window against the crop-trained head's 3.00.
Off FROG, LFE-PPN falls far below LFE-Peaks every time.
Whether LFE's 65% on FROG is its architecture or its training is open: its published recipe never shuffles its training frames and early-stops on a validation loss over frames drawn from the recordings it trains on.

### 7.5 Sixth-Sense's model (Arreghini et al.)

The authors' released model is their paper's fully convolutional baseline: 32,360 parameters, a 43-ray receptive field with circular padding, over the 30 newest fused scans moved into the current pose.
Their released code runs it and their scorer as released, and the same outputs are scored with this project's AP at 0.5 m.
**Their AP is not this project's**, though both match at 0.5 m one to one: it integrates over a fixed grid of 28 thresholds, and each person is a set of rays every one of which enters the matching as its own target.
The released labels mark each person on three rays, so their released scorer caps recall near a third: run on their own released model it reads 10.32% with recall stopping at 31%, where this project's AP on the decoded people reads 63.98%, and their published figures cannot be reproduced from the release.
On Sixth-Sense's test, scored here, the released model reads 71.68%; their `train.py`, run here as released on the other datasets, reads 62.52% on FROG, 11.77% on DROW and 29.11% on JRDB.

### 7.6 Classical baselines, and two detectors that are not comparable

Three classical detectors recur as the weakest baselines in the papers compared against, and none is measured here.

- **The ROS `leg_detector`** (Pantofaru, 2010) is the detector a ROS user would reach for, and the weakest baseline of DROW, Li2Former and FROG (20.2% on FROG in the FROG paper's Table 4).
  It is not the rule-based counterpart it looks like: it classifies laser clusters by hand-made features (point count, width, linearity, circularity, boundary regularity) with a **trained random forest** shipped with the package, so a number for it here would be zero-shot transfer from its authors' data and sensor height beside in-domain numbers.
  Obtaining one means replaying a dataset as `LaserScan` messages inside ROS 1, which is end-of-life and has no successor of it in the ROS 2 people stack.
  It is cited, and revisited only alongside a ROS deployment of TAKHeLiPeD (section 11).
- **Arras et al.'s segment classifier** (*ICRA* 2007): boosted hand-made geometric features on jump-distance segments.
  No official training code was released, and DROW's own paper fell back on a third-party reimplementation.
- **Leigh et al.'s joint leg tracker** (*ICRA* 2015): a Kalman tracker pairing leg clusters into people.
  DROW's evaluation found it stops producing detections beyond about 7 m and needs per-dataset threshold retuning.

**PeTra and ST-Block are left out of the comparison as not directly comparable.**

- **PeTra** (Guerrero-Higueras et al., *Frontiers in Neurorobotics* 2019) projects a scan into a 256 x 256 occupancy grid at about 2 cm and segments legs with a U-Net, then pairs legs into people.
  It outputs leg segmentations with no detection score, so it has no AP of its own; its FROG figure (50.1%) exists only through the FROG authors' adaptation, whose code and weights were not released.
  Its own paper reports about 0.3 s a location estimate.
- **ST-Block** (Arreghini et al., arXiv 2607.21309, 2026), factorised space-time convolutions over 30 scans with circular padding, released no code or weights.
  Its published figures (66.4% on FROG, 3.36 ms on a robot's CPU; 51.4% on its own Sixth-Sense test) were measured on an unreleased test split under the per-ray AP above.
  It is the closest design to this project's yet, and it is discussed as related work (section 9.1).

---

## 8. The shared pipeline's preprocessing

TAKHeLiPeD reads one raw scan and needs none of this section; it describes what the shared pipeline does for the other detectors, and what the project's earlier networks read.

**The raw scan** is a 1-D array of `N` ranges, `r_i` in metres, at fixed beam angles `phi_i = phi_min + i * dphi`, uniformly spaced.
A missing return reads the sensor's maximum: 29.96-29.99 m on DROW, which is why DROW's `max_range_m` is 29.99 m and not 10.

**Coordinates.**
The earliest whole-scan designs read a three-channel `(r, x, y)` per beam, `x = -r sin(phi)` sideways and `y = r cos(phi)` forward: `r` gives the scale signal a fixed kernel cannot otherwise infer, since a person at 2 m spans about 12 beams and at 8 m about 3, and `(x, y)` lets a kernel see a constant-diameter body directly.
The whole-scan line of section 5.1 then dropped the Cartesian channels and read raw range only, by its own constraint; TAKHeLiPeD's stage 1 restores beam-local geometry as features in each beam's own frame, free of the robot's pose ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 2).

**Odometry alignment.**
When `T` consecutive scans are stacked, the robot moves between them.
The cutout detectors correct only the rotation, as DROW does: the accumulated rotation from each past scan to the current one shifts its beam angles, and the scan is resampled onto the current beam grid; translation is ignored over a window of a fraction of a second.
FROG's authors publish each recording's odometry at about 10 Hz, interpolated here to every scan, and DROW and JRDB carry their wheels' odometry; an odometry estimated from the scans by ICP is the fallback for a recording without one ([`../memory/data-model.md`](../memory/data-model.md)), and a missing file raises rather than reading as a robot standing still.
TAKHeLiPeD's memory uses the full pose, rotation and translation, to keep its slots in room coordinates.

**Cutout extraction**, for DROW3, DR-SPAAM and Li2Former only: for each beam, a window of `S` samples (48 for DROW3, 56 for DR-SPAAM, 64 for Li2Former) at a fixed metric width around the beam's own range, its ranges centred on that range, clipped to a depth tunnel and divided by the tunnel's depth.
Each detector's own width, depth and sample count are taken from its own config, which is where DR-SPAAM's fidelity gap came from (section 7.2).

---

## 9. Related work

Venues below were checked against abstracts, proceedings pages or code, and the papers marked *read* were read in full.

### 9.1 Person detection in 2D range data

**The cutout family**, detailed in section 7: DROW (Beyer, Hermans & Leibe, *ICRA* 2016, arXiv 1603.02636; Beyer et al., *RA-L* 2018, arXiv 1804.02463), DR-SPAAM (Jia, Hermans & Leibe, *IROS* 2020, arXiv 2004.14079) and Li2Former (Yang et al., *IEEE TIM* 2024, doi 10.1109/TIM.2024.3420353).
All three cut a fixed polar window per beam and process it with a per-beam CNN, with no (DROW) or only local (DR-SPAAM) communication across beams during feature extraction, and handle time by a fixed sum (DROW), an auto-regressive template (DR-SPAAM) or a temporal Transformer (Li2Former).

**Whole-scan detectors.**
Giving the network the whole scan is not new, and three works do it.

- **LFE-Peaks and LFE-PPN** (Amodeo et al., *Frontiers in Robotics and AI* 2025, arXiv 2306.08531) apply a fully convolutional network to the raw scan, one scan at a time (section 7.4).
  They are the closest prior work to stage 2; TAKHeLiPeD's stage 2 differs in its network, a ConvNeXt U-Net with a DROW vote head, and its pose-invariant beam features, and the whole detector in carrying an object memory across scans.
- **PeTra** (Guerrero-Higueras et al., *Frontiers in Neurorobotics* 2019, doi 10.3389/fnbot.2018.00085) rasterises the scan into an occupancy grid and segments legs with a U-Net, then pairs legs and tracks them; its title is a tracking paper (section 7.6).
- **Arreghini et al.** (IDSIA; *read*): Sixth-Sense (*ARSO* 2026), self-supervised spatial awareness of people from a planar LiDAR, whose released dataset and model this project evaluates (sections 3.4 and 7.5); and *Factorized spatio-temporal convolutions for human pose estimation from planar lidar* (arXiv 2607.21309, July 2026), ST-Block, **the closest design to this project's yet**: a whole-scan network of about 40k parameters, circular 1-D convolutions over a 360 deg scan, and causal temporal convolutions over 3 s of scans moved into the current pose by odometry, trained by cross-modal self-supervision on its authors' own data.
  It reads 66.4% on FROG in 3.36 ms on a robot's CPU, so a 3 s window lands at LFE's level, which agrees with this project's finding that a window is not the lever (section 2).
  Its two ideas this project had not used are circular convolutions on a full circle, now a plug-in for JRDB and Sixth-Sense, and a motion-compensated history fed to the detector, which stage 2's coarse temporal convolution tried and the ablation removed.

**Knee height, and the classical line.**

- **Taipalus & Ahtiainen**, *Human detection and tracking with knee-high mobile 2D LIDAR* (*IEEE ROBIO* 2011; *read*): the earliest knee-height 2D-LiDAR person detection on a mobile robot found, and the sensor placement TAKHeLiPeD's name commits to.
  Hand-set leg heuristics on clusters, legs paired within 0.5 m, and a per-candidate *human existence probability* updated each scan, raised when the candidate has moved more than 1, 3 and 10 m, so motion is part of the evidence.
  Its stated "real drawback of LIDAR-only detection" is that stationary people look like the background, and its fix is an aggressive decay of belief on stationary candidates: the failure stage 3 addresses by learning rather than by a hand-set decay.
- **Weinrich, Wengefeld, Schroeter & Gross**, people and their walking aids in 2D laser data from distance-invariant features (*IEEE RO-MAN* 2014; *read*): walking-aid classification before DROW, from features extracted over a baseline of fixed metric width, prior art for a metric rather than angular receptive field.
  It also measures that sensor height changes the data: clearly separated legs fall from 59% of persons at 23 cm to 35% at 40 cm, so a detector trained at one height should not be assumed to transfer to another.
  Its code is Gandalf (TU Ilmenau), which outputs positions with no class and no score.
- **Mozos, Kurazume & Hasegawa** (*International Journal of Social Robotics* 2010): lasers at three heights, the multi-height alternative to one knee-height plane.
- **Arras et al.** (*ICRA* 2007), **Leigh et al.** (*ICRA* 2015) and the ROS **`leg_detector`**: the classical baselines of section 7.6.

**Training without manual labels.**
Jia, Steinweg, Hermans & Leibe (*ICRA* 2021, arXiv 2012.08890; *read*) train 2D-LiDAR detectors on pseudo-labels from an RGB person detector through a calibrated camera, close to manual-label performance; their Table II is the source of the JRDB figures this project quotes (DROW3 82.9%, DR-SPAAM 84.9%), and their protocol is the one this project's JRDB row follows.
Aguirre & García-Silvente did the same transfer from images earlier (*IJCIS* 2019) and paired it with a Kalman tracker (*Neural Computing and Applications* 2023), and Sixth-Sense labels its training data with a body tracker.

**2D against 3D.**
Jia, Hermans & Leibe, *2D vs. 3D LiDAR-based person detection on mobile robots* (*IROS* 2022, arXiv 2106.11239), set DR-SPAAM against CenterPoint on JRDB: 3D wins overall, but on the people the 2D laser actually sees the two are about equal, and 2D is faster.
In 3D LiDAR, whole-scan convolutions over a range image are the standard (Sun et al., *RSN*, *CVPR* 2021), useful context and not a comparison for a 2D, person-only, robot-scale setting.
A temporal convolutional network over already-extracted 2D-LiDAR trajectories classifies activities (Luo, Poslad & Bodanese, *IEEE IoT Journal* 2020), and a static 2D LiDAR near the floor classifies activities and falls (Bouazizi, Ye & Ohtsuki, *IEEE IoT Journal* 2022): other tasks on the same sensor.

### 9.2 Memory inside a detector

**A recurrent memory inside a 2D-LiDAR person detector already exists: DR-SPAAM's template**, which keeps backbone features and updates them recurrently as each scan arrives (section 7.2).
That memory is per beam and spatial, not keyed to objects, and spans about 0.15 s.
**Deep Tracking** (Ondruska & Posner, *AAAI* 2016) and **Deep Tracking on the Move** (Dequaire et al., *IJRR* 2018) carry a learned recurrent memory over raw 2D laser scans for seconds, through occlusion, from a moving platform, keyed by grid cell rather than by object: the addressing section 5.2 shows failing when it is built by hand.

**Object-level memory fused into detection is prior art in other modalities.**

| work | data | causal | claimed detection gain |
| --- | --- | --- | --- |
| MAD (Agro et al., *CVPR* 2025) | 3D LiDAR and camera; Waymo, Argoverse 2 | yes | **+2.5 to +7.6 AP** over the detectors it wraps, from a memory bank of past beliefs carrying trajectory forecasts |
| MoDAR (Li, Qi et al., *CVPR* 2023, arXiv 2306.03206) | 3D LiDAR, Waymo; a tracker's forecasts fed back as virtual points | online, 9.1 s of past; also offline | pedestrian AP online **+1.5 to +3.4** |
| Tokmakov et al., *Learning to Track with Object Permanence* (*ICCV* 2021) | video | yes | CenterTrack with a spatio-temporal ConvGRU memory over the whole history, to localise fully occluded objects |
| Detect to Track and Track to Detect (Feichtenhofer, Pinz & Zisserman, *ICCV* 2017) | video, ImageNet VID | no | 74.2 -> 79.8 mAP over its frame-level detector |
| 3D Auto Labeling (Qi et al., *CVPR* 2021); Seq-NMS (Han et al., 2016) | 3D LiDAR; video | no | weak detections rescored from linked strong ones |
| DR-SPAAM (*IROS* 2020) | 2D LiDAR | yes, ~0.15 s template | +1.9 AP on FROG, 5 scans against 1: temporal, not tracking |
| ST-Block (Arreghini et al., 2026) | 2D LiDAR | yes, 3 s window | 66.4% on FROG; its Kalman tracker only smooths field demonstrations |

MAD's motivation is this project's almost word for word: detectors see a 0.1-0.3 s window, and memory fills what occlusion and a narrow field of view remove.
Its differences are the sensor, a forecast-carrying memory bank, and no embedded-cost constraint.
**Cross-domain magnitudes do not compare**: MAD's and MoDAR's gains are 3D-box AP on driving data, this project's is point AP on 2D range data, so they are the same phenomenon in other sensors, never a smaller or larger number.

**What is left for TAKHeLiPeD, stated precisely.**
For knee-height 2D LiDAR person detection, it contributes an **object-keyed memory inside the detector that acts before the threshold**, at a per-frame cost that does not grow with the recording (2.57 ms a frame on FROG), over a measured horizon of about 10 s rather than DR-SPAAM's 0.15 s template or MAD's forecast bank.
As far as this search reaches, it is **the first 2D-LiDAR detector to report a detection gain from object-level memory**: +4.77 pp of AP at 0.5 m over its own candidates on FROG at three seeds, and a gain on every dataset (section 6.6).
The within-model gain is the defensible number, not the margin over a published figure measured elsewhere.
The tracking literature's accurate name for the mechanism is a **learned, causal, object-keyed track-before-detect over a detector's sub-threshold candidates** (section 9.3); "acts before the threshold" alone is track-before-detect's defining idea, not a new one.
Three findings sharpen the claim (section 5.3): the learned per-slot state is the one part whose removal costs anything; the attention usually assumed necessary for a slot memory is not needed; and feeding the slots back into the detector does nothing here, for a measured reason.

### 9.3 Tracking

Stage 3 associates candidates with slots, keeps an existence score per slot and retires a slot when its score fades: a tracker in structure, though scored as a detector, so the literature it is judged against is multi-object tracking as much as detection.
Tracking-by-detection papers (ByteTrack, OC-SORT, CBMOT, Plozza et al., PeTra, Leigh, Arras, SPENCER) report tracking metrics only, never the detector's AP.

**Detector plus tracker on 2D LiDAR exists, on embedded hardware.**
Plozza et al. (*SAS* 2024, arXiv 2412.15000) run DR-SPAAM, not retrained, followed by Norfair, SORT generalised to several points per detection: MOTA 85.45%, under 0.2 m of position error, at 20 Hz on a Jetson Xavier NX, with no feedback from tracker to detector.
So "nobody combines a learned 2D-LiDAR detector with tracking" is false; they do, modularly.

**Five claims the tracking literature qualifies:**

| claim | what the literature says | consequence here |
| --- | --- | --- |
| a tracker only filters, and cannot lift a person above the threshold | **CBMOT** (Benbarka, Schröder & Zell, *IROS* 2021, arXiv 2107.04327) raises a detection's score from its track's confidence; **ByteTrack** (Zhang et al., *ECCV* 2022, arXiv 2110.06864) matches low-score detections to unmatched tracks in a second pass; **OC-SORT** (Cao et al., *CVPR* 2023) re-associates lost tracks from their last observation | the baseline that tests "memory inside the detector" is ByteTrack with CBMOT's refinement on the same candidates, sub-threshold ones included, tuned on validation: section 6.1's table |
| the slot value rule is this project's design | `v <- v + gain (1 - v) s` is CBMOT's multiplicative score update generalised by a gain; CBMOT also decays unmatched tracks and deletes them on score; track existence as a recursively updated probability goes back to **IPDA** (Mušicki, Evans & Stanković, *IEEE Trans. Automatic Control* 1994) | the value rule is cited to CBMOT and IPDA ([`ARCHITECTURE.md`](ARCHITECTURE.md) section 3.4); only value-ranked replacement is this project's, and it never fires on FROG |
| memory acting before the threshold is new | it is the defining idea of **track-before-detect**: integrate unthresholded evidence over time and declare a weak target once its track is convincing (Salmond & Birch, *American Control Conference* 2001; a learned form, Fishel et al., *ICASSP* 2024) | stage 3 is named a learned, causal, object-keyed track-before-detect |
| JRDB has a 2D person tracking benchmark | its 2D benchmark is image-plane boxes in panoramic video and its 3D one point clouds; it has none on its 2D lasers | the identity figures of section 6.4 are outside the leaderboard, from 3D tracks projected to the ground plane |
| a metric that charges for absolute false positives is needed | **GOSPA** (Rahmathullah, García-Fernández & Svensson, *FUSION* 2017, arXiv 1601.05585) decomposes into localisation error, missed and false targets without normalising by cardinality, and needs no identities | GOSPA is reported beside AP in section 6.1 |

**Classical trackers on the published detectors.**
The same trackers on LFE-Peaks' and LFE-PPN's detections, read as section 5.2 reads SORT, false positives removed per false negative added on populated frames:

| | LFE-Peaks | LFE-PPN |
| --- | --- | --- |
| SORT, `min_hits` 3 | 4.1 (AP 63.7%) | 10.4 (AP 68.6%) |
| ByteTrack, `min_hits` 1 | 4.4 (AP 62.7%) | **27.6** (AP 68.0%) |
| ByteTrack, `min_hits` 10 | 3.4 (AP 60.9%) | 17.8 (AP 67.2%) |
| merge radius 0.30 -> 0.40 m | **21.9** | **about 63** |

ByteTrack trades far better than SORT on LFE-PPN's dense phantom field and about as well on LFE-Peaks, and the merge radius still dominates both, so section 5.2's conclusion survives a 2022 tracker.
CBMOT's confidence without a decay collapses AP on both (49.8-51.2% and 36.6-39.4%), because persistent phantoms saturate as people do.

**Laser people tracking, the lineage:**

| work | what it does | relation here |
| --- | --- | --- |
| Arras, Grzonka, Luber & Burgard, *ICRA* 2008 | multi-hypothesis leg tracker, people as leg pairs, occlusion probabilities adapted to the situation | an occluded person should be remembered and a vanished phantom should not |
| Luber, Tipaldi & Arras, *IJRR* 2011 | learns per place where people appear and disappear, as priors for the tracker | the working form of place-keyed memory, which pays when a platform revisits places for long (section 5.2) |
| Luber & Arras, *RSS* 2013; Linder, Breuers, Leibe & Arras, *ICRA* 2016 (SPENCER) | social-group tracking; laser and RGB-D tracking in dense airport crowds, released as a ROS framework | group interaction is what slot-to-slot attention was meant to learn, and it earned nothing on FROG |
| Wang, Thorpe, Thrun, Hebert & Durrant-Whyte, *IJRR* 2007; Vu & Aycard, *ICRA* 2009 | detection and tracking of moving objects from a moving laser platform, separating static from dynamic structure | the classical frame for slots in room coordinates and for odometry drift |

**Tracking methods closest to stage 3:**

| work | mechanism | relation |
| --- | --- | --- |
| Tracktor (Bergmann, Meinhardt & Leal-Taixé, *ICCV* 2019); CenterTrack (Zhou, Koltun & Krähenbühl, *ECCV* 2020) | the detector carries last frame's objects forward, or reads them as a prior | the detector-in-the-loop precedent for the feedback prior, which section 5.3 measured null |
| MOTR (Zeng et al., *ECCV* 2022); TrackFormer (Meinhardt et al., *CVPR* 2022); MOTRv2 (Zhang, Wang & Zhang, *CVPR* 2023) | objects as persistent queries of an end-to-end tracker; a detector's proposals as its queries | the transformer form of stage 2's candidates feeding stage 3's slots |
| SambaMOTR (Segu et al., *ICLR* 2025) | a state-space model per track | the per-slot recurrence |
| SimTrack (Luo, Yang & Yuille, *ICCV* 2021); PnPNet (Liang et al., *CVPR* 2020); 3D-MAN (Yang et al., *CVPR* 2021); PF-Track (Pang et al., *CVPR* 2023) | tracking inside an end-to-end 3D LiDAR network; a memory bank of past proposals; past and future reasoning over object queries | "memory inside the detector" in 3D LiDAR, beside MAD |
| ImmortalTracker (Wang et al., arXiv 2111.13672) | never terminates a track | the "never emptied" arm of the slot study, which tied |
| Schöller, Aravantinos, Lay & Knoll, *RA-L* 2020 | a constant-velocity model beats learned pedestrian predictors | stage 3's constant-velocity slot prediction |
| GNN-PMB (Liu et al., arXiv 2206.10255) | a Poisson multi-Bernoulli filter with an existence probability per track | the random-finite-set statement of a slot's value |

**Metrics.**
GOSPA needs no identities and fits FROG and DROW on every frame; OSPA and OSPA(2) (Nguyen, Rezatofighi et al., *TPAMI* 2023) are JRDB's own; CLEAR-MOT's MOTA and MOTP (Bernardin & Stiefelhagen, 2008), HOTA (Luiten et al., *IJCV* 2021) and IDF1 (Ristani et al., *ECCV Workshops* 2016) need identities, which only JRDB carries here.

### 9.4 Person following

Chen, Liu, Wu, Wang & Song, *LoPF: an online LiDAR-only person-following framework* (*IEEE TIM* 2022, doi 10.1109/TIM.2022.3212521; *read*), follow a person from a 3D LiDAR on a quadruped and a wheeled robot.
Its detection is a per-cluster classifier, DROW's per-cutout design on a 3D input, and its persistence is a hand-built filter, so it is not a comparison point; two of its ideas carry over: **re-identifying the target by an online classifier trained on self-labelled data**, the piece a follow-me node would need on top of TAKHeLiPeD's identities, and **retraining on the robot from its own labels**, which turned to detection is online adaptation to a place, the condition under which the models here lose most (section 11).
Its *time on target*, the share of a person's frames carrying the identity first given to them, is one of the identity metrics of section 6.4.

---

## 10. Limitations

What this study cannot claim, in one place; how to read any individual number is [`../memory/interpreting-evaluation.md`](../memory/interpreting-evaluation.md).

**Scope.**
Four datasets, each on its published split and on the fixed splits of section 3.
FROG is one venue, and the argument from the phantom finding to the design is FROG's.
Sixth-Sense's test is one recording with three people, labelled by OptiTrack, which loses a person's markers on 37.9% of its rows, and its first 140 s are left unscored for a frozen laser.
FROG and DROW carry no identities, so FROG's tracking comparison is a detection comparison against trackers; the only identity metrics are JRDB's.

**Evidential strength.**
The headline rows are three seeds on FROG, JRDB and Sixth-Sense and five on DROW, mean +- sd, and every fixed split three seeds, except DROW `balanced` without the range paste at one.
The architectural and design-rule screens were made on the freeze, **one seed each against a three-seed control** (sd 0.17 pp), so "inside the range" means no evidence of a difference and never equivalence.
The design-rule screen ran with the selective recurrence, which minGRU replaced on a 0.52 pp tie.
The tracking comparison against ByteTrack + CBMOT is the freeze's, and has not been repeated on the final memory.
Every third-party retrain is one seed.

**Speed.**
Every speed is one desktop (Ryzen 7 5700X; [`COMPARISON.md`](COMPARISON.md), "The host"), one session on 2026-12-21, two cells re-timed on 2026-12-22 and five on 2026-12-23, the CPU at four threads and batch 1.
A desktop is not a robot's computer, and no number here was measured in ROS: the robot's image runs DROW3 alone today.
Published speeds are their authors' hardware and are quoted, never ranked against these.

**The design's own risks.**

- **A person who has not moved yet cannot be judged by movement.** The separating evidence of section 2 needs a person to move eventually; a person standing still for longer than the memory's horizon looks to it like furniture, and stage 2's score is all that carries them.
- **Odometry drift bounds how long a slot's position stays trustworthy.** It held to 0.1 m/s and 0.5 deg/s of steady drift (section 6.1), but a slip or a kidnapped robot, where the pose jumps, was not tested.

**The baselines.**

- **Whether LFE's 65% on FROG is its architecture or its training** cannot be separated yet (section 7.4).
  Every comparison is against LFE as published and as released.
- **A `balanced`-trained model is never set against LFE as published**, which trained on the published split: the difference would mix the training data with the model.
  The matched comparison needs a static control trained on `balanced` too, which is what a retrainable LFE is for (section 11).
- A residual mislocalisation in this project's LFE-PPN decoding, visible only at 0.3 m (-9.4 pp there against -0.6 at 0.5 m), remains open.
- **Li2Former has no number here** (section 7.3): its released code carries no weights or recipe, its paper's recipe does not fit this host, and a port that misses its own DROW figure by 28 points would not be Li2Former's.
- **On JRDB DR-SPAAM and DROW3 lead this detector by about 7 pp**, retrained here and decoded as their authors decode (83.04% and 83.29%), level with their published figures; read through this project's vote grid before it grew to the scan's reach, which could not see 13% of JRDB's people, they had sat 4-5 pp under it.
  The gap lies between 3 and 10 m, where stage 2 fits the training recordings as the cutout does and loses 1.5 to 2 times as much on the test's; the repairs that gave stage 2 a cutout's locality tied (section 6.4).

---

## 11. Future work

**Detectors specialised by range.**
On every dataset the detector reads best between 1.5 and 5 m and worst under 1 m, where the band trails the best one by at least 10 pp; beyond 5 m it degrades on DROW and JRDB, whose scans are sparsest there.
The near and the far band fail differently, on JRDB the near band over-reporting and the far band missing, and an input sized in degrees sees a near person over a hundred beams and a far one over a handful.
Whether a near-range and a far-range detector, or a range-conditioned head, would serve each band better than one network is left open: the measured gaps are moderate, the near band beats the cutout on DROW, the repairs screened for it moved stage 2 by about a point and tied end to end, and split by cause every band fails by ranking rather than by geometry (section 6.6).

**Pre-training on the target domain** (suggested by a colleague).
The backbone could first be pre-trained on 2D LiDAR scans from the target domain with a task that needs no person labels, for example reconstructing masked beams or predicting the next scan, and only then trained to detect people.
Pre-training before the downstream task is standard practice in general computer-vision pipelines.
It could also narrow the gap where training and test data come from different environments, such as different rooms and corridors, as they do in the splits this project evaluates on.
The datasets offer the unlabelled scans for it: about 95% of DROW's recorded scans carry no annotation, and FROG and JRDB record far more than they annotate.

**Running TAKHeLiPeD in ROS, or at least in its Docker image.**
The robot's image runs DROW3 alone ([`ROS_IMAGE.md`](ROS_IMAGE.md)).
The test is a node built on the detector's per-scan `step`, a recorded dataset replayed through the image's file loader, and the detections and latency checked against the offline numbers, then the same on the robot.
The ROS `leg_detector` would be measured there, in its own stack, rather than ported into this one (section 7.6).

**Identity.**
The slots scored by the tracking papers' own metrics on JRDB, HOTA and OSPA(2) beside the IDF1 and MOTA already measured; a loss that keeps one person in one slot, so that a memory held identities itself and needed no gallery; and Sixth-Sense's identities, if its processed files carry OptiTrack's marker identities.
For following, the online re-identification and the on-robot retraining of section 9.4.

**Measurements the baselines leave open.**

- **LFE's network ported from its own graph**, the shape-inference pass over two blocks that stopped the port (section 7.4), so that it can be retrained from scratch under one recipe beside stage 2; the port would also settle LFE-PPN's target encoding and its 0.3 m mislocalisation.
- **Which part of the circle collapses LFE on Sixth-Sense**: blanked outside the window it trains back from 35.88% to 74.23% (section 7.4), and its broadcast maximum and its kernels' reach past the window's edges are not separated.
- **Li2Former** trained by its own recipe on a host with the memory for it.
- **A stage 2 trained the window way on Sixth-Sense**, as its memory and the third parties were, to say whether TAKHeLiPeD's gap outside the camera's window is the training regime or the model (section 6.5).
- **The tracking comparison replayed on the final memory**, with its strata and bootstrap intervals (section 6.1).

**Regimes not measured.**
Zero-shot transfer from FROG to DROW, which is also the only test left of the selective recurrence's elapsed-time term, since DROW's rate is a third of FROG's; and fine-tuning from FROG's weights, the third of the three regimes [`../memory/interpreting-evaluation.md`](../memory/interpreting-evaluation.md) defines.
**On DROW alone**, three levers are unstarted: frame-to-frame difference channels, a range and scale jitter augmentation, and a check of the classification loss's class weighting.

**A distant walker carrying to an unseen recording** (section 6.3): stage 2 finds its training walkers at 2-4 m and loses held-out ones that return as many beams, and no lever for it has been tried.

---

## 12. Reproducing the numbers

Setup, once, is the README's ([`../README.md`](../README.md#setup)): Python 3.12 and `utils/requirements.txt` on any platform, or the root `requirements.txt` on the measured host, Windows 11 with an AMD GPU through ROCm.
The library's first install downloads DROW, FROG, Sixth-Sense and the published weights; JRDB is unpacked by hand ([`../memory/commands.md`](../memory/commands.md)).
On Windows call the virtualenv's interpreter directly ([`../memory/gotchas.md`](../memory/gotchas.md)).
Every command runs from `utils/`; the full command reference is [`../memory/commands.md`](../memory/commands.md).

| what it produces | command |
| --- | --- |
| **The phantom finding**: AP, FP/frame, FN/frame and FP:FN on the populated split, and the person-free columns, for every tracker setting of section 5.2 | `python tracker_sweep.py --tracker sort --max-age 1 --min-hits 1 2 3 5 10 15 20 30 50` |
| the same sweep with the coasting variant, the tracker-design robustness check | `python tracker_sweep.py --tracker simple --max-age 5` |
| ByteTrack and ByteTrack + CBMOT on the published detectors | `python tracker_sweep.py --tracker byte` (and `--tracker byte-cbmot`) |
| **the phantom and duplicate decomposition**, and the persistence figures | `python phantom_analysis.py` |
| **both horizon curves**, the trajectory durations and the saturation points | `python horizon_sweep.py --detector lfe-peaks` (and `--detector lfe-ppn`) |
| the displacement and trail-length oracles on populated frames | `python horizon_sweep.py --discrimination` (add `--max-gap 26` for the gap-tolerant row) |
| recall by range, the sub-threshold miss budget and the close-pair residual | `python range_probe.py` |
| the merge-radius exchange rates against SORT | `python nms_sweep.py --skip lfe_ppn --score-by operating-point` |
| the persistence map; the background model | `python persistence_map.py`; `python persistence_map.py --background` |
| **AP against the published figures** on FROG's benchmark split | `python evaluate.py --dataset frog --frog-mode official --split test --eval-stride 5 --lfe-peaks --lfe-ppn --no-bench` |
| false positives on the person-free frames | `python evaluate.py --dataset frog --frog-mode transferred --split test --lfe-peaks --lfe-ppn --no-bench` |
| AP at the tighter association distance | add `--eval-r 0.3` to either `evaluate.py` command |
| the shuffled-history ablation of section 5.1 | `python evaluate.py --dataset frog --split test --spacetime-cnn <ckpt> --eval-history-mode shuffle --no-bench` |
| DROW's fixed partitions, regenerated by the integer program | `python drow_geometry_partition.py` |
| **the detector at its final seeds on every dataset**: training, calibration, every score, the phantoms, JRDB's identities and the matched CPU sweep | `python queue_phase4.py` (`--list` names its jobs) |
| a trained detector scored on a split | `python train_takheliped.py score --dataset drow --frog-mode balanced --stage2 <ckpt> --memory <ckpt> --test-strides 1` |
| the phantom column of a trained detector | `python empty_scene.py --stage2 <ckpt> --memory <ckpt>` |
| the comparison table's speeds, every cell in one session | `python speed_session.py` |

Before running these:

- **The sweeps cache their detections** (`utils/.tracker_cache/`, `.horizon_cache/`, `.range_cache/`, `.repr_cache/`, `.persist_cache/`), so the first run of each is slow and later ones are fast.
- **`--eval-stride 5` thins what is scored, never what a tracker sees**: a tracker is a deployment-time filter and is always fed every frame, in order, with ego-motion compensation.
- **`range_probe.py` reports recall at one operating point**, which is not AP and never shares a column with one.
- **State the association distance with any FROG AP.** The FROG benchmark reports AP at 0.5 m and at 0.3 m and an mAP averaged over [0.3 : 0.05 : 0.5], and its leading column is that mAP.

---

## 13. Sources

### 13.1 The datasets and the published detectors

The full citations, with the table, figure and row each published figure comes from, are in [`COMPARISON.md`](COMPARISON.md), "Where the published figures come from".

- FROG and LFE: Amodeo, Pérez-Higueras, Merino & Caballero, *Frontiers in Robotics and AI* 12, 2025, doi 10.3389/frobt.2025.1671673, arXiv 2306.08531.
- DROW: Beyer, Hermans & Leibe, *ICRA* 2016, arXiv 1603.02636; DROW3: Beyer, Hermans, Linder, Arras & Leibe, *RA-L* 3(3), 2018, arXiv 1804.02463.
- DR-SPAAM: Jia, Hermans & Leibe, *IROS* 2020, arXiv 2004.14079, and its official code.
- Li2Former: Yang, Yang, Yao, Liu & Chen, *IEEE TIM* 73, 2024, 8505612, doi 10.1109/TIM.2024.3420353; code `ai-winter/Li2Former-v1`.
- JRDB: Martín-Martín et al., *IEEE TPAMI* 45(6), 2023; its 2D-laser protocol and figures: Jia, Steinweg, Hermans & Leibe, *ICRA* 2021, arXiv 2012.08890.
- Sixth-Sense: Arreghini et al., *ARSO* 2026, dataset Zenodo doi 10.5281/zenodo.14936069, code `idsia-robotics/sixth_sense_lhpe`; ST-Block: Arreghini, Nava, Carlotti, Paolillo & Giusti, arXiv 2607.21309, 2026.

### 13.2 What the design borrows

- Temporal convolution and streaming: WaveNet (van den Oord et al., 2016); TCN (Bai, Kolter & Koltun, 2018); streaming keyword spotting (Rybakov et al., *Interspeech* 2020); Continual Inference Networks (Hedegaard & Iosifidis, *ECCV* 2022).
- Backbones and normalisation: U-Net (Ronneberger, Fischer & Brox, *MICCAI* 2015); ConvNeXt (Liu, Mao, Wu, Feichtenhofer, Darrell & Xie, *CVPR* 2022); MedNeXt (Roy et al., *MICCAI* 2023); nnU-Net Revisited (Isensee et al., *MICCAI* 2024); PoolFormer's Modified Layer Normalization (Yu et al., *MetaFormer Is Actually What You Need for Vision*, *CVPR* 2022, and its supplementary material); Group Normalization (Wu & He, *ECCV* 2018).
- Recurrent cells: Mamba (Gu & Dao, 2023); S5 (Smith, Warrington & Linderman, *ICLR* 2023); LRU (Orvieto et al., *ICML* 2023); minGRU (Feng et al., 2024).
- Object-centric memory: Slot Attention (Locatello et al., *NeurIPS* 2020); MOTR (Zeng et al., *ECCV* 2022); TrackFormer (Meinhardt et al., *CVPR* 2022); SambaMOTR (Segu et al., *ICLR* 2025); CenterTrack (Zhou, Koltun & Krähenbühl, *ECCV* 2020); TimePillars (arXiv 2312.17260, 2023).
- Tracking and track management: SORT (Bewley et al., *ICIP* 2016); ByteTrack (Zhang et al., *ECCV* 2022); CBMOT (Benbarka, Schröder & Zell, *IROS* 2021); IPDA (Mušicki, Evans & Stanković, *IEEE Trans.
  Automatic Control* 1994); GOSPA (Rahmathullah, García-Fernández & Svensson, *FUSION* 2017).

### 13.3 Quotes

Direct quotes from the papers this write-up rests on, each checked against its source.

**On how the FROG benchmark chose its recordings** (Amodeo et al., 2025):

> training and validation data are sourced from two sequences "recorded around the time of greatest attendance (around noon, maximizing the number of person annotations)"

> the test set comes "from another different sequence"

> scans "with empty lists of person annotations" are excluded

**On LFE-Peaks' decoding** (Amodeo et al., 2025, section 5.2.4):

> "Centroids that are close together are interpreted as legs or part of legs, and merged together into final person detections using a NMS-like process"

**On stage 2's normalisation** (Yu et al., 2022): Modified Layer Normalization "computes the mean and variance along token and channel dimensions", where vanilla LayerNorm uses the channel dimension only.

**On stationary people** (Taipalus & Ahtiainen, 2011): the "real drawback of LIDAR-only detection" is that stationary people look like the background.

**On PeTra's input** (Guerrero-Higueras et al., 2019):

> "the occupancy map is defined as a 256 × 256 matrix, with a resolution of about 2 cm."

> "PeTra spends ≈0.3 s on calculating a location estimate"
