# JRDB: the dataset, the proposed parameters, and the first run

**Temporary doc** (`memory/dos-and-donts.md`), opened 2026-11-14.
It refines TAKHeLiPeD on JRDB: what the recordings hold, which parameters the architecture takes there, what one seed scores, what its false positives are, and the cutout reference it is read against.
It holds everything learnt about JRDB since the archives were downloaded.
**Status, 2026-11-16: paused until DROW is done** (owner) -- the first seed and the visibility breakdown have reported (sections 4 and 5); the cutout reference was stopped after four of its 40 epochs, with no result, and continues from scratch, now resumable, when JRDB resumes (section 6).
The owner approved the split and the parameters, asked for DR-SPAAM's reading of the data wherever it has no serious flaw, and for the old, basic architecture only until DROW is done.
**It ends** when the cutout reference has reported and DROW's levers have been tried here: the parameters go to `docs/ARCHITECTURE.md` section 6.2, the file format to `memory/data-model.md`, the dataset's properties to `memory/dataset-properties.md`, the record is in `CHANGELOG.md`.
Every number here is in `CHANGELOG.md`.

## 0. Getting the data onto disk

- **JRDB's 2D lasers exist only in its 2019 train rosbags**: the download page offers no test rosbags, so DR-SPAAM's protocol -- and this one -- scores a held-out part of the train split.
- **Five archives from the JRDB 2019 section**: `train_rosbags.zip` (40 GB), `train_timestamps.zip`, `train_labels.zip`, `train_detections.zip` (DR-SPAAM's code loads it unconditionally) and `train_calibration.zip`; images and point clouds are not needed.
- `utils/unpack_jrdb.py` unpacks them into `library/takheliped/include/JRDB-data/train_dataset/`, in DR-SPAAM's layout, and resumes where it stopped; `utils/extract_jrdb.py` then writes the three splits in DROW's format, in about three minutes (`memory/commands.md`).
- `rosbags` 0.11.9 reads the bags, and only the extractor needs it; it is declared in `requirements.txt`, and so is `ruff`, the linter, which had been installed undeclared. A stale install of the library under its old name, `follow_the_drow`, was removed: nothing else was installed beyond the declared packages and their dependencies.

## 1. What the files hold, measured

### The lasers are only in the rosbags

Measured on `meyer-green-2019-03-16_0`, the smallest bag, with the `rosbags` reader:

| topic | frame | beams | field of view | spacing | missing return |
| --- | --- | ---: | ---: | ---: | --- |
| `segway/front_scan` | `front_laser_link` | 587 | 195.3 deg | 0.333 deg | `inf`, plus 2% of readings at 0.002 m |
| `segway/rear_scan` | `rear_laser_link` | 517 | 172.0 deg | 0.333 deg | `inf`, plus 4% at 0.002 m |
| `segway/filtered_scan` | `base_link` | 1,091 | 359.8 deg | 0.330 deg | `inf` |
| `segway/scan_multi` | `base_link` | 1,091 | 359.8 deg | 0.330 deg | written as 26.0 m |

- **Every laser topic runs at 15.0 Hz**: header intervals median 66.7 ms, 5th-95th percentile 66.1-67.2 ms, the longest 69.5 ms.
- **The driver's range limit is 25 m**; the merged scans start at 1.36 m in this recording, the raw ones at 0.1 m.
- **`scan_multi` is the front and rear lasers merged onto one 360 deg grid around the base**, and the topic DR-SPAAM's extractor reads.
  `filtered_scan` holds the same returns with `inf` for a missing one; the grid's last beam, at +179.9 deg, is never filled.
- **Both lasers are mounted 0.30 m above `base_link`**, the front one 0.405 m ahead of the base's centre and the rear one 0.337 m behind it, facing backwards (`tf_static`).
  That is below knee height: FROG's and DROW's sensors sit higher.
- **Odometry is recorded twice at about 100 Hz**, `odom -> base_link`: the wheels' (`segway/feedback/wheel_odometry`) and a filtered estimate (`segway/odometry/local_filtered`).

### The labels, and the transform into the laser's frame

- `labels/labels_3d/<sequence>.json` holds one entry per Velodyne frame at 15 Hz, keyed `000000.pcd` onwards, and `timestamps/<sequence>/frames_pc.json` stamps each.
  Every frame is labelled; a label is a 3D box with `cx, cy`, a track identity `label_id`, and `no_eval`, `distance`, `num_points`.
- **A label reaches the laser's frame by a rotation of -1.5 deg about the vertical, and no translation.**
  Fitted by the distance from each label centre within 12 m to the nearest return of the scan nearest in time, over every fifth frame of three recordings:

| recording | best yaw | median distance to nearest return at -1.5 deg | at 0 deg | at +4.75 deg |
| --- | ---: | ---: | ---: | ---: |
| `meyer-green-2019-03-16_0`, outdoors | -1.25 deg | 0.113 m | 0.160 m | 0.559 m |
| `gates-ai-lab-2019-02-08_0`, indoors, crowded | -2.5 deg | 0.194 m | 0.270 m | 0.680 m |
| `clark-center-2019-02-28_0` | -1.5 deg | 0.154 m | 0.213 m | 0.488 m |

- This is DR-SPAAM's `pi / 120`.
  The sensor PDF says the labels take the upper Velodyne's orientation, which is +4.87 deg from the base: on the data that is the worst of the five candidates.
- The laser scan nearest a label frame is at most 33 ms away, median 17 ms: half a period, 5 cm of a person walking at 1.4 m/s.

### The extraction, checked against the scans

`utils/extract_jrdb.py` read all 27 bags in about three minutes.

- **Pairing**: 27,873 labelled frames kept of 27,947; the 74 dropped shared a scan with a nearer frame, 42 of them in `bytes-cafe-2019-02-07_0`, whose laser stops for 2.3 s and 0.7 s.
  Every kept frame is within 34 ms of its scan in val and test; in train, 30 frames lie up to 78 ms away.
- **Labels sit on the legs**: a seen label's centre is a median 0.078 m (test), 0.079 m (train) and 0.088 m (val) from the nearest return.
- **The odometry turns the right way**: carried one second forward by the wheels' odometry, a scan's returns land a median 0.065-0.103 m from the next scan's, against 0.33-0.41 m with no compensation and 0.24-0.34 m with the odometry mirrored; odometry beats no compensation on 78-95% of the 534 moving pairs.

### What the published numbers are scored on

- **DR-SPAAM trains on 17 of the 27 train recordings and scores on the other 10**; its `val` and `test` are the same 10.
- **A label counts only if the laser sees it**: more than five returns within 0.4 m of its centre.
  Unseen labels are dropped before matching, so they are never a miss, and a detection beside one is a false positive.
- **AP is the trapezoidal area under the precision-recall curve**, at association radii of 0.3 m and 0.5 m, over a Hungarian assignment inside the radius (their `precision_recall.py`, read 2026-11-14).

### What DR-SPAAM trains on, which is not what it scores

Read in their `dataset/jrdb_dataset.py` (`_get_regression_target`) and `model/dr_spaam_fn.py` on 2026-11-14:

- **Each beam belongs to its nearest label, seen or not.**
  It is a person within 0.4 m of that label if the laser sees it, background more than 0.8 m from every label, and **ignored** otherwise: in the 0.4-0.8 m ring around every person, and beside a person the laser does not see.
- **The ignored beams still regress**: every beam that is not background votes towards its nearest label ("supervise regression for both close and far neighbor points").
- So a glimpsed person is never taught as background, though it is scored as one.

## 2. The dataset's features

Measured on the extracted splits, 2026-11-14; a label "seen" is one the visibility rule keeps.

| | train, 14 recordings | val, 3 | test, 10 | FROG test | DROW test |
| --- | ---: | ---: | ---: | ---: | ---: |
| scans / minutes | 18,241 / 20.3 | 3,521 / 3.9 | 7,169 / 8.0 | -- | -- |
| scans labelled | 96.3% | 96.6% | 96.5% | 100% | 5.2% |
| rate | 14.99 Hz | 14.99 Hz | 14.99 Hz | 40.0 Hz | 12.7 Hz |
| labels within 25 m per labelled scan | 31.8 | 23.2 | 20.8 | -- | -- |
| **labels the laser sees per labelled scan** | **11.93** | **6.01** | **7.53** | 3.06 | 0.81 |
| share of labels within 25 m seen | 37.5% | 26.0% | 36.3% | -- | -- |
| seen, at 0-2 / 2-5 / 5-10 / 10-15 / 15-25 m | 75 / 68 / 31 / 7 / 1% | 91 / 61 / 17 / 2 / 0% | 85 / 72 / 30 / 7 / 1% | -- | -- |
| missing returns | 32.2% | 49.4% | 37.7% | -- | -- |
| median return within 10 m, p25 / p50 / p75 | 3.03 / 3.76 / 4.35 m | 2.23 / 2.66 / 4.03 m | 2.29 / 3.38 / 4.47 m | 2.66 / 3.72 / 5.15 m | 1.46 / 1.74 / 2.12 m |
| robot moving faster than 0.2 m/s | 17.7% of scans | 47.8% | 36.6% | -- | -- |
| distance driven | 176 m | 86 m | 126 m | -- | -- |
| seen labels within 2 deg of the 360 deg seam | 4,127 (2.0%) | 804 (3.9%) | 846 (1.6%) | -- | -- |
| track identities | 1,380 over DR-SPAAM's 17 | -- | 406 | none | none |

- **JRDB is a crowd, and most of it is hidden from a laser 0.30 m up**: a test scan carries 20.8 labels within 25 m and the laser sees 7.53 of them, still 2.5 times FROG's people per frame and 9 times DROW's.
  Seeing falls with range: three quarters or more under 2 m, a third at 5-10 m, almost nothing past 10 m.
- **Test sits on train in geometry**, as on FROG and unlike DROW: test's median nearby return is 3.38 m against train's 3.76 m.
  Val is more enclosed (2.66 m): two of its three recordings are a cafe and a meeting room.
- **The seam matters little**: 1.6% of test's seen labels lie within 2 deg of the point behind the robot where the scan's two ends meet.
- **`no_eval` marks only labels beyond 25 m**, so it changes nothing inside the laser's range.
- **Every label carries a track identity**, which neither FROG nor DROW has: JRDB is where the slots can be scored as a tracker.

## 3. The decisions, taken 2026-11-14

### 3.0 Where this departs from DR-SPAAM, and why

Everything in section 1's protocol is DR-SPAAM's: the merged scan, its grid, its rotation of the labels, its nearest-in-time pairing of a labelled frame with a scan, its visibility rule and its test recordings.
Three things are not, none of them a change of method:

- **Val**: DR-SPAAM chose its checkpoint on its test recordings; here three of its training recordings are held out instead (section 3.1).
- **No mirroring**: DR-SPAAM flips the y axis of scan and labels to reuse DROW's code; the flip changes nothing about where a label sits on a scan, and here it would also have to mirror the odometry the room frame reads, so the robot's own frame is kept.
- **Odometry**: DR-SPAAM uses none; the room frame needs it, and it is the wheels' own measurement interpolated to each scan.

**A fourth, found after the first run, and a change of method**: TAKHeLiPeD's JRDB stage 2 trains the beams beside a person the laser does not see as background, where DR-SPAAM's training ignores them, and the 0.4-0.8 m ring with them (section 1).
The trainer reads the seen labels only, so the unseen people's returns were negatives.
Section 5 bounds what it can have cost. A stage 2 trained with them ignored was **built on 2026-11-19 and queued** on the adopted JRDB stage 2. `step2 --ignore-unseen-m 0.8` ignores, rather than treats as background, any beam within 0.8 m of any label, seen or unseen, that is not a seen person's. This is the mask `train.py`'s `jrdb_targets` gives the cutout, checked beam for beam in `tests/test_jrdb_targets_trainer.py`.

### 3.1 The split

**Approved: DR-SPAAM's 10 as test, unchanged, and three of its 17 as val.**
The test set stays the one the published numbers use; val needs whole recordings, because a recording split in time puts the same people on both sides.

| val, proposed | frames | labels within 25 m per frame | median label distance | why |
| --- | ---: | ---: | ---: | --- |
| `memorial-court-2019-03-16_0` | 1,091 | 14.3 | 14.4 m | outdoors, sparse |
| `forbes-cafe-2019-01-22_0` | 1,448 | 36.0 | 8.6 m | a cafe, crowded |
| `svl-meeting-gates-2-2019-04-08_0` | 868 | 13.0 | 4.5 m | a meeting room; its sibling recording is in test |

- That is 3,407 frames, 16% of the 17, leaving 14 recordings and 17,620 frames to train on.
- **The deviation to state when quoting**: DR-SPAAM trained on all 17 and chose its checkpoint on test.
- The alternative is training on all 17 with no val at all, which takes away early stopping and the averaging window: not proposed.

### 3.2 Loading

**Decided: extract once, the way DR-SPAAM's `setup_jrdb_dataset.py` does, then load like DROW.**

- `utils/extract_jrdb.py`, run once, reads each bag's `scan_multi` and odometry and writes DROW's per-recording format under `JRDB-data/{train,val,test}/`: `<recording>.bag.csv` (scan id, time, 1,091 ranges), `.bag.odom2` (odometry at each scan's time) and `.bag.wp` (every label within 25 m, rotated into the laser's frame, as range and bearing, on the scan nearest in time).
- `JRDB_Dataset` keeps its interface and gets the measured geometry; **the visibility rule lives in the loader**, so changing it never means reading 46 GB of bags again.
- DROW's format means `train.py` and `evaluate.py` can score DROW3 and DR-SPAAM on JRDB as well, from the same files.
- `rosbags` 0.11.9 is needed by the extraction script only, not by the library; it is declared in `requirements.txt`.
- **The beam grid is DR-SPAAM's `linspace(-pi, pi, 1091)`**; the recorded one runs from -179.909 to +179.909 deg, at most 0.09 deg away.
- **Odometry: the wheels'**, the robot's own measurement, as DROW's is.

### 3.3 Parameters

| parameter | FROG, frozen | JRDB, proposed | basis |
| --- | --- | --- | --- |
| beams / field of view / spacing | 720 / 180 deg / 0.25 deg | 1,091 / 359.8 deg / 0.33 deg | measured, `scan_multi` |
| rate | 40.0 Hz | 15.0 Hz | measured |
| range limit | 10 m | **25 m** | the driver's own limit; a missing return reads 26.0 m |
| ground truth | every label | **a label the laser sees**: more than five returns within 0.4 m | DR-SPAAM's protocol, so the numbers compare |
| label radius | 0.6 m | **0.4 m** | the visibility radius; FROG's 0.6 m was a wheelchair's, and in a crowd a 0.6 m disk covers a neighbour |
| beam-target width, NMS radius | 0.3 m, 0.5 m | the same | -- |
| sectors | 90 | 137 | 1,091 beams in sectors of 8, padded |
| stage 2 | scan-wide norm, kernel 7, binary head | the same | the owner: the old, basic architecture first |
| slots, width, heads, recurrence | 256, 64, 4, minGRU | the same | about 20-30 labels per frame within 25 m, fewer seen by the laser |
| recall width, gate, fade | 0.6 m, 0.6 m, 10 s | the same | recordings run 30-120 s |
| chunk | 10 s, 399 frames | 10 s, 150 frames | the rate |
| frame | room | room | odometry present |

- **Stage 2 is the frozen FROG architecture.** The per-beam norm, the kernel and the head, which DROW needed, train on JRDB only after DROW is done (owner, 2026-11-14).
- **A known gap, not proposed for this run**: the scan wraps around, and stage 2 pads its two ends as edges.
  Beam 0 and beam 1,090 are neighbours directly behind the robot, so a person standing there is split; the first run measures how many labels sit within 2 deg of the seam before anything is changed.

### 3.4 The run

- One seed, `utils/queue_jrdb.py`: stage 2, its val-best checkpoint as the candidate source, then stage 3 on those candidates.
  No weight average: the averaging menu's windows are placed for FROG's early peak, and DROW's runs peaked well after them (`docs/DROW.temp.md`); the periodic checkpoints are kept, so an average can be taken afterwards.
- Scored on DR-SPAAM's 10 test recordings, person AP at 0.5 m, and at 0.3 m beside it for DR-SPAAM's other column.
- CPU ms/frame at 1,091 beams beside the AP, on the matched latency protocol.

## 4. Results

One seed, `utils/queue_jrdb.py`, 2026-11-14: stage 2 in 17 minutes, stage 3 in 39.
Test is DR-SPAAM's 10 recordings, every labelled frame, 6,915 frames and 52,049 seen people.

| | val AP | **test AP at 0.5 m** | test AP at 0.3 m | precision / recall at 0.3 | false positives per frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| stage 2 alone, val-best checkpoint (epoch 3.99) | 51.35% | **59.7%** | 54.7% | 24% / 95% | 22.8 |
| the whole detector, with the memory | 55.39% (its candidates 55.55%) | **59.3%** | 54.3% | 24% / 95% | 22.1 |

| CPU, 4 threads, median (p99), matched and interleaved, three rounds | stage 2 | decoding | memory | total |
| --- | ---: | ---: | ---: | ---: |
| JRDB, 900 consecutive scans | 10.1 ms | 4.2 ms | 6.1 ms | **20.2 ms** (23.0) |
| FROG's frozen detector, 2,000 consecutive scans | 8.4 ms | 1.4 ms | 6.0 ms | 15.8 ms (18.5) |

- **About 60%: the middle of the asked range, and about 25 pp under the published JRDB figures** (DR-SPAAM 84.9%, DROW3 82.9%, Li2Former 81.4%).
  That gap is not yet a measurement: the published figures are a README's, with split and class unverified, and no cutout detector has been retrained on these files, which is the comparison that counted on DROW.
  **Li2Former's 81.4% is a different input** (checked against its paper, 2026-11-26): a 10 cm knee-height slice of JRDB's 3D point cloud, with labels under four points ignored, not the 2D lasers read here, so it is not a JRDB number this run can be set against.
- **The memory adds nothing here** (-0.37 pp), where it added 3.5 pp on FROG and 22.6 on DROW.
  Its val AP peaked in the first epoch and never passed the candidates'; early stopping ended it at epoch 9.
  **Corrected 2026-11-21**: that was the stopping rule. Seeds 1 and 2 trained past JRDB's val (best epochs 33 and 52) and lift their candidates by +8.12 and +11.78 pp, to 64.86 and 69.88% (`CHANGELOG.md`).
- **Precision is the problem, not recall**: at 0.3 the candidates find 95% of the seen people with 22.8 false positives per frame.
  A candidate on a person the visibility rule drops counts as a false positive, as in DR-SPAAM's evaluation; section 5 measures how many of the 22.8 are that: 1.8.
- **Val reads lower than test** (51-55% against 59-60%) and moved by up to 9 pp between evaluations: val is the most enclosed split, and three recordings.
- **Real time with room to spare**: 20.2 ms per scan against a 66.7 ms period; JRDB costs 4.4 ms more than FROG, mostly decoding the crowd's candidates.

## 5. The visibility rule, measured

`utils/jrdb_visibility.py`, 2026-11-14: the seed-0 detections on DR-SPAAM's 10 test recordings, 6,915 frames, scored three ways -- DR-SPAAM's protocol, with a detection on an unseen label counted neither way, and with every label within 25 m as ground truth -- and each false positive at an operating point put in one place.
DR-SPAAM's column reproduces every test AP in section 4 to the digit, so the frames and labels are the scorer's own.

| test AP at 0.5 m (at 0.3 m) | DR-SPAAM's protocol | unseen labels ignored | every label within 25 m |
| --- | ---: | ---: | ---: |
| stage 2 alone | 59.78% (54.79%) | 60.74% (55.39%) | 28.77% (24.97%) |
| the memory's candidates | 59.71% (54.72%) | 60.66% (55.31%) | 28.29% (24.58%) |
| **the whole detector** | **59.34%** (54.33%) | **60.27%** (54.92%) | **28.14%** (24.43%) |

| per frame, the whole detector | at threshold 0.3 | at its peak F1 (threshold 0.92) |
| --- | ---: | ---: |
| true positives, of 7.53 seen people | 7.14 | 4.85 |
| **false positives** | **22.12** | **3.80** |
| on an unseen label with 1-5 returns ("glimpsed") | 1.73 | 0.17 |
| on an unseen label with no return | 0.08 | 0.01 |
| within 1 m of a person, not their match | 4.65 | 1.02 |
| **on no label within 1 m** | **15.67** | **2.61** |
| of those, under 5 m / 5-10 m / past 10 m | 9.34 / 5.37 / 0.96 | 2.24 / 0.36 / 0.01 |

- **The visibility rule is not where the false positives are**: 1.8 of the 22.1 per frame at 0.3 sit on an unseen person, 0.17 of the 3.8 at peak F1.
  Ignoring them lifts AP by 0.93 pp at 0.5 m and 0.59 pp at 0.3 m: a bound on what the protocol costs, and on what training with the unseen people ignored, DR-SPAAM's way, could buy through that channel.
- **Seven in ten are on no one**, mostly near: at peak F1, 2.24 of the 2.61 are within 5 m.
  What they sit on is not yet looked at -- furniture, bags, the robot's own surroundings, or people JRDB did not label.
  Queued in `TODO.md` (owner, 2026-11-14): each one checked against JRDB's 2D person boxes on the stitched panorama and the Velodyne height at its position, then a rendered sample read by eye; the panorama, the cameras and both Velodynes are already in the bags.
- **DROW's levers are queued for JRDB too** (owner, 2026-11-14): the per-beam norm at kernel 5, the averaging rule, DR-SPAAM's training targets and the whole detector on the winner, two seeds each, after DROW is done and the cutout has reported.
- **A tenth to a quarter are beside a person**: a duplicate or a displaced vote, 4.65 per frame at 0.3 and 1.02 at peak F1.
- **The memory removes 0.6 per frame at 0.3 and none at peak F1**, the same null as its AP; the visibility rule does not explain it, since it treats the candidates and the memory's output alike.
- **The unseen people are mostly not glimpsed**: of 13.2 unseen labels within 25 m per frame, 5.12 have one to five returns and 8.12 none; a detection lands on 35% of the glimpsed ones at 0.3 and 3% at peak F1.
- **Against every label the AP halves**, to 28%: a JRDB AP says how well the people a 2D laser can see are found, which at 0.30 m in a crowd is 36% of the people within 25 m.

**Found while counting, and fixed the same day**: the loader counted the 26.0 m missing-return markers as returns, so 25 test labels past 25 m (to 26.12 m) passed the visibility rule.
The TAKHeLiPeD trainer's rated-range filter had dropped them already -- its 52,049 seen people are unchanged, and so is every number in section 4 -- but `evaluate.py` would have kept them for the cutout, and its training would have taught the markers beside them as people.
The rule now counts real returns only, and the cutout was restarted with it 15 minutes in, before its first batch had run.

## 6. The cutout reference

**Paused, 2026-11-14 16:03, after four of 40 epochs and with no result** (owner, 2026-11-16: JRDB waits until DROW is done).
It ran as `utils/queue_jrdb_cutout.py`, Task Scheduler task `lidar_jrdb_cutout`, from 12:35, restarted once before its first batch for the loader fix in section 5.
Then test and train are scored by `evaluate.py`, and test again by `utils/jrdb_visibility.py`.

| epoch | train loss | val loss |
| ---: | ---: | ---: |
| 1 | 0.372 | 0.456 |
| 2 | 0.271 | 0.425 |
| 3 | 0.243 | 0.444 |
| 4 | 0.229 | 0.477 |

- **What was learnt from the partial run**: an epoch takes 34-42 minutes, not the 20 the DROW run's rate predicted, so the 40 epochs take about a day rather than 13 hours; the first batch spends about 20 minutes in ROCm's kernel tuning for the new batch shape.
  Val loss falls for two epochs and rises for two while the rate is still held at 1e-3; DR-SPAAM scores the last weights, and on DROW the same recipe's val loss stayed flat to epoch 40.
- **Nothing of it survived the stop**: `train.py` saved nothing before its last epoch, so the four epochs are lost.
  `--resumable` now writes the run's whole state after every epoch -- weights, optimiser, schedule, history and random state -- and the queue passes it, so the next run can stop and continue and loses only the epoch in progress.
- **To continue**: `schtasks /run /tn lidar_jrdb_cutout` (the task is kept, `memory/commands.md`).

On DROW the comparison that counted was a cutout retrained here on the same frames and scored by the same code; this is that comparison on JRDB.

| | DR-SPAAM's DROW recipe, retrained here on DROW | **DR-SPAAM's JRDB recipe, here** | basis |
| --- | --- | --- | --- |
| network | DROW3, `T=1`, one person logit | the same | their `base_drow_jrdb_cfg.yaml` |
| cutout | 1.0 m wide, 0.5 m deep, 56 points | the same | the same file |
| targets | person within 0.35 m, everything else background | **person within 0.4 m of a seen label, background beyond 0.8 m of every label, ignored between and beside an unseen label; every non-background beam regresses** | their `jrdb_dataset.py` |
| loss | plain BCE, Euclidean vote loss | the same | -- |
| optimiser | Adam with AMSGrad, batch 8, no weight decay, dropout 0.5 | the same | -- |
| schedule | 1e-3 decaying to 1e-6 over 40 epochs | **1e-3 held to epoch 10**, then the same decay to 1e-6 at epoch 40 | their `epoch0: 10` |
| weights scored | the last | the last | -- |
| training recordings | DROW's train | **the same 14 as TAKHeLiPeD's run**, not DR-SPAAM's 17 | so both read the same frames |

- **What is new in the code**: `train.py`'s `jrdb_targets` gives any cutout trained on `--dataset jrdb` these targets, `compute_loss` leaves a negative label out of classification and keeps its vote, and `--lr-decay-from-epoch` is their `epoch0`; DROW and FROG train exactly as before, since none of their labels is negative.
- **Not cached**: JRDB's train cutouts would hold 4.3 GB; rebuilt every epoch they cost 1.1 ms a frame, about 20 s an epoch, and nothing is augmented, so the inputs are the same.
- **Its CPU time is not measured yet**: `utils/cpu_latency.py` times FROG scans only, and the host is training.
  An estimate, to be replaced: DROW3's network took 317 ms for 3,600 cutouts a FROG scan, about 88 us each, so 1,091 would take about 96 ms if the cost scales with the count -- over JRDB's 66.7 ms period.
