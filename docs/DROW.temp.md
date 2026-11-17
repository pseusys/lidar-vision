# DROW: the dataset, our detector on it, and what is still being tested

**Temporary doc** (`memory/dos-and-donts.md`), opened 2026-11-14.
It refines the DROW line: why TAKHeLiPeD's stage 2 trails the cutout detectors on DROW, which architecture changes close how much of it, and under what conditions those changes should be used.
**It ends at the owner's call between a new default and a drop-in**, made after JRDB is read as a third dataset: the conditions go to their own page in `docs/`, the architecture to `docs/ARCHITECTURE.md`, the record is already in `CHANGELOG.md`.
Every number here is in `CHANGELOG.md`; person AP at DROW's own label radii on official DROW test unless a row says otherwise.

## 1. The dataset

### Sensor and annotation, against FROG

| | DROW | FROG | JRDB |
| --- | --- | --- | --- |
| venue | a care facility, one site | a science museum, one site | a university campus, indoor and outdoor |
| beams / field of view / spacing | 450 / 225 deg / 0.5 deg | 720 / 180 deg / 0.25 deg | two lasers of 541 / 270 deg, merged to 1,091 / 360 deg by DR-SPAAM's code -- to check against the files |
| rate | 12.7 Hz | 40.0 Hz | to measure |
| range limit, missing return | 29.99 m, a missing return reads 29.96-29.99 m | 10 m used, a missing return reads `+inf` or 61.0 m | to measure |
| annotated scans | 5.2%, in bursts of 20 at every 5th scan, 7.5 s long, 24 s apart | every scan | to measure |
| people per annotated frame | 0.81 test, 1.35 train | 3.06 test | to measure |
| classes | person, wheelchair, walker | person | person |
| annotated frames, train / val / test | 17,665 / 3,919 / 2,428 | 106,400 / 122,405 / 50,088 | only the train split carries 2D laser |

- **DROW has six times fewer annotated training frames than FROG** (17,665 against 106,400) and, at 1.35 people per frame against about 3.9, roughly seventeen times fewer labelled people; its supervision is also clumped: a 10 s chunk holds 20 annotated frames at best and about 6 on average, against FROG's 400.
- **The 24 s gap between annotation bursts is longer than the object memory's 10 s fade**, so on DROW no gradient crosses from one burst to the next: every stage-3 rollout is effectively an isolated 7.5 s window.

### Classes and labels

| annotated objects | person | wheelchair | walker | not a person |
| --- | ---: | ---: | ---: | ---: |
| train | 23,910 | 14,455 | 2,047 | 40.8% |
| val | 3,102 | 5,678 | 219 | 65.5% |
| test | 1,976 | 1,970 | 581 | **56.4%** |

- **On test there are as many wheelchairs as people.** A binary head trains every wheelchair and walker as background, though at knee height both return a person-like shape.
- **The label radii are DROW's own**: 0.35 m for a person, 0.6 m for a wheelchair, 0.4 m for a walker.
  A 0.6 m person disk would reach into another class's annotation on 12-18% of its beams; at 0.35 m it is 1-3%.
- **42% of test's annotated scans hold no person**: they were annotated for a wheelchair or a walker, or for nothing.
  FROG's `official` test holds populated scans only, so a DROW pooled AP charges confidence on empty scans and a FROG one does not; that is worth 2-3 pp of our stage 2's deficit to the cutout.
- **Val is essentially one recording** (71% of its people), so every stopping rule and checkpoint choice on DROW val reads that recording.

### Two partitions: `official` and `geometry-balanced`

"Enclosed" is a scan whose median return within 10 m is under 2.08 m, official train's 10th percentile.

| partition | train | val | test |
| --- | --- | --- | --- |
| `official`, as published | 17,665 scans, 9.9% enclosed | 3,919, 54.2% | 2,428, 72.3% |
| `geometry-balanced`, ours | 17,916, 22.8% | 3,759, 25.4% | 2,337, 25.2% |

| median return within 10 m, p25 / p50 / p75 | train | test |
| --- | --- | --- |
| DROW `official` | 3.25 / 4.33 / 5.21 m | 1.46 / 1.74 / 2.12 m |
| FROG `official` | 2.64 / 3.61 / 4.90 m | 2.66 / 3.72 / 5.15 m |

- **DROW's official test is enclosed and its train is open**: 98% of test scans fall under train's 25th percentile.
  FROG's test sits on its train.
- **`geometry-balanced` moves whole recordings** (6,418 annotated scans) so every split is about a quarter enclosed; no recording's segments cross a split, and the official composition is kept -- the staged, lunch and turning recordings stay in train, val and test hold driving runs only.
- **Geometry is one part of the official shift, not all of it.** On `geometry-balanced` the old stage 2's train / test ratio falls from 2.63 to 1.76, not to the 1.4 written down before that run; train holds a third stationary-robot frames where every test recording is a driving run over 52-69 m.
- **FROG has its own `balanced`** (whole recordings, every split 19-21% person-free), built for a different question: the published baselines' authors trained on two of FROG's recordings, and `balanced`'s test holds out both.

## 2. The reference on DROW: the cutout detectors

| | `official` test | `geometry-balanced` test | train / test | CPU ms/frame |
| --- | ---: | ---: | ---: | ---: |
| DROW3 at `T=1`, retrained here on DR-SPAAM's recipe | **63.20%** | **53.75%** | 1.05 / 1.27 | not timed at `T=1` |
| DROW3, its published weights, scored here | 66.48% | -- | -- | 320.93 |
| DR-SPAAM, its published weights, scored here: streaming / windowed `T=5` | 69.08% / 67.84% | -- | -- | 1,195.88 |
| Li2Former, its authors' network trained here | 48.1%, against their 76.4%: the reproduction did not land | -- | -- | not timed |
| LFE-Peaks / LFE-PPN | never trained on DROW | -- | -- | 1.14 / 2.06 |
| DR-SPAAM's own `T=1` figure for the same model | 66.6% | -- | -- | -- |
| published: DROW3 / DR-SPAAM / Li2Former | 71.7% / 70.3% / 76.4% | -- | -- | -- |

CPU is the one protocol of `memory/performance-log.md`: four threads, batch 1, 2,000 consecutive FROG test scans (720 beams), so a cutout detector pays for 720 cutouts per scan and step where DROW's 450 beams would cost it less; DROW3 is timed at `T=5` and DR-SPAAM at the `T=10` of its released config.
Our whole detector on the same protocol: 19.00 ms frozen against 20.04 ms with the per-beam stage 2, in one interleaved sweep.

Our retrained cutout is the comparison that counts: same frames, same scorer, same protocol.
It transfers from DROW's training recordings to its test ones almost without loss, where our stage 2 did not.
The published weights scored here are the next best thing -- same frames and scorer, but trained elsewhere -- and they are the only in-house reading of the temporal cutout detectors on DROW: **no DR-SPAAM and no LFE has been retrained on DROW here.**

## 3. Our stage 2 on DROW: from 29% to 43%

Stage 2 alone, its val-best checkpoint, through its own decoder:

| configuration | seeds | test AP | over the cutout | train / test |
| --- | ---: | ---: | ---: | ---: |
| scan-wide norm, kernel 7, binary head -- the frozen FROG architecture | 5 | 28.92% | 0.46 | 2.40, two of the seeds |
| the levers tried on that network (capacity, dropout, context dropout, a local cutout-like branch, scan-normalised input, ...) | 1-2 each | 27.9-30.2% | -- | -- |
| ConvNeXt's per-beam norm, kernel 7 | 2 | 37.95% | 0.60 | -- |
| **per-beam norm, kernel 5** | 5 | **40.05%**, sd 2.16 pp | 0.63 | 1.81 |
| **per-beam norm, kernel 5, softmax head over person / wheelchair / walker** | 5 | **42.77%**, sd 3.45 pp | **0.68** | 1.70 |
| per-beam norm, kernel 5, binary head, on `geometry-balanced` | 2 | 48.60% | **0.90** of the cutout's 53.75% there | 1.45 |
| per-beam norm, kernel 5, softmax head, on `geometry-balanced` | 2 | 50.19% | **0.93** | 1.52 |

The first two rows read 41.79% and 46.40% at two seeds; seeds 0-1 turned out to be the high pair of five, with the same code and flags as seeds 2-4.
| scan-wide norm on `geometry-balanced` | 2 | 41.89% | 0.78 | 1.76 |

**What each step changed, and why.**

- **The norm** (`docs/STAGE2_NORMALISATION.md`): the frozen network normalises every block over the whole scan, so each beam's score depends on the scene's statistics, and its receptive field is the whole scan whatever the kernels.
  DROW's test scenes are not its training scenes, so the score level shifts between scans and pooled AP falls even where each scan's own ranking is fine.
  ConvNeXt's per-beam normalisation removes the coupling: +9 pp at kernel 7.
- **The kernel**: under the per-beam norm the field becomes the kernels' own, 256 beams at kernel 7; kernel 5 (180 beams) adds 3.8 pp, smaller fields add nothing further.
- **The head**: a softmax over DROW's three classes teaches wheelchairs and walkers as themselves rather than as background.
  +2.7 pp at five seeds, about 1.5 standard errors, and +1.6 pp on `geometry-balanced` at two; on both partitions mostly in enclosed scans (section 4).
  The two-seed reading had it at +4.6 pp, all in scans with a look-alike.
  It needed a scoring fix first: until 2026-11-13 a softmax head's person score was its raw column logit, which softmax leaves free by a per-beam constant.
- **The partition**: on `geometry-balanced` the per-beam network reaches 0.90 of the cutout, against 0.66 on official; about three quarters of the remaining official gap is the train / test geometric asymmetry, about a quarter the architecture's own.

## 4. Where the gap is, part by part

Official test, mean over five seeds, AP and its share of the cutout's; per-beam norm at kernel 5:

| part | people | cutout | binary head | softmax head |
| --- | ---: | ---: | ---: | ---: |
| a look-alike in the scan, none within 1 m of a person | 329 | 39.76% | 20.41% (0.51) | 21.30% (0.54) |
| a look-alike within 1 m of a person | 1,422 | 72.29% | 48.39% (0.67) | 51.06% (0.71) |
| no look-alike | 225 | 69.43% | 57.24% (0.82) | 58.08% (0.84) |
| enclosed scans (median return under 2.08 m) | 1,347 | 68.27% | 44.42% (0.65) | 49.90% (0.73) |
| open scans | 629 | 54.74% | 33.47% (0.61) | 31.52% (0.58) |
| one person in the scan | 1,036 | 74.11% | 45.44% (0.61) | 47.31% (0.64) |
| 2-3 people | 673 | 68.73% | 56.60% (0.82) | 59.83% (0.87) |
| 4 or more | 267 | 76.18% | 69.89% (0.92) | 65.50% (0.86) |
| person under 2 m | 656 | 67.35% | 63.43% (0.94) | 65.23% (0.97) |
| 2-3 m | 441 | 64.08% | 38.66% (0.60) | 37.10% (0.58) |
| 3-5 m | 347 | 56.59% | 28.45% (0.50) | 27.31% (0.48) |
| 5-10 m | 373 | 36.14% | 13.06% (0.36) | 10.26% (0.28) |
| 10-30 m | 159 | 19.58% | 7.18% (0.37) | 6.94% (0.35) |

**What is left is range.** Under 2 m the new stage 2 nearly matches the cutout; past 3 m it reaches half of it or less, whichever head it has.
On DROW's training recordings the old stage 2 found people past 10 m far better than the cutout does (60.5% against 35.0%), so the far evidence it uses is learnt from those recordings and does not carry to the test ones.

## 5. Weight averaging, and a broken footing under every DROW whole-detector number

Stage 2's recipe averages its periodic checkpoints over a window chosen on val, from six windows that all end by epoch 2.25 -- placed for FROG's scan-norm stage 2, which peaks at 1.25-2.75.
DROW runs peak at epochs 5.5-10.5.

| DROW test AP, stage 2 | val-best checkpoint | averaged, standard windows | averaged, windows centred on the run's peak |
| --- | ---: | ---: | ---: |
| scan-wide norm (2 seeds) | 29.02% | 27.03% | 29.35% |
| per-beam norm, kernel 5 (seeds 0-1) | **41.79%** | 33.89% | 38.87% |

- **The standard menu costs the new DROW stage 2 7.9 pp**; centred on the peak it costs 2.9, and on one seed no window beats the unaveraged checkpoint even on val.
- **Every DROW stage-3 run on file was trained on such an average**, the whole detector's 46.0% included: its stage 2 is the mean of epochs 1.00-2.00 of a run that peaked at 5.49.
- **For the next DROW stage-3 runs (approved 2026-11-16, queued)**: val chooses among the val-best checkpoint, the standard windows and the peak-centred ones, so a window is used only where it beats the unaveraged checkpoint (`average_checkpoints.py --val-chosen`).

## 6. The whole detector on DROW

Stage 3 at the frozen recipe on each stage 2's val-chosen weights, seeds 0-1, every annotated test frame (2026-11-17):

| stage 2 under the memory | candidates | whole detector | the memory's lift |
| --- | ---: | ---: | ---: |
| scan-wide norm, binary head (the frozen architecture) | 29.84% | **43.82%** | +13.98 pp |
| per-beam norm, kernel 5, binary head | 40.74% | **54.77%** | +14.03 pp |
| per-beam norm, kernel 5, softmax head | 46.40% | **62.35%** | +15.95 pp |
| FROG, frozen, three seeds, for scale | 82.80% | 86.29% | +3.49 pp |

- **The new stage 2's gain carries through the memory whole**: +10.95 pp to the whole detector for +10.90 to the candidates, and +18.53 for +16.56 with the softmax head, which is the prediction the runs were set (the whole-detector gain at least the candidates').
- **Against DROW's temporal reference**, DR-SPAAM's published weights scored here at 69.08%, the softmax arm is 6.7 pp behind at about a sixtieth of the CPU cost; against the cutout retrained here at `T=1`, 63.20%, it is level.
- **Seeds 0-1 are the high pair of five for both per-beam stage 2s**, so these are same-seed comparisons, not the detector's level.
- The earlier figure, 46.0% at one seed (2026-11-05), stood on the old stage 2 at 0.6 m labels averaged well before its peak, and is superseded by the control row.

## 7. The DROW architecture as it stands

| part | frozen FROG detector | on DROW now | measured end to end on DROW |
| --- | --- | --- | --- |
| block normalisation | scan-wide, `GroupNorm(1, C)` | per beam, ConvNeXt's (`--norm position`) | yes, seeds 0-1: whole detector 43.82 -> 54.77% |
| depthwise kernel | 7 | 5 | yes, with the norm above |
| head | binary | softmax over person / wheelchair / walker | yes, seeds 0-1: 54.77 -> 62.35% |
| label radii | 0.6 m | 0.35 / 0.6 / 0.4 m per class | yes, every run since 2026-11-16 |
| range limit | 10 m | 29.99 m | yes |
| weight averaging | the standard menu | val chooses, unaveraged allowed (approved 2026-11-16) | yes, every run since 2026-11-16 |
| stage 3 | minGRU memory, 10 s chunks, no exchange, no learned match, no coasting | the same recipe | yes, on all three stage 2s |

## 8. DROW against FROG: what each change does on each

| change | DROW, stage 2 | DROW, whole detector | FROG, stage 2 | FROG, whole detector |
| --- | ---: | ---: | ---: | ---: |
| per-beam norm, kernel 5, in place of the scan-wide norm | **+11.1 pp** (five seeds each; +12.8 at two) | **+10.95 pp** (43.82 -> 54.77%, seeds 0-1) | -1.5 pp | **-1.78 pp** (86.29 -> 84.51%), +1.04 ms on the CPU |
| averaging centred on the run's peak, in place of the standard menu | +5.0 pp (on a stage 2 averaged anyway) | not measured apart | +0.78 pp for the per-beam norm, none for the frozen | **+1.10 pp** for the per-beam norm at seed 0 (84.36 -> 85.46%), leaving it 0.65 pp under the frozen seed 0 |
| softmax head over three classes | +2.7 pp (five seeds), +1.6 pp on `geometry-balanced` | **+7.58 pp** (54.77 -> 62.35%, seeds 0-1) | not applicable: one class | -- |
| `geometry-balanced` in place of `official` | ours 0.66 -> 0.90 of the cutout | not measured | -- | -- |

### What each partition looks like before any model is trained (2026-11-16)

| | DROW `official` | DROW `geometry-balanced` | FROG `official` | FROG `balanced` |
| --- | ---: | ---: | ---: | ---: |
| test scans under train's 10th / 25th percentile of median return | 72.3 / 98.3% | 10.1 / 30.0% | 8.7 / 24.4% | 10.6 / 26.5% |
| people per annotated frame, test | 0.81 | 1.27 | 3.07 | 2.59 |
| test frames with nobody | 42.3% | 36.8% | 0.0% | 19.1% |
| test frames with a wheelchair or walker | 87.6% | 72.3% | -- | -- |
| beams across a 0.5 m person at test's median range | 21.6 | 14.2 | 24.1 | 25.9 |
| scans annotated / training frames | 5.0% / 17,665 | 5.1% / 17,916 | 100% / 106,400 | 100% / 133,367 |
| **per-beam norm against the scan-wide one, stage 2** | **+11.1 pp** | **+6.7 pp** | **-1.5 pp** | not measured |

**The geometry shift does not say where the per-beam norm wins.**
On `geometry-balanced` DROW the shift is FROG's (10.1% of test under train's 10th percentile, against 8.7-10.6%), and the per-beam norm still gains 6.7 pp.
What does separate both DROW partitions from both FROG ones: look-alikes in most frames, a twentieth of the annotation and a sixth of the training frames, a third of the crowding, and fewer beams across a person.
Each has a cheap lever on a dataset already measured -- FROG subsampled to DROW's volume, FROG at 0.5 deg, the norm's gain under the softmax head -- and JRDB, crowded and without look-alikes, is the third dataset.
Two datasets fix a direction, not a threshold; this is what the planned comparison of dataset properties has to settle.

## 9. Open, and being tested

- **Queued (2026-11-16)**: five seeds of both heads; the softmax head on `geometry-balanced`; the whole detector on DROW for both norms on the binary head and for the softmax head, on `--val-chosen` averages; FROG's per-beam whole detector on the same kind of averages, since the end-to-end FROG run's 84.51% stood on badly placed ones and FROG's cost may be nearer 1 pp than 1.78.
- **Design docs first**: a receptive field sized in metres, and geometry augmentation.
- **Range**: past 3 m the new stage 2 is at half the cutout or less, and no change tried has moved it.
- **The condition**: which measured property of a dataset says the per-beam norm should be used, and at what threshold -- the question the drop-in page has to answer, after JRDB.
