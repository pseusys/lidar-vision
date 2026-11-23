# Geometry augmentation: enclosing open training scans, a design for stage 2

**Temporary doc** (`memory/dos-and-donts.md`), opened 2026-11-16.
It refines one proposal: train stage 2 on open scans that have been enclosed by synthetic walls, so DROW's enclosed test scenes are not outside what it has seen.
**Status: approved 2026-11-17 as a phase-1 screen; built and checked on the real files 2026-11-18, four one-seed arms queued (`utils/queue_phase1.py`).**
It ends at that decision: approved and measured, the augmentation goes to `docs/ARCHITECTURE.md`'s training recipe, its condition to the A2 conditions page, and the result to `CHANGELOG.md`; rejected, to `memory/rejected-ideas.md`.
Every number here is in `CHANGELOG.md`; person AP at DROW's own radii, stage 2 alone, unless a row says otherwise.

## 1. Why: official DROW is the one partition whose test is more enclosed than its train

| | DROW `official` | DROW `geometry-balanced` | FROG `official` | FROG `balanced` |
| --- | ---: | ---: | ---: | ---: |
| median return, train / test | 4.33 / 1.74 m | 4.17 / 3.00 m | 3.61 / 3.72 m | 3.59 / 3.53 m |
| test scans under train's 10th percentile of median return | **72.3%** | 10.1% | 8.7% | 10.6% |

- **On the comparison where the asymmetry is removed, most of the gap goes with it**: the per-beam stage 2 reaches 0.90 of the cutout on `geometry-balanced` (two seeds) against 0.63 on official DROW (five seeds), so about three quarters of what is left on official DROW goes with the train / test asymmetry and about a quarter is the architecture's own.
- **Where it sits on official DROW** (five seeds, binary head): enclosed scans 44.42% against the cutout's 68.27% (0.65), with 1,347 of the test's 1,976 people; open scans 33.47% against 54.74%.
- **The direction is the one an augmentation can produce.**
  An open scan can be enclosed by putting walls in front of its far returns.
  An enclosed scan cannot be opened, since nothing behind its walls was recorded.
  Official DROW needs exactly the first: training open, testing enclosed.
- **The statistic that failed as the per-beam norm's key is this lever's natural key.**
  The share of scans under train's 10th percentile did not say where the norm wins (it gains 6.7 pp on `geometry-balanced`, whose shift is FROG's).
  It is, though, exactly the quantity this augmentation exists to change, so if the augmentation helps, that share is its drop-in condition, measurable from unlabelled scans before deployment.

**What earlier levers did, and why this one differs.**

| lever | what it did to a training scan | result | why this design is different |
| --- | --- | --- | --- |
| context dropout | beams outside a random window read as *no return* | 26.0% against 29.0%, old norm | it made scenes *more* open, the wrong direction, and out of distribution: no real scan has a blank arc |
| rescaling ranges | -- (not run) | -- | rescales the people too |
| more training places | half the places to all | flat, 31.3% against 29.0% | more of the same geometry, not a different one |

## 2. The design: a synthetic room clamped over the scan

- **With probability `p`, a training scan is enclosed by a rectangle around the sensor**: a random orientation, half-extents drawn from 1-4 m (a long, narrow draw is a corridor), and every beam's range becomes `min(r, d(theta))`, the nearer of its own return and the rectangle's wall along its bearing.
  Beams nearer than the wall are untouched: people, furniture, and real walls already near; beams past it, no-return beams included, now return off a wall.
- **Every labelled object stays in view, by construction.**
  The rectangle's sides are pushed out, each only as far as it must, until every annotated person, wheelchair and walker -- and every beam within 0.6 m of one -- lies a margin inside it, the margin drawn from 0.2-1.0 m so the person-in-front-of-a-wall case of the enclosed test is trained.
  Each side moves on its own, so a person far down one axis lengthens the room rather than widening it; the first version grew the whole room about the sensor, and a single far label then inflated it in every direction (section 3).
  No label is removed and no label moves; the targets are built afterwards from the new scan, as they are after `--mirror`.
- **The walls carry 1 cm of range noise**, a fixed figure in metres rather than a DROW constant, so the augmentation is the same on every dataset.
- **Stage 2 only.**
  Stage 3 trains on candidate caches built from the recorded scans, and stage 2 is where the gap is.
- **Where it enters**: `step2 --enclose P`, in the per-batch transform beside `--mirror` and `--context-dropout` (`keep_window`'s place), on numpy scans; off by default and bit-identical when off.
- **The parameters are fixed before any run** (`p` = 0.5, the ranges above), not tuned: DROW's val is a single recording and unrepresentative, and the test cannot be used to choose them.

**An alternative to compare it against, not to run first: transplanting real backgrounds.**
`min(r, r_donor)`, where the donor is a person-free, object-free *enclosed* training scan, gives real walls, doors and clutter in place of a rectangle.
It is limited by how many donors DROW's training split holds, which is not yet counted: the count needs DROW loaded, and loading it beside the running queue took the host out of memory on 2026-11-16, so it waits for the queue.
Synthetic rooms come first because they need no donors and carry to any dataset.

## 3. Checks on the real files before any training

The evidence rule (`memory/dos-and-donts.md`) applies: a synthetic unit test is not enough for a data transform.

1. **No labelled object's beams change**, counted over the whole augmented training split: the number must be zero.
2. **The asymmetry moves**: with the training split augmented at `p` = 0.5, the share of official test scans under the augmented train's 10th percentile of median return, from 72.3% now; if it does not approach the other partitions' 9-11%, the rooms are the wrong size and the design is revised before a run.
3. **A picture**: a handful of augmented training scans beside enclosed test scans, for the owner to look at.

**Done 2026-11-18** (`utils/enclose_check.py`, official DROW):

| check | result |
| --- | --- |
| labels and beams read in one convention: labelled objects with a beam endpoint within 0.6 m | 99.2% of 40,408 |
| beams on a labelled object whose range changed, every training scan enclosed | **0** of 834,599 |
| official test under the training split's 10th percentile of median return: unaugmented / at 0.5 / at 1.0 | 72.3% / **53.5%** / **39.8%** |
| the same with the first, uniform growth | -- / 55.1% / 45.5% |

The first two hold.
The third moves about half way rather than to 9-11%, and the picture (`results/enclose_check.png`) says why: official DROW's enclosed test scans are corridors -- two walls 1-3 m apart, open along the axis -- and a 1-4 m room around open training scenes is a different shape.
Under the owner's one-seed rules (no bars, decisions in phase 3) the design is not revised before running: both probabilities run, 0.5 as designed and 1.0 as a dose point.
**A corridor-shaped draw** -- two parallel walls 0.7-2 m from the sensor, 10 m or more along the axis -- is the revision this check points to, and it is the owner's call.

## 4. The measurement, and what would count

- **Arm**: `--enclose 0.5`, three seeds on official DROW, on the stage 2 in place by then (today the per-beam norm at kernel 5, binary head, 40.05% at five seeds).
- **Control**: the same on `geometry-balanced`, two seeds against 48.60%, where there is little asymmetry for it to remove.
- **Then FROG**, two seeds against 79.80%, to know whether it is harmless there (a default) or must stay a drop-in.
- **Read part by part**: enclosed against open scans, and range, as the heads reading does.
- **Prediction, written before anything runs**: official DROW's enclosed part rises from 44.42% and its open part does not fall below 33.47%; the whole test rises by more than its standard error; `geometry-balanced` moves by less than its seed spread; FROG within its seed spread.
- **What it can at most buy, as a bound and not a prediction**: if it removed the asymmetry entirely, official DROW would sit at about the `geometry-balanced` ratio, 0.90 of the cutout, about 57%.
- **Cost**: about half a day for the transform, its tests and the three checks; three DROW runs at about 15 minutes, two on `geometry-balanced`, two on FROG at about 25 minutes.

**How it sits beside the metric-field design** (`docs/METRIC_FIELD.temp.md`): the two address different parts.
This one targets enclosed scans, where most of official DROW's people are; the metric field targets range, 2-10 m, where both partitions trail the cutout.
They can be measured apart, part by part, and combined only after each has its own reading.

## 5. Questions for the owner

1. Synthetic rooms first, with the background transplant as a later comparison, or the transplant first?
2. `p` = 0.5 and rooms of 1-4 m half-extent, fixed in advance?
3. Which runs first on the GPU once the queue frees it: this, the metric field, or both side by side?

## 5. The screens (2026-11-18, one seed each)

Stage 2, per-beam norm at kernel 5, binary head, seed 0 (`utils/queue_phase1.py`):

| run | without | with | difference |
| --- | ---: | ---: | ---: |
| official DROW, half the training scans enclosed | 40.28% | **48.05%** | **+7.77 pp** |
| official DROW, every training scan enclosed | 40.28% | 30.17% | -10.11 pp |
| `geometry-balanced` DROW, half enclosed | 47.75% | 50.76% | +3.01 pp |
| FROG, half enclosed | 79.79% | 79.27% | -0.52 pp |

- **At half, official DROW gains more than three of its seed spreads**, above the best of five unaugmented seeds.
- **Enclosing everything collapses the run** (best val AP 10.29%): nothing open is ever seen, and DROW's val recording is open. The mix is what helps.
- **The prediction for `geometry-balanced` was wrong**: it gains 3.0 pp rather than less than its seed spread, so the augmentation does something general (about 3 pp) besides the asymmetry-specific part (about 5 pp more on official).
- **FROG pays half a point.**
- **Where it lands** (seed 0 each, share of the cutout's AP): enclosed scans 0.63 -> 0.76 and open ones 0.67 -> 0.79, so it is not confined to enclosed scans; 5-10 m 0.41 -> 0.63; scans with 4 or more people 0.88 -> 1.02; a look-alike within 1 m 0.67 -> 0.82.
- Still to read: whether it carries end to end.

**The corridor draw, built 2026-11-18** (approved the same day): `--enclose-shape corridor` keeps the room's clamp and its margin rule, and changes the shape to two parallel walls 0.7-2 m either side of the sensor, its ends 10-20 m away along the axis each way, at a random orientation; `--enclose-shape room` is the screened draw and stays the default.
Its real-data check (`python enclose_check.py --shape corridor`, `results/enclose_check_corridor.json`): **0** of 834,599 protected beams changed, and official test under the augmented train's 10th percentile of median return at 0.5 / 1.0 is **54.4% / 39.0%**, against the room's 53.5% / 39.8%.
So by this measure the corridor moves the asymmetry no further than the room: the median return reads how near the walls are, not their shape, and the shape is what the corridor changes.
Its one-seed screens on DROW and FROG run regardless (no bars before phase 3).

| corridor screen, seed 0 | room-shaped | corridor | difference | recall | FP / frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| official DROW, half enclosed | 48.05% | **48.88%** | +0.83 pp | 94.1 -> 86.6% | 6.80 -> 4.02 |
| FROG, half enclosed | 79.27% | **80.23%** | +0.96 pp | 89.2 -> 90.4% | 1.99 -> 2.13 |

On DROW the two shapes tie at one seed (+0.83 pp is inside DROW's 2-3.5 pp seed spread), both about 8 pp over no walls, at different operating points: the corridor trades recall for a third fewer false positives, and it trained twice as long before val peaked (epoch 16.47 against 7.99).
On FROG the corridor reads 80.23%, against 79.79% with no walls and the room's 79.27%: where the room cost half a point, the corridor costs nothing.
**Reading for phase 3**: the two shapes tie on DROW, and the corridor is the one FROG does not pay for, so of the two it is the candidate default.
On the adopted DROW stage 2 (the softmax head, 2026-11-20) the corridor reads **52.62%** against the room's 51.95%, again a tie, again with fewer false positives (2.66 -> 2.15 a frame) for less recall (83.1 -> 77.5%).
On JRDB's adopted stage 2 (2026-11-20) the corridor reads **68.59%** against the room's 71.11% (-2.52 pp, recall 92.7 -> 93.7%, 13.9 -> 14.5 false positives a frame); JRDB's baseline stage 2 spreads 3.0 pp over three seeds (59.78 / 56.79 / 58.12%), so this too is a tie.

**The background transplant, built 2026-11-19** (section 2's alternative): `step2 --transplant P` with `--enclose 0`. The donor is drawn from the training split's annotated scans that have nothing labelled in them and a median return in the split's lowest quarter (`transplant_donors`, `TRANSPLANT_ENCLOSED_QUANTILE`). It is pushed behind every label by the room's margin rule over the bearings within `ENCLOSE_PROTECT_M` and laid over the scan by `min`. The run prints how many donors the split holds, which answers section 2's open count. A split with none is refused.
It is queued at `P` = 0.5 on DROW's and JRDB's adopted stage 2s, against the room's 51.95% and 71.11%; `tests/test_background_transplant.py`.
**Screened 2026-11-21**: DROW's training split holds **401** donors, and the transplant reads **55.38%** against the room's 51.95% (+3.43 pp, at the top of DROW's spread; recall 82.0%, 2.42 false positives a frame). JRDB holds **no** donor -- every annotated training frame has a person in it -- so the run is refused there.
**Reading for phase 3**: on DROW the real background reads highest of the three wall sources at one seed; on JRDB only the synthetic shapes are possible.
**End to end (2026-11-23)**: the transplanted stage 2 under the frozen DROW stage 3 reads **73.66%** against the room's 65.76% (+7.90 pp, the memory's lift up from +13.8 to +18.3 pp). Of everything screened on DROW it is the largest end-to-end gain, and it places DROW above DR-SPAAM's and DROW3's published figures at one seed.
