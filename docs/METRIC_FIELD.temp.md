# A receptive field sized in metres: a design for stage 2

**Temporary doc** (`memory/dos-and-donts.md`), opened 2026-11-16.
It refines one proposal: that stage 2's spatial convolutions read a window fixed in metres at every range, rather than a fixed count of beams.
**Status: approved 2026-11-17 as a phase-1 screen; on 2026-11-18 its own tests showed the design cannot realise a metric field, and a variant awaits the owner (section 6). Nothing is in the tree.**
It ends at that decision: approved and measured, the mechanism goes to `docs/ARCHITECTURE.md` and `docs/RESEARCH.md` and the result to `CHANGELOG.md`; rejected, to `memory/rejected-ideas.md`.
Every number here is in `CHANGELOG.md`; person AP at DROW's own radii on official DROW test, stage 2 alone, unless a row says otherwise.

## 1. Why: a field counted in beams is right at one range only

Under the per-beam norm stage 2's receptive field is finite: the kernels' own, with the whole-scan aggregator off as the recipe has it.
The field sweep measured four sizes on DROW, two seeds each.
Width is the field's extent across the line of sight, `2 r tan(F/2)` for a field of angle `F`, at 1 m and at 7 m on DROW's 0.5-degree grid:

| field, beams | width at 1 m / 7 m | 0-2 m | 2-3 m | 3-5 m | 5-10 m | past 10 m | whole test |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256, kernel 7 | 4.1 / 28.7 m | 64.9% | 33.5% | 23.0% | 10.3% | 5.2% | 37.95% |
| 180, kernel 5 | 2.0 / 14.0 m | 63.8% | 39.3% | 29.4% | 14.3% | 6.7% | 41.79% |
| 104, kernel 3 | 1.0 / 6.8 m | **66.1%** | 38.8% | 28.7% | 16.8% | 6.2% | 41.48% |
| 58, kernel 3, half the blocks | 0.5 / 3.6 m | 59.6% | **43.1%** | **30.7%** | **17.5%** | **7.0%** | 41.17% |
| the cutout, 1 m at every range | 1.0 / 1.0 m | 67.35% | 64.08% | 56.59% | 36.14% | 19.58% | 63.20% |

**The best field shrinks in beams as the range grows.**
Under 2 m the 104-beam field is best, about 1 m wide there; the 58-beam field, half a metre at 1 m and so about one person wide, loses 6.5 pp.
From 2 m out the smallest field wins every band, and even it is still 3.6 m wide at 7 m against the cutout's 1 m.
So every fixed beam count trades the near band against the far ones, which is why the whole-test column is flat at 41.2-41.8% across three very different fields.
A field fixed in metres would take the near band's best width and the far bands' best width at once.
The caveat: the 58-beam arm also had half the parameters, so part of its near-band loss may be capacity rather than width.

**FROG says the same from the other side.**
Its grid is 0.25 degrees, so the same kernels cover half the angle, and kernel 3 cost FROG 0.85 pp more than kernel 5.
A field in metres means the same thing on FROG's 0.25 degrees, DROW's 0.5 and JRDB's 0.33, which is the property a detector meant to move between lasers should have.

**This is not the metric gather, which is closed.**
`--gather-width-m` adds one metric read after the stem and leaves the U-Net's 180-beam field behind it untouched, so it widens nothing and caps nothing.
It lost 4.80 pp on DROW and 1.42 pp on FROG, both measured under the scan-wide norm, which made even that read pool the whole scan.

## 2. The design: range-conditioned depthwise convolutions

**The mechanism is published**: Bewley et al., *Range Conditioned Dilated Convolutions for Scale Invariant 3D Object Detection*, CoRL 2020 (PMLR 155, arXiv:2005.09927).
They make a range image's dilation rate a continuous function of each pixel's range, read off-grid taps by interpolation, and add a *soft range gating* against occlusion.
This design is its one-dimensional form, with one extension they do not need: taps closer together than one beam, because our far range wants a field *smaller* than the grid's.

- **Every depthwise convolution keeps its weights and changes where it reads.**
  Tap `j` of a kernel at U-Net level `l` sits `j * s_l` metres across the line of sight from the centre, at the bearing offset `atan(j * s_l / r)`, where `r` is the centre position's range, and is read by linear interpolation (`gather_beams`, already in the code).
  The parameter count is the kernel-5 network's, 958,467 with the binary head.
- **The range at a coarse level is the nearest of the beams it merges** (a minimum at each halving), so a person in front of a wall keys the window on the person, as the cutout keys its window on its centre point.
- **The spacing doubles per level**, as the beam spacing does: `s_l = s_0 * 2^l`.
  Along the U-Net's deepest path, with kernel 5, blocks (2, 2, 2), two bottleneck blocks, the 3-tap context and one decoder block per level, the spans add up to `164 * s_0`, so a field of `W` metres sets `s_0 = W / 164`.
- **What stays counted in beams**: the stride-2 down-convolutions and the upsampling, about 7-15 beams together.
  That footprint is the floor of the field: on DROW 0.9 m at 7 m and 1.6 m at 12 m for its upper end, on FROG half of that.
- **Off by default and bit-identical when off**, as every stage-2 option is; refused under `--norm scan`, whose scan-wide statistics make any field the whole scan.
  Proposed flag: `--field-m W`, recorded in the checkpoint's network shape.

**The CPU cost is the risk, and it is unmeasured.**
Each of the eleven depthwise layers, and the bottleneck's 3-tap context convolution, becomes an index computation and two gathers, where today the time goes on the norms, not the kernels (stage 2 9.16 ms at kernel 5).
FROG's whole detector is at 20.04 of its 25 ms, so the budget is about 5 ms, and anything above about 2 ms would make this a DROW-only option before any accuracy is read.

## 3. What was considered instead

| option | why not first |
| --- | --- |
| a smaller U-Net, fewer levels or blocks | still counted in beams; the 58-beam version lost the near band and half its parameters |
| a cutout-style network per beam, a metric window resampled and convolved | DROW's own architecture in place of ours rather than a property of ours; the shallow version beside the U-Net (the local-level arm) lost under the old norm |
| the metric gather under the per-beam norm | no code at all, but it does not cap the field; worth two seeds as a footnote, since its rejection was measured on a read that pooled the scan |
| soft range gating as well | the cutout's depth clip in another form; a second variable, so it waits for this one's reading |

## 4. The measurement, and what would count

- **Arms**: `W` = 1.0 m (the cutout's width) and 2.0 m (the 58-beam field's width at about 3.9 m), three seeds each on official DROW, binary head, against the five-seed kernel-5 baseline of 40.05%.
  Three seeds, not two: at DROW's 2.2 pp a seed, two-seed arms cannot see a whole-test difference under about 4 pp.
- **Read by range band** against the field sweep and the cutout, and train against test by band.
- **Then** the better width on FROG at two seeds against kernel 5's 79.80%, and one matched CPU sweep (`tracking_baselines.py latency --device cpu --threads 4`).
- **Prediction, written before anything runs**: the 0-2 m band at least kernel 3's 66.1%; 5-10 m above the 58-beam field's 17.5%; the whole test above 40.05% by more than its standard error; FROG within its seed spread of 79.80%; stage 2 at most 2 ms slower on the CPU.
- **If the far bands do not move past the 58-beam field**, the far-range gap is not the field's width, and what is left is resolution (14-22 beams across a person on DROW against 24-26 on FROG) or the training data; the design goes to `memory/rejected-ideas.md` with that reading.
- **Cost**: about half a day of code with its tests (off bit-identical, the field measured by gradient at 1, 3 and 7 m, the same metric field on a 0.25- and a 0.5-degree grid, the foreground kept by the minimum), six DROW runs at about 15 minutes, two FROG runs at about 25 minutes, one CPU sweep.

## 5. Questions for the owner

1. The mechanism: range-conditioned depthwise convolutions as above, or one of section 3's options first?
2. The widths: 1.0 and 2.0 m, three seeds each?
3. The head: binary, to keep the field the one variable against the field sweep, or the softmax head that DROW now prefers by 2.7 pp?
4. Soft range gating: left for a second step, as proposed?

## 6. What the tests found, and the variant that would work (2026-11-18)

The design was built outside the tree with its tests written first: the field measured by gradient at 1, 3 and 7 m, on a 0.25- and a 0.5-degree grid.
It fails them two ways, one for each way of reading a tap that falls between grid positions:

| taps read by | 1 m field at 1 / 3 / 7 m | why |
| --- | --- | --- |
| linear interpolation (Bewley et al.'s) | 1.8 / 2.5 / 5.9 m, the same as a 0.001 m field | a coarse position is eight beams wide, so a tap a tenth of a metre off centre takes a fifth of the neighbour, and every layer reaches a whole position |
| the nearest position | 0.85 / 0.21 / 0.49 m | spacing over grid step is the same at every level, `W / (1.43 r)` at 0.5 deg, so past about 1.4 `W` m every tap reads its own position |

So spreading one metric field evenly over the layers of a U-Net whose coarse positions are wider than the field cannot work, however the taps are read.

**The variant, proposed and not built: range-gated kernels.**
Every layer keeps its ordinary beam kernel, and at each position it is either that kernel or its centre tap alone: it stays whole while the field the layers before it have spent, counted in metres at that position's range, plus its own reach, is within `W`.
The finest levels spend first (level 0's three layers at 4 beams each, then level 1's at 8, level 2's at 16, the bottleneck's at 32 and the context's 16).
The field is then `W` metres to one layer's grain, capped near the sensor at the whole network's beam field (164 beams: `W` <= 1.7 m at 1 m on DROW).
No interpolation, the same weights as the beam-counted network, and one mask per layer and position -- cheap, where the CPU cost was the old design's open risk.
It is a different mechanism from the approved one, so it is the owner's call; the old draft and its tests are kept outside the tree.

**Built, 2026-11-18** (the owner's choice over the range-conditioned taps): `--field-m W` on the per-beam-norm ConvNeXt network without the aggregator, `0` keeping today's network; `tests/test_metric_field.py`.
The field each output position sees, measured by gradient on an all-wall scan at three ranges:

| network | 1 m | 3 m | 7 m |
| --- | --- | --- | --- |
| beam-counted, kernel 7 (`W` = 0) | 1.80 m | 5.40 m | 12.61 m |
| `W` = 1 m, 0.5 deg grid | 0.98 m | 1.06 m | 1.47 m |
| `W` = 1 m, 0.25 deg grid | 0.77 m | 0.95 m | 1.22 m |
| `W` = 2 m, 0.5 deg grid | 1.80 m | 1.95 m | 2.47 m |

The far overshoot is the resampling's: a centre tap still reads one coarse position, eight finest beams wide at level 3, about 0.5 m at 7 m on a 0.5 deg grid.
`W` = 2 m at 1 m is the cap: the whole network's beam field is all it can see there.
One-seed screens at `W` = 1 and 2 m on DROW and FROG are next (`TODO.md` phase 1).

## 7. The one-seed screens (2026-11-18)

Per-beam norm, kernel 5, binary head, seed 0, stage 2 alone on val-best weights, each against the same run without the field.

| run | test AP | reference | difference | recall | FP / frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROW, `W` = 1 m | **44.51%** | 40.28% (`drow_field_k5_s0`) | **+4.23 pp** | 87.8 -> 93.0% | 6.43 -> 6.64 |
| DROW, `W` = 2 m | **42.14%** | 40.28% | **+1.86 pp** | 87.8 -> 92.4% | 6.43 -> 5.96 |
| FROG, `W` = 1 m | **77.08%** | 79.79% (`frog_field_k5_s0`) | **-2.71 pp** | 91.5 -> 92.9% | 2.48 -> 3.19 |
| FROG, `W` = 2 m | **77.29%** | 79.79% | **-2.50 pp** | 91.5 -> 90.7% | 2.48 -> 2.35 |

On DROW both fields gain recall at the reference's false-positive rate, the 1 m field more (best val 34.32 -> 36.60%; 2 m 32.98%).
All three runs peak on val at the last epoch, 9.98, so the field does not change how long DROW trains.
On FROG the 1 m field costs 2.71 pp: a little recall bought with 0.7 more false positives a frame (best val 73.88 -> 69.98%), the per-beam norm's own pattern of helping DROW and not FROG.
At 2 m it costs 2.50 pp the other way, recall for precision, so on FROG neither width pays.
**Reading for phase 3**: the 1 m field is DROW's (+4.23 pp, recall at the same false-positive rate) and costs FROG 2.5-2.7 pp, the per-beam norm's split again; it is a candidate drop-in keyed to the condition phase 3 settles, not a default.
**Its CPU cost, measured** (2026-11-18, `tracking_baselines.py latency --device cpu --threads 4`, DROW, three interleaved rounds): stage 2 13.6 -> 16.6 ms (+3.0 ms, +22%), the whole detector 22.6 -> 25.8 ms; a gated layer runs its whole kernel and its centre tap, so a gather that computes only the kept taps is where that cost would come back.

**On the adopted DROW stage 2 the gain does not carry over** (2026-11-20, seed 0, `queue_pre_phase3.py`). With the softmax head and half the training scans enclosed (51.95%), the 1 m field reads **49.89%** with the room (-2.06 pp) and **53.09%** with the corridor, against the corridor alone's 52.62% (+0.47 pp). Both are inside DROW's 2-3.5 pp seed spread.
The +4.23 pp above was recall at about 6.5 false positives a frame; the adopted stage 2 already sits at 83.1% recall and 2.66 false positives, and there the field adds nothing for its 3 ms.
On JRDB's adopted stage 2 (71.11%) the 1 m field reads **70.67%** (-0.44 pp): recall 92.7 -> 97.2% bought with 13.9 -> 19.5 false positives a frame.
**Reading for phase 3**, revised: on both DROW's and JRDB's adopted stage 2s the field ties and has not earned its CPU.
