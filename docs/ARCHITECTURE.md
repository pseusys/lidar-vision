# TAKHeLiPeD — the architecture

**T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector), pronounced *TA-KHé-Li-PeD*: person detection from a single knee-height 2D LiDAR.
This document describes the detector as it stands: its stages, the parts switched on per dataset and the condition for each, its values and results on every dataset, its cost, and how it is trained and shipped.
Why it is built this way, and how the design was reached, is [`RESEARCH.md`](RESEARCH.md); how it compares with the published detectors is [`COMPARISON.md`](COMPARISON.md).
Every number here traces to [`../CHANGELOG.md`](../CHANGELOG.md) and [`../memory/performance-log.md`](../memory/performance-log.md).

The structure is general and the values are per dataset.
FROG is where the structure was chosen; DROW, JRDB and Sixth-Sense each switch on the plug-in parts that a measured property of their data calls for (section 4), and each has its own section of values (section 5).

---

## 1. Overview

```text
detections_t, state_t = model.step(scan_t, odometry_t, state_{t-1})
model.reset()                                  # between recordings
```

One raw scan in, a detection list and a fixed-size state out, at constant cost per frame.

| stage | reads | writes | learned? | parameters |
| --- | --- | --- | --- | ---: |
| 1, per-beam features | one raw scan | 10 pose-invariant channels per beam | no | 0 |
| 2, single-scan detector | those channels | a person logit, or one score per annotated class, and a centre vote per beam, decoded into candidates | yes | 960,323 |
| 3, object memory | the candidates and the robot's pose | the candidates rescored, and the slots carried to the next call | yes, except its bookkeeping | 43,714 |

**Stage 2 reads one scan and has no state, so every temporal effect belongs to stage 3.**
An identity layer after stage 3 hands a lost identity to a newcomer (section 3.6); it changes no detection.

```mermaid
flowchart TD
    SCAN["raw LiDaR scan<br/>N ranges"]

    subgraph S1["Stage 1 — per-beam features (no parameters)"]
        SAN["sanitize_ranges<br/>one rule per dataset encoding"]
        SAN --> FEAT["beam_features<br/>range, median-window delta,<br/>4 neighbour deltas → 10 ch"]
    end

    SCAN --> SAN

    subgraph S2["Stage 2 — single-scan detector (960,323 param)"]
        FEAT --> STEM["stem conv"]
        STEM --> ENC["ConvNeXt 1-D U-Net encoder<br/>32 → 64 → 128 ch at N, N/2, N/4"]
        ENC --> BOT["bottleneck over N/8 sectors<br/>+ 3-tap sector convolution"]
        BOT --> DEC["decoder with skips<br/>interpolate + concat"]
        DEC --> HEAD["DROW vote head<br/>per-beam logit + 2-D vote"]
        HEAD --> NMS["nms-mean decode<br/>0.5 m suppression,<br/>probability-weighted centre"]
    end

    NMS --> CAND["candidates at frame t<br/>P × (score, x, y)"]
    POSE["robot pose x, y, θ<br/>+ dt since previous frame"]
    PREV[("slot memory — held by the caller, not by stage 3<br/>read as slots at t−1 · written back as slots at t<br/>K × (alive, value, position, velocity,<br/>origin, age, since-match,<br/>hit-rate, learned state)")]

    %% Stage 3's inputs and outputs are wired below `end`: Mermaid draws a node inside every subgraph whose body
    %% mentions it, so an edge to PREV, POSE or CAND written in here would pull that node back into the box.
    subgraph S3["Stage 3 — object memory (STATEFUL across frames) · ① → ⑤ all run inside frame t"]
        ENCODE["encode<br/>score and place, 5 values → dim"]
        WORLD["sensor → room transform"] --> MANAGE["① manage_slots  (no_grad, rule-based)<br/>advance by velocity · mutual-nearest match ·<br/>fade value · retire · spawn · evict"]
        MANAGE -->|"events: which candidate of frame t<br/>each slot matched or spawned from"| INPUT
        MANAGE -->|"8 slot statistics, already at t"| INPUT
        ENCODE --> INPUT["② slot input<br/>spawned: state ← spawn(its candidate)<br/>matched: + its candidate's encoding"]
        INPUT --> RECUR["③ minGRU per slot<br/>state ← (1−z)·state + z·tanh(W·u)"]
        MANAGE -->|"alive, value, position … at t"| NEW
        RECUR -->|"learned state at t"| NEW[("slots at t<br/>same K, updated")]
        NEW -->|"alive mask, positions, states — all at t<br/>a candidate's own slot sits at d = 0"| RECALL["④ recall: biased attention<br/>candidate → slots, −d²/2σ²"]
        ENCODE --> RECALL
        RECALL --> RESCORE["⑤ rescore head<br/>logit += gate · MLP(enc, recalled)"]
        ENCODE --> RESCORE
    end

    CAND --> ENCODE
    CAND --> WORLD
    POSE --> WORLD
    PREV -->|"slots at t−1"| MANAGE
    PREV -.->|"learned state at t−1<br/>(manage_slots passes it through)"| RECUR
    RESCORE --> OUT["rescored detections at t<br/>score, x, y"]
    NEW ==>|"written back, read at frame t+1 — THIS EDGE IS THE CONTRIBUTION"| PREV
```

**The edge from `slots at t` back into the slot memory is the architecture's whole point.**
The memory is drawn outside stage 3 because that is where it lives in the code: `ObjectMemory` holds no state between calls, every caller does `slots = out.slots`, so stage 3 takes the slots as an input and returns the new ones beside its detections.
Stage 3 is a **recurrence over frames**, `step(candidates, pose, dt, slots) -> (detections, slots')`, and the caller carries `slots'` into the next call.
A person seen a moment ago is still in a slot; that is how the memory rescores a weak candidate the single-scan detector would have discarded.

Two consequences follow from the loop.
It is **online and causal**: one scan per call, no lookahead and no `T`-scan window, which is why the detector runs at batch 1 on a robot.
And the state is **carried per stream**, so `reset` empties it at a recording boundary; without that, one recording's slots would leak into the next.

---

## 2. Stage 1 — per-beam features, no parameters

`sanitize_ranges` maps every "nothing within range" encoding onto one value: anything non-finite, non-positive, or at or past `max_range_m` becomes `max_range_m` itself.
FROG writes a missing return as `+inf` or 61.0 m and DROW as 29.96 m; both arrive as the model's range, and no loader needs to know which dataset it is reading.
**That is the whole of the dataset-specific preprocessing**: the model is fed raw scans, and noise is handled inside it rather than in a per-dataset cleaning step.

`beam_features` then gives each beam ten channels: its range, its range minus a median over an 11-degree window, and each of its four neighbours' endpoints in the beam's own frame, relative to the beam's endpoint.
All ten are pose-invariant, so a turning robot does not change them.

---

## 3. Stages 2 and 3

### 3.1 Stage 2 — a single-scan ConvNeXt 1-D U-Net

A 1-D U-Net over the beam axis built from ConvNeXt blocks: depthwise `k=7`, a normalisation (section 3.2), a 1x1 widening by four, GELU, a 1x1 narrowing and a residual.
Widths (32, 64, 128) at `N`, `N/2` and `N/4` beams, a bottleneck over `N/8` sectors with a 3-tap convolution across sectors, and skip connections on the way up.
The head is **DROW's**: a person logit and a 2-D vote toward the person's centre per beam, deliberately unchanged, so that the comparison with DROW3 and DR-SPAAM is an architecture comparison and not a head comparison.

**It is trained against a soft Gaussian beam target**: each beam's classification target is `exp(-d^2 / 2 sigma^2)` in metres, with `sigma` 0.3 m, clipped to 1 where people overlap, over exactly the beams the hard label marks positive.
The vote loss and the class balance are DROW's.

*It has no state and no pose.*

| component | borrowed from | how faithfully |
| --- | --- | --- |
| ConvNeXt block: depthwise `k=7`, norm, 1x1 widen by 4, GELU, 1x1 narrow, residual | Liu et al., *A ConvNet for the 2020s*, CVPR 2022 | **Faithful in 1-D except for the norm**: the block order, the inverted bottleneck and the expansion ratio are as published, with `Conv1d` over beams in place of `Conv2d` over pixels. The norm is PoolFormer's (section 3.2). |
| Encoder-decoder with skip connections at each scale | Ronneberger, Fischer, Brox, *U-Net*, MICCAI 2015 | **Faithful in structure**, with strided convolutions for downsampling rather than max-pooling, and `interpolate` plus concatenation on the way up. |
| Per-beam classification plus a 2-D vote to the person's centre | Beyer et al., *DROW*, RA-L 2018; *Deep Person Detection in 2D Range Data*, IROS 2018 | **The head is DROW's**, and so is the voting formulation: the one piece of the detector that is deliberately not new. What differs is what feeds it, a whole scan rather than a per-beam cutout. |
| Weight averaging over a validation-chosen window of periodic checkpoints | Izmailov et al., *Averaging Weights Leads to Wider Optima and Better Generalization*, UAI 2018 (SWA) | **Faithful in spirit, simplified in practice**: no cyclical learning rate; the average is taken over consecutive periodic checkpoints of one trajectory, and the window is chosen on validation. |

**The head takes its structure from the dataset**, as the stem and encoder take their sizes:

| head | class columns | what the forward pass returns |
| --- | --- | --- |
| `binary` (the default; FROG, JRDB, Sixth-Sense) | 1 | a person logit `[B, N]` and a vote `[B, N, 2]` |
| `multiclass`, `softmax` (DROW) | 1 + classes, background first | class logits `[B, N, 1 + C]` and the same vote |
| `multiclass`, `sigmoid` | classes, no background column | class logits `[B, N, C]` and the same vote |

The vote regression is shared, which is DROW3's and DR-SPAAM's own split: two classes on one beam regress to the same centre and differ only in score.
A one-class `sigmoid` head is numerically identical to `binary`, so a binary checkpoint folds into it; a `softmax` head adds a background column and a denominator, so the same fold is refused rather than padded.
The soft Gaussian softens the person column only and leaves the other classes their hard target.

**The first layer reads a fixed number of beams, on measured grounds.**
A person subtends 42 beams at 2 m and 9 at 9 m on FROG, so a fixed `k=7` kernel is scale-wrong nearly everywhere, which is what DROW's range-adaptive cutout corrects.
A first layer reading a fixed metric width instead was built and measured, and scored 1.42 pp worse: a trained network of a million parameters learns the scale itself, and a resample to hand it over costs.

### 3.2 Stage 2's normalisation is PoolFormer's, not ConvNeXt's

**By default every block normalises with `GroupNorm(1, C)` on a `[B, C, N]` tensor**: one mean and one variance over all `C x N` values of the scan at once, every channel of every beam, then a learnt scale and shift per channel.
ConvNeXt's own LayerNorm runs channels-last, so it standardises **each position over its own channels alone**.
The default is the normalisation PoolFormer calls *Modified Layer Normalization*, which "computes the mean and variance along token and channel dimensions" and which its authors implement as `GroupNorm` with one group (Yu et al., *MetaFormer Is Actually What You Need for Vision*, CVPR 2022, supplementary material).
**So the accurate description of stage 2's block is a ConvNeXt block with PoolFormer's Modified Layer Normalization in place of ConvNeXt's LayerNorm**, and a reimplementation of "ConvNeXt blocks" from the paper builds a different detector.

Two consequences follow, both measured:

- **The receptive field is the whole scan, whatever the kernels.**
  Measured by gradient on DROW, every output beam reads all 450 input beams, in the headline network and equally at kernel 3 with one block per stage.
  Under ConvNeXt's own normalisation the same network reads 256 beams.
- **The score level depends on the scene.**
  Every block rescales every beam by the scan's statistics, so the same person in an enclosed corridor and in an open hall reaches the head with different features, and centring the output logit cannot undo a rescaling made at every layer.

`--norm position` builds ConvNeXt's own normalisation (`ChannelNorm`, its parameters named as `GroupNorm`'s so that a checkpoint's keys fit either), and it switches every normalisation in stage 2.
**It is the per-beam normalisation plug-in of section 4.1**, on wherever the test places are not in the training recordings: there it gains 11.1 pp at stage 2 on DROW and 5.7 on JRDB, and on FROG, where they are, it costs 1.5 pp.
What the scan-wide statistics give FROG is not measured; the reading consistent with the numbers is that a scene-level statistic is information when test scenes resemble training scenes and a shift the network never learnt to absorb when they do not.
How the deviation entered the code and was found is in [`RESEARCH.md`](RESEARCH.md) section 6.2.

### 3.3 Decoding

Stage 2's per-beam logits and votes become candidates through **`nms-mean`**: beams in probability order, each kept beam's vote a detection, every vote within 0.5 m suppressed, and each detection placed at the probability-weighted mean of the votes it suppressed.
That last clause is the difference from the official DR-SPAAM `nms_predicted_center`, which keeps the best beam's own vote.
The 0.5 m radius is the middle of a flat optimum: swept at matched false positives over three seeds, overall recall moves less than the seed spread across the whole decoder family.
Candidates below the reporting threshold are kept, so the memory can lift them.

### 3.4 Stage 3 — an object memory of slots in room coordinates

**64 slots.**
Each carries a **room-frame position and velocity**, where it started, its age, the time since it last matched, a recent match rate, an accumulated **value**, and a 64-wide learned state.

Per call:

1. the robot's pose puts the candidates into room coordinates;
2. **rule-based bookkeeping under `no_grad`** decides which slot each candidate belongs to (mutual nearest within a 0.6 m gate) and which slots live, spawn, are evicted or retire;
3. **minGRU** updates each surviving slot's state;
4. a **biased recall attention** lets each candidate read the slots near it, with an additive distance bias `-d^2 / 2 sigma^2`, `sigma` 0.6 m;
5. a **rescoring head** adjusts each candidate's logit from its own encoding and what it recalled, through a learnt gate, with no bound on the correction.

**The bookkeeping is not learned, and that is the design**: spawning, matching, eviction and retirement are discrete decisions with no gradient to give.
Only the slot state, the recurrence and the rescoring head are trained.
A matched slot's value rises as `v <- v + gain * (1 - v) * s` and an unmatched one's fades over `fade_time_s`, at 0.1 and 10 s; trained instead, the two constants reach 0.085 and 8.94 s and tie the hand-set ones.
Elapsed seconds drive the bookkeeping, so slot positions, velocities, ages and the fade are rate-aware; the recurrence takes one step per frame.

**It learns from candidates its stage 2 did not fit.**
Stage 2 fits its training recordings much harder than recordings it never saw, so a memory trained on stage 2's training candidates would learn to rescore detections better than the ones it meets on test.
Each training recording's candidates therefore come from one of two **fold** networks, each a stage 2 trained without that recording, while test reads the full stage 2.
This is out-of-fold prediction as used to train the second level of a stacked model (Wolpert, *Stacked generalization*, Neural Networks 1992), applied to a recurrent rescorer.
It has one consequence for the input: a fold network's decoder features are not the full network's, so **the memory reads each candidate's score and place only**.
The folds split by recording on FROG, by calendar day on DROW and by index on JRDB and Sixth-Sense.

| component | borrowed from | how faithfully |
| --- | --- | --- |
| A fixed set of slots, each a vector, competing to explain the current observations | Locatello et al., *Object-Centric Learning with Slot Attention*, NeurIPS 2020 | **The abstraction, not the mechanism.** Assignment here is a rule-based one-to-one match in metric space across frames, and the slots persist between calls rather than being re-initialised per input. Slot Attention's own update was measured here and is neither stable nor affordable on a persistent memory ([`RESEARCH.md`](RESEARCH.md) section 5.3). |
| Per-slot recurrence: **minGRU** | Feng et al., *Were RNNs All We Needed?*, arXiv 2024 | **Faithful**: one input-dependent forget gate, no reset gate, no dependence of the gate on the previous state, used per slot with the slot's own statistics concatenated to its input. |
| The value rule | CBMOT's confidence update `c = 1 - (1 - c)(1 - s)` (Benbarka, Schröder & Zell, IROS 2021), generalised by a gain; track existence as a recursively updated probability goes back to IPDA (Mušicki, Evans & Stanković, IEEE TAC 1994) | **A generalisation**: CBMOT decays an unmatched track by a constant per step, where a slot decays exponentially in seconds. Value-ranked replacement of a slot is this project's. |
| Slots in **room** coordinates rather than the sensor frame | -- | **No source claimed**, and it is the choice the design rests on: a static object stays put in room coordinates and drifts with the robot in sensor coordinates, so "has this thing been here for a minute?" is answerable in one frame and not the other. It needs odometry. |

**What stage 3 does not have**, each removed by its own measurement ([`RESEARCH.md`](RESEARCH.md) section 5.3): no cross-attention association, no slot-to-slot self-attention, no coasting head, no feedback of the slots into stage 2, no bound on the rescoring correction, and no chunk-length curriculum.

**The memory is class-agnostic.**
Persistence is a property of an object rather than of its label, so on DROW the memory is fed the person candidates and rescores persons; the other classes are read at stage 2.
An *inclusive* memory that reads every class's candidates, with each one's class beside score and place, is a plug-in (section 4.1).
A class-agnostic memory cannot smooth a label over time: a label flickering between wheelchair and pedestrian stays flickering, which per-class AP does not see.

### 3.5 Score calibration

A post-hoc temperature and bias on the memory's output logit, fitted on val and stored in each stage-3 checkpoint:

    calibrated_logit = (logit + bias) / temperature

It exists because the rescoring head shifts the whole score distribution down, which leaves rank-based AP better while silently decalibrating any fixed threshold.
It is applied to the candidate logit only, in `ObjectMemory._rescored`, and the constructor default is the exact identity `(1.0, 0.0)`, so a checkpoint without the key scores bit-identically.
`calibrate_rescore.py` refuses `--split test`, so the transform is never chosen on the split it is reported on.

**AP is invariant by construction**: the transform is monotone for any positive temperature.
Every number read at a **fixed** threshold moves with it, and in both directions, since a temperature below 1 sharpens both tails.
On the three FROG seeds of the frozen architecture it brought the seeds to a common operating point at 0.3 (the spread of precision fell from 2.46 to 1.33 pp and of recall from 2.19 to 0.53 pp) and cut person-free false positives there by 11.8%, while it lifted the confident tail at 0.9 eightfold.
The biases do not share a sign across seeds, so the pair is stored per checkpoint rather than published as one threshold.
The operating threshold the calibration fixes is 0.5.

### 3.6 The identity layer — a gallery of lost identities

Detection AP never asks whether a person keeps one identity; a follower does.
Each reported person carries the identity of the slot that holds them, and a slot keeps an absent person about 9-10 s.
Measured on JRDB's track identities, 91% of the memory's ID switches are churn: a person who reappears after their slot has faded, or away from where it was predicted, gets a new identity.

**The gallery** (`identity_replay.Gallery`, `relink`) sits after stage 3 and changes no detection.
An identity whose person is no longer reported is kept for `keep_s`.
A newcomer that turns up within `radius_m`, plus the distance a person walking at 1.5 m/s could cover since the loss, inherits the identity instead of a new one.
Place and time only: **1.0 m and 1 s**, chosen on JRDB's val identities among 18 galleries (`identity_replay.py`, `GALLERY_RADII_M`, `GALLERY_KEEP_S`).
Results are in section 5.3.

---

## 4. What is parametrisable

These are **structural choices held fixed** and **values expected to change per dataset**.

| parametrisable | flag | why it is dataset-dependent |
| --- | --- | --- |
| input beam count `N` | from the dataset | FROG 720 over 180°, DROW 450 over 225°, JRDB 1,091 over 360°, Sixth-Sense 360 over 360° |
| `max_range_m` | `--max-range-m` | sensor and venue |
| slot capacity `K` | `--slots` | how many people are ever in view at once |
| slot-state width `dim` | `--dim` | the capacity and CPU trade of a deployment |
| attention heads | `--heads` | -- |
| recall width `sigma_m` | -- (replay knob) | person spacing and match radius; set on a trained model by `slot_experiments.py sigma`, deliberately not a training flag |
| association gate `gate_m` | -- | match radius |
| value fade `fade_time_s` | -- | how long an absent person should be remembered |
| beam-target width | `--label-sigma-m` | annotation radius and beam density |
| merge radius | -- (`NMS_DIST_M`), or per class (`merge_radius_sweep.py`) | person spacing |
| chunk length | `--chunk-s` | frame rate: 10 s is 399 frames at 40 Hz and 127 at 12.7 Hz |
| recurrence | `--recurrence` | `mingru` adopted; `selective` reads real elapsed time and is untested where the rate varies |
| frame | `--room-frame` | needs odometry; `--no-room-frame` where there is none |

### 4.1 Plug-in parts, and when each is on

**Every part below is off by default** (decided 2026-11-25), so a command without any of these flags trains the FROG architecture.
Each is switched on where a measured property of the data calls for it.
The evidence is seed 0 against seed 0 unless a row says otherwise, so a difference inside a dataset's seed spread is a tie: DROW's stage 2 spreads 2.2-3.5 pp and its whole detector 0.5-2.8 pp, FROG's whole detector 0.17 pp, JRDB's stage 2 3.0 pp.

**Stage 2, the network itself.** These change the weights or the inference.

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **per-beam normalisation** -- ConvNeXt's own LayerNorm in each block, in place of `GroupNorm(1, C)` over the whole scan | `--norm position` | off | **on** | **on** | **on** | the test places are not in the training recordings (below) | stage 2: DROW +11.1 pp (five seeds), JRDB +5.7 pp, FROG -1.5 pp; whole detector: DROW +10.95 pp, JRDB +5.62, FROG -0.65 pp on matched averaging; +1.0 ms CPU |
| **depthwise kernel 5** | `--kernel-size 5` | 7 | **5** | **5** | **5** | with the per-beam norm, whose receptive field is the kernels' own | +3.8 pp on DROW under the per-beam norm; smaller kernels add nothing more |
| **softmax head over the dataset's classes** | `--head multiclass --class-norm softmax` | n/a | **on** | n/a | n/a | the dataset annotates person-like classes (DROW's wheelchairs and walkers) | DROW stage 2 +2.7 pp (five seeds); whole detector +7.58 pp (seeds 0-1) |
| **circular padding** -- stage 1's neighbours, the pad to the U-Net's divisor and every padded convolution wrap from the last beam to the first | `--circular` | refused | refused | **on** | **at inference** | the scan is a full circle, so its first and last beams are neighbours (after Arreghini et al. 2026's circular convolutions) | JRDB stage 2 71.81% against 71.11%, a tie, adopted as the geometry's own reading; exactly equivariant to a turn of the sensor where the halvings divide the beam count. Sixth-Sense trains on a seamless crop, and its full-circle score wraps the same weights (`stamp_circular.py`) |
| **merge radius per class** -- stage 2's decode suppression, chosen on val and stamped into a copy of the stage-2 checkpoint | `merge_radius_sweep.py` | 0.5 m | person 0.5, wheelchair **1.0**, walker **1.2 m**; nothing across classes | 0.5 m | 0.5 m | val chooses per dataset and class; the default wins ties | DROW test: wheelchair 68.72 -> 77.53%, walker 41.26 -> 47.46%, persons unchanged; suppressing across classes costs DROW's persons 1.7-4.9 pp on val; JRDB's val chose 0.7 m, which tied end to end and placed detections 4.7 pp worse at 0.3 m |
| metric receptive field (range-gated kernels) | `--field-m 1.0` | off | off | off | off | not found | nothing on the adopted DROW stage 2 (-2.06 / +0.47 pp); FROG -2.7 pp; JRDB ties; +3.0 ms CPU |
| coarse temporal convolution over past frames | `--temporal-span-s 2.5` | off | off | off | off | not found | DROW stage 2 +2.70 pp, whole detector -0.62 pp: the memory takes back what it adds |
| whole-scan aggregator | `--aggregator` | off | off | off | off | -- | a tie on FROG, and 16,384 parameters saved; older checkpoints load with it |

**Stage 2, training only.** These cost training time and nothing at inference.

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **synthetic room** -- each beam reads the nearer of its return and a random wall, behind every label | `--enclose 0.5` | off | (replaced) | **on** | **on** | test places unseen in training, as for the per-beam norm | stage 2: DROW 40.28 -> 48.05%, JRDB 65.47 -> 71.11%, FROG -0.52 pp; a corridor-shaped draw ties on DROW and is 2.5 pp under the room on JRDB |
| **background transplant** -- a real empty training scan laid over the scan by `min`, pushed behind every label | `--enclose 0 --transplant 0.5` | off | **on** | impossible | off | as the room, *and* the training set holds annotated scans with nobody in them, which are the donors | DROW stage 2 55.38% against the room's 51.95%; whole detector 73.66% against 65.76%. JRDB has no empty annotated training scan |
| **range paste** -- one or two training objects from within 2 m, with whatever stands within 1 m of them, turned to a free bearing, pushed out to 2-7 m and resampled onto the beam grid, laid only where the scan lies farther and hiding no label | `--paste 0.5` | off | **on** | off | recommended | a class with few training labels at 2-7 m, counted in labels: DROW's 1.3-12.7 thousand do, JRDB's 154 thousand and FROG's 281 thousand do not | ground-truth sampling (SECOND, Yan et al. 2018) and copy-paste (Ghiasi et al., CVPR 2021), adapted to range. DROW, five seeds: whole detector 76.67 +- 1.06% against 73.48 +- 2.61%, every seed up; at stage 2 pedestrians +5.23 pp, walkers +9.80, wheelchairs +3.35. Neutral on DROW `balanced`; a tie on JRDB; FROG -0.44 pp; Sixth-Sense's test holds too few people at range to show it, and its `geometry-balanced` test gains in every range band |
| **beam roll** -- half the training scans yawed by up to 30 deg, the labels with them | `--roll-deg 30` | off | **on** | off | n/a | the scan is a sector, not a full circle | stage 2: DROW +3.13 pp, FROG +0.90 pp, JRDB -0.96 pp (a tie); whole detector: DROW 69.94% against 65.76%, FROG ties. On a sector each beam index keeps a fixed place against the scan's edges, which a roll breaks; a full circle has no edges |
| **densified bursts** -- the scans between two annotated ones labelled by interpolation | `--frog-mode official-densified` | n/a | **on** | n/a | n/a | the annotation is sparse and in bursts (DROW: every 5th scan) | DROW stage 2 55.61%, whole detector 67.53% against 65.76%; stage 2 trains 2.5x slower |
| beam mirror | `--mirror` (default on) | on | on | on | on | any uniform beam grid | -- |
| label radii | `--label-radius` | 0.6 | 0.35 / 0.6 / 0.4 | 0.4 | 0.4 | the dataset's own published radii | the default reads them from the dataset |
| weight averaging | `average_checkpoints.py` | the recipe's windows | val chooses (`--val-chosen`) | the val-best checkpoint | the val-best checkpoint | val chooses wherever a run peaks later than FROG's epoch 1.25-2.75 | the recipe's windows cost DROW's per-beam stage 2 7.9 pp; on JRDB the choice changes nothing |
| batch-wise attention -- BatchFormer's training-only stream (Hou et al., CVPR 2022), as in Li2Former | `--batch-attention` | off | off | off | off | not found | stage 2: DROW 59.55% against 60.64%, JRDB 70.64% against 71.11%, a tie on both |
| adaptive focusing -- Li2Former's AFM, adapted from the paper's adaptive version (its Eq. 9-10): each positive beam's vote error weighted by `1.5 * 0.33^((l - L*)^2 / sigma^2)`, `L*` a moving average of each batch's mean (rate 0.9, ours: the paper gives none), `sigma` the batch's spread | `--afm` | off | off | off | off | not found | stage 2: DROW 60.41% against 60.64%, JRDB 68.44% against 71.11%, a tie on both, where Li2Former credits it with +1.6 pp on DROW and +1.8 on JRDB; the released code's fixed-centre form is a different mechanism and is not the one read here |

**The two wall augmentations**, the synthetic room and the background transplant, answer one property of DROW's published split: its test is enclosed and its training open.
An open scan can be enclosed by putting walls in front of its far returns; an enclosed one cannot be opened, since nothing behind its walls was recorded.

- **The room** (`--enclose P`): with probability `P` a training scan is enclosed by a rectangle about the sensor, at a random orientation, with half-extents drawn from 1-4 m.
  Every beam reads `min(r, d(theta))`, the nearer of its own return and the wall along its bearing, with 1 cm of range noise on the wall.
- **The transplant** (`--enclose 0 --transplant P`): the wall is a real one, the nearer of the scan and a donor, an annotated training scan with nothing labelled in it and a median return in the split's lowest quarter (`transplant_donors`).
  DROW's training split holds 401 donors (1,824 on the densified partition); a split with none is refused.
- **Every labelled object stays in view, by construction.**
  Each side of the room, or the donor, is pushed out as far as it must be, and no further, until every labelled object and every beam within 0.6 m of one lies a margin of 0.2-1.0 m inside it.
  Labels never move; the targets are built from the new scan.
  Over every training scan of DROW enclosed, 0 of 834,599 beams on a labelled object changed (`utils/enclose_check.py`).
- **Half the scans, not all.**
  Enclosing every scan collapses DROW's stage 2 (30.17%), since DROW's val recording is open; at half it gains 7.77 pp.
  The probability was fixed before any run, not tuned.

**Stage 3, the memory.**

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **out-of-fold candidates** -- each training recording's candidates from a stage 2 that never saw it | `--fold-stage2 <fold 0> <fold 1>` | **on**, by recording | **on**, by day | **on**, by index | **on**, by index | stage 2 fits its training recordings much harder than its test ones | FROG 87.37% against an in-fold 86.11%; JRDB 77.57% against 72.87% in fold; DROW ties (75.09 / 75.06%) |
| stage 2's decoder features in the memory's input | `--candidate-features` | off | off | off | off | not found | a fold network's decoder features are not the full network's, so a memory that reads them must be tested on a fold network |
| slot count | `--slots` | 64 | 64 | 64 | 64 | -- | 64 against 256 ties on all three datasets (FROG 87.54 / 87.37%, JRDB 77.32 / 77.57%, DROW 75.48 / 75.09%); the memory phase 5.94 -> 4.23 ms on DROW |
| **training floor** | `--min-epochs 45` (default 5) | off | **on** | **on** | **on** | val is one or a few recordings, which stop stage 3 at its first epochs | JRDB in fold 70.66 -> 72.87% (best at epoch 40, stopped at 1 without it); DROW's stage 3s stopped at epochs 8-9 |
| **the full circle with the loss in a window** -- the memory fed every beam's candidates while its loss reads only the labelled window | the Sixth-Sense recipe | n/a | n/a | n/a | **on** | the training labels cover a moving part of the scan | Sixth-Sense: gains on eight readings of nine at under half the crop-trained memory's seed spread ([`RESEARCH.md`](RESEARCH.md) section 6.5) |
| chunk length | `--chunk-s 10` | 10 s | 10 s | 10 s | 10 s | -- | DROW at 35 s ties (65.18 against 65.76%) at 4.8x the training time |
| inclusive memory -- every class's candidates enter the memory, which reads each one's class beside score and place and rescores it against labels of its own class | `--inclusive` | n/a | off | n/a | n/a | a deployment that needs every class, at a cost to persons | DROW, one seed: persons 72.60% against 75.48% (-2.88 pp), but wheelchairs 77.53 -> 82.75% and walkers 47.46 -> 70.64% over their candidates |

#### The condition: test places unseen in training

**When to switch on the per-beam norm, kernel 5, and the synthetic room or the transplant**: when the deployment's places are not in the training recordings.
DROW's test runs and JRDB's test sequences were recorded in places no training recording covers, and both gain; FROG trains and tests in one museum, and there the same parts cost 0.5-1.8 pp.

**It is a property of the deployment, not a statistic of the scans.**
A user decides it by asking whether the robot will run where its training data was recorded.
Every scan statistic tried as a cheaper test failed to separate the datasets:

| candidate property | test that ruled it out |
| --- | --- |
| a train / test shift in scan geometry (median return) | on DROW `geometry-balanced` the shift is FROG's (10.1% of test under train's 10th percentile, against 8.7-10.6%), and the per-beam norm still gains 6.7 pp |
| sparse supervision | FROG trained on DROW's annotation pattern: the per-beam norm -2.80 pp |
| angular resolution | FROG at DROW's 0.5 deg: -1.48 pp |
| look-alikes, or sparse crowding | JRDB has neither (7.5 seen people a frame, one class) and gains 5.7 pp |

**There is no threshold.**
Two datasets on one side and one on the other fix a direction, not a cut-off, and a deployment partly in its training venue has no measured answer.
Sixth-Sense is the nearest measured case: its test room is in training, but its full-circle reading is not the crop training saw, and there the parts lose 2.9 pp on the crop and win 3.2 pp outside the camera's window ([`RESEARCH.md`](RESEARCH.md) section 6.5).
**When in doubt, switching the parts on is the cheaper mistake**: where they are not needed they cost 0.5-1.8 pp (FROG), and where they are needed, leaving them off costs 6-11 pp (DROW, JRDB).

---

## 5. Values and results per dataset

Person AP at 0.5 m on every annotated test frame, mean +- sample sd over seeds; the whole detector is each seed's calibrated memory on its own stage 2.
Speeds are the CPU median and 99th percentile on four threads at batch 1, over every seed of the row, from the comparison table's one session ([`COMPARISON.md`](COMPARISON.md), "How the speed was taken").

| dataset, split | seeds | stage 2 alone | whole detector | the memory's gain | CPU median / p99 | scan period |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FROG, published | 3 | 82.79 +- 0.10% | **87.56 +- 0.11%** | +4.77 pp | 10.55 / 13.12 ms | 25.0 ms |
| FROG, `balanced` | 3 | 77.97 +- 0.20% | **83.75 +- 0.37%** | +5.77 pp | 9.18 / 11.77 ms | 25.0 ms |
| DROW, published, with the range paste | 5 | 63.19 +- 1.36% | **76.67 +- 1.06%** | +13.48 pp | 8.58 / 10.33 ms | 78.7 ms |
| DROW, published, without it | 5 | 57.96 +- 2.10% | 73.48 +- 2.61% | +15.52 pp | the same network | 78.7 ms |
| DROW, `balanced`, with the range paste | 3 | 62.78 +- 2.60% | **75.77 +- 2.84%** | +12.99 pp | 8.52 / 10.63 ms | 78.7 ms |
| JRDB, DR-SPAAM's test, val held out | 3 | 71.25 +- 1.09% | **76.03 +- 1.01%** | +4.78 pp | 14.48 / 17.00 ms | 66.7 ms |
| Sixth-Sense, published, the full circle | 3 | 69.36 +- 2.77% | **74.50 +- 4.11%** | +5.14 +- 2.49 pp | 10.81 ms median | 100 ms |
| Sixth-Sense, `balanced`, the full circle | 3 | 68.29 +- 0.69% | **75.71 +- 1.04%** | +7.42 +- 0.54 pp | 10.90 ms median | 100 ms |
| Sixth-Sense, `geometry-balanced`, the camera's view | 3 | 74.58 +- 0.71% | **79.16 +- 0.56%** | +4.58 +- 0.83 pp | 10.90 ms median | 100 ms |

The splits are described in [`RESEARCH.md`](RESEARCH.md) section 3.
The range paste is training-only, so it leaves the network and its speed unchanged.

### 5.1 FROG

**The architecture's own values, fitted on FROG `official`; other datasets have their own sections.**

| parameter | value | basis |
| --- | --- | --- |
| beams `N` / field of view | 720 / 180° | dataset |
| `max_range_m` | 10.0 | dataset: FROG is annotated to 10 m |
| stage-2 channels | (32, 64, 128) | a tie against wider and narrower widths |
| kernel / expansion / blocks | 7 / 4 / (2, 2, 2) | ties |
| normalisation | scan-wide, `GroupNorm(1, C)` | section 3.2 |
| whole-scan aggregator | off | a tie, and 16,384 parameters saved |
| beam target `--label-sigma-m` | 0.3 m | +0.69 pp over the hard target at three seeds |
| label radius | 0.6 m | inherited from DR-SPAAM's wheelchair radius and never swept; its persons get 0.35 m |
| decoder / merge radius | `nms-mean` / 0.5 m | a flat optimum |
| stage-2 weights | the recipe's averaging windows | -- |
| slot capacity `K` | 64 | ties 256 |
| stage-3 candidates | out of fold, two folds by recording, score and place only | +1.26 pp over in fold with features |
| slot-state `dim` | 64 | a tie with 128, and 28% less CPU in the memory |
| heads | 4 | a tie |
| recurrence | minGRU | a tie with GRU and a selective recurrence; citable |
| `sigma_m` / `gate_m` | 0.6 m / 0.6 m | -- |
| `fade_time_s` / `gain` | 10 s / 0.1 | trained, they reach 8.94 s and 0.085 and tie |
| frame | room | +1.31 pp over the sensor frame |
| chunk length | 10 s, no curriculum | the curriculum ties and costs 24% more time |

**FROG `official`, three seeds**: **87.56 +- 0.11%** whole (87.54 / 87.68 / 87.47) over stage 2's 82.79 +- 0.10% (82.76 / 82.70 / 82.90), the memory's gain +4.77 pp; AP at 0.3 m 86.44%.
At the calibrated operating threshold, FROG `transferred`'s 72,533 person-free frames hold **0.353 +- 0.022** detections each, against stage 2's 1.639, and 22.0% of them hold any.
CPU 10.55 ms median and 13.12 ms at p99 against the 25 ms period: stage 2 6.52, decoding 1.48 and the memory 2.57 ms; the GPU reads 11.89 ms.

**FROG `balanced`, three seeds**: the same values, transferred rather than re-tuned, since `balanced` re-deals the same six recordings of the same venue and changes only each split's composition.
The whole detector reads 83.75 +- 0.37%, stage 2 77.97 +- 0.20%, the memory's gain +5.77 +- 0.53 pp.
On its test's 21,149 person-free frames the memory leaves 8.30 +- 0.56 detections a second at the 0.5 threshold, against stage 2's 56.45 +- 7.14.
A `balanced` figure is not comparable with an `official` one: a fifth of its test frames hold nobody and can only cost precision.

### 5.2 DROW

**DROW is the FROG architecture with five plug-ins on**: the per-beam norm, kernel 5 and the softmax head, and three training-only levers, the transplant, beam roll and densified bursts; the range paste is its drop-in.
Everything else is section 5.1's value.

| parameter | DROW | FROG (5.1) | basis |
| --- | --- | --- | --- |
| beams / field of view | 450 / 225 deg, 0.5 deg apart | 720 / 180 deg | dataset |
| rate / annotation | 12.7 Hz; every 5th scan, in 7.5 s bursts 24 s apart | 40 Hz, every scan | dataset |
| `max_range_m` | **29.99 m** -- a missing return reads 29.96-29.99 m | 10 m | dataset: 7.3% of DROW's labels are past 10 m |
| label radii | **0.35 / 0.6 / 0.4 m** -- person, wheelchair, walker | 0.6 m | DROW's own; a 0.6 m person disk reaches into another class on 12-18% of its beams |
| block normalisation / kernel | **per beam / 5** | scan-wide / 7 | plug-ins (4.1) |
| head | **softmax over three classes** | binary | plug-in: as many wheelchairs as people on test |
| training partition | **`official-densified`** | `official` | plug-in |
| geometry | **transplant 0.5** (1,824 donors on the densified partition) | none | plug-in |
| beam roll | **30 deg** | none | plug-in |
| range paste | **0.5** | none | plug-in |
| merge radius | person **0.5**, wheelchair **1.0**, walker **1.2 m**, nothing across classes | 0.5 m | chosen on val; person candidates unchanged |
| stage-2 weights | **val chooses**: the val-best checkpoint on every combined run | the recipe's average | DROW peaks at epochs 5.5-10.5, past every recipe window |
| stage-3 candidates | out of fold, two folds by calendar day | out of fold, by recording | -- |
| training floor | **45 epochs** | 5 | plug-in; val is one recording (71% of its people) |
| the rest of stage 3 | as FROG | -- | inherited; 35 s chunks tie |

**DROW's published split, five seeds with the range paste**: **76.67 +- 1.06%** whole (77.25 / 78.08 / 75.30 / 76.13 / 76.59) and 63.19 +- 1.36% at stage 2; AP at 0.3 m 67.63%.
Without the paste: 73.48 +- 2.61% whole (75.48 / 75.93 / 71.81 / 74.41 / 69.79) and 57.96 +- 2.10% at stage 2.
**DROW `balanced`, three seeds with the paste**: 75.77 +- 2.84% whole (72.56 / 77.93 / 76.82) and 62.78 +- 2.60% at stage 2; one seed without it reads 75.91%.

The other classes are read at stage 2, since the memory takes person candidates only:

| DROW, stage 2 | pedestrian | wheelchair | walker | any class |
| --- | ---: | ---: | ---: | ---: |
| published split, 5 seeds, with the range paste | 63.19% | 80.99% | 55.63%, 581 test walkers | not read |
| published split, 5 seeds, without it | 57.96% | 77.63% | 45.83%, 581 test walkers | 67.83% |
| `balanced`, 3 seeds, with the range paste | 62.78 +- 2.60% | 70.83 +- 3.66% | 20.51 +- 4.41%, 390 test walkers | 70.01 +- 3.02% |
| `balanced`, 1 seed, without it | 60.27% | 69.55% | 7.64%, 390 test walkers | 67.99% |

What the walker figures measure is how near a split's walkers are, not the class ([`RESEARCH.md`](RESEARCH.md) section 6.3).

### 5.3 JRDB

**JRDB is the FROG architecture with the per-beam norm, kernel 5, the synthetic room and circular padding on.**
It has one class, so the softmax head does not apply; it has no annotated empty training scan, so the transplant has no donors; and its scans are full circles, so beam roll ties.

| parameter | JRDB | FROG (5.1) | basis |
| --- | --- | --- | --- |
| beams / field of view | **1,091 / 360 deg** -- two lasers merged by DR-SPAAM's code | 720 / 180 deg | dataset |
| rate / annotation | 15.0 Hz, every scan | 40 Hz, every scan | dataset |
| `max_range_m` | **25 m** | 10 m | dataset |
| label radius | **0.4 m**, person only | 0.6 m | DR-SPAAM's JRDB radius |
| split | DR-SPAAM's test, a held-out part of the 2019 training split, the only one with the 2D lasers; val is three held-out training recordings | -- | DR-SPAAM's released code chose its checkpoint on test; this one does not |
| scoring | DR-SPAAM's visibility rule: labels with more than five returns within 0.4 m of their centre | -- | -- |
| block normalisation / kernel | **per beam / 5** | scan-wide / 7 | plug-ins (4.1) |
| geometry | **synthetic room 0.5** | none | plug-in |
| circular padding | **on** | -- | plug-in |
| stage-2 weights | the val-best checkpoint | the recipe's average | val's averaging choice changes nothing on JRDB |
| DR-SPAAM's training targets (`--ignore-unseen-m`) | off | -- | they cost about ten points |
| stage-3 candidates | out of fold, two folds by index | out of fold, by recording | +4.70 pp over in fold |
| training floor | **45 epochs** | 5 | plug-in; val is three recordings |
| the rest of stage 3 | as FROG | -- | inherited |

**Three seeds**: **76.03 +- 1.01%** whole (75.58 / 75.32 / 77.19) and 71.25 +- 1.09% at stage 2; AP at 0.3 m 71.22%.
On a 10 cm knee-height slice of JRDB's 3D cloud, the input Li2Former's JRDB figure is read on, one seed of the same recipe reads 78.01%.

**Identity**, JRDB being the one dataset that labels it, each tracker at its own val peak-F1 threshold and through its own val-chosen gallery:

| JRDB test | IDF1 | ID switches | time on target | MOTA |
| --- | ---: | ---: | ---: | ---: |
| the memory's slot identities, seed 0 | 46.46% | 850 | 21.4% | 41.7% |
| **the same, through the gallery**, seed 0 | **50.13%** | **483** | **28.4%** | 42.2% |
| SORT on stage 2's candidates, through its own gallery (0.3 m, 3 s), seed 0 | 51.71% | 359 | 26.2% | 34.2% |
| **the memory through the gallery, three seeds** | **51.08 +- 1.49%** | -- | -- | **42.83%** |
| SORT through its gallery, three seeds | 50.84 +- 0.36% | -- | -- | 34.69% |

Time on target is LoPF's: the share of each person's frames on which they carry the identity they were first given.
**A tie on identity, with the memory ahead on detection**: with both trackers galleried, what separates them is mostly what each one reports, not how it links it.

### 5.4 Sixth-Sense

**Sixth-Sense is JRDB's configuration, trained on a camera's crop and read round the full circle.**
Its public recording (Arreghini et al., Zenodo 10.5281/zenodo.14936069) fuses two planar lasers, at 95 and 329 mm, into one 360-ray scan at 1 deg and 10 Hz.
Its training labels come from an RGB-D body tracker on the robot's head camera and exist only inside the camera's view, which moves as the head pans; its test labels come from OptiTrack over the full circle, on one recording.
So stage 2 trains on the 64 rays about the camera's axis, never on an unlabelled beam, and the same weights, wrapped circularly, are read on all 360.
**The memory is fed the full circle**, with its loss kept inside the camera's view, where the training labels are.

| parameter | Sixth-Sense | JRDB (5.3) | basis |
| --- | --- | --- | --- |
| beams / field of view | training: the camera's 64 rays, 1 deg apart; reading: 360 / 360 deg | 1,091 / 360 deg | dataset: labels exist only in the camera's view |
| rate / annotation | 10 Hz, every scan | 15 Hz, every scan | dataset |
| labels | training and val: the body tracker, inside the camera's view; test: OptiTrack, full circle (2.38 people a frame) | the 2D lasers' visible labels | dataset |
| `max_range_m` | **10 m** | 25 m | the fused scan's own |
| label radius | 0.4 m | 0.4 m | JRDB's |
| split | the authors' released model's: train seven `corridor` recordings, `break_area` 17:17, `lab` 01-28; val `break_area` 17:35; test `lab` 01-29, 8,335 frames, its first 140 s unscored for a frozen laser | -- | their released model is then scored on a recording it never saw |
| block normalisation / kernel / geometry | per beam / 5 / synthetic room 0.5 | the same | JRDB's recipe; at one seed it leads the FROG stage 2 by 6.0 pp end to end |
| circular padding | **off in training**, an open arc; **on at inference** on the full circle (`stamp_circular.py`) | on | a tie (+0.32 pp), adopted under the full-circle rule |
| range paste | recommended | off | plug-in (4.1) |
| stage 3's input | the full circle's candidates, its loss inside the camera's window | the full scan | plug-in (4.1) |
| stage 3 | out of fold by index, 64 slots, 45-epoch floor | the same | JRDB's |

**The published split, three seeds, the test's frozen rows unscored**:

| view of the test | stage 2 alone | whole detector | the memory's gain |
| --- | ---: | ---: | ---: |
| the full circle, OptiTrack | 69.36 +- 2.77% | **74.50 +- 4.11%** | +5.14 +- 2.49 pp |
| inside the camera's view, OptiTrack | 56.62 +- 2.59% | 58.99 +- 4.40% | +2.37 +- 2.46 pp |
| inside the camera's view, the body tracker's labels | 71.79 +- 2.48% | 76.12 +- 3.61% | +4.34 +- 2.66 pp |

It costs 10.81 ms a scan on four CPU threads; at the 99th percentile it takes 12% of the 100 ms scan period.
`geometry-balanced`'s test is not all OptiTrack recordings, so it is read inside the camera's view against the body tracker's labels, and does not compare with the published split's full-circle figure.

---

## 6. Cost

**Parameters**: stage 2 960,323 and stage 3 43,714, about a million in all; the slots are state, not parameters, so the stage-3 count does not depend on `K`.
**State carried between frames**: 64 slots of 75 numbers each, a 64-wide learned state and eleven bookkeeping values, about 19 KB as float32.
Stage 2 keeps nothing between frames.

| part | cost per frame |
| --- | --- |
| stage 1 | O(N) |
| stage 2 | O(N · C² · L), independent of how long the memory reaches |
| decoding | O(N log N) |
| stage 3 | O(K · P) matching + O(K · D²) recurrence + O(P · K · D) recall |

With `N` beams, `C` channels, `L` layers, `K` slots, `P` candidates and `D` the slot width.
**Nothing grows with the length of a recording**, which is what lets the memory reach tens of seconds at a constant cost.

**Measured on FROG** (section 5.1): 10.55 ms median and 13.12 ms at p99 on four CPU threads at batch 1, 42% and 52% of the 25 ms period; stage 2 6.52 ms, decoding 1.48 and the memory 2.57.
**A GPU is no faster at batch 1** (11.89 ms in the same session), because one scan leaves it waiting on kernel launches; the CPU figure is the one that decides a deployment.
On DROW, JRDB and Sixth-Sense, whose scans arrive more slowly, the 99th percentile is 13%, 25% and 12% of the scan period.

---

## 7. Training: the script, its defaults, and the files it writes

**One script trains both stages**: `utils/train_takheliped.py`, run from `utils/`.
`train.py` and `evaluate.py` are the cutout detectors' and do not train or score TAKHeLiPeD.
Each run writes into its own `--out-dir`; by convention that is `checkpoints_three_horizon/<name>_s<seed>/`, a directory name kept from the detector's working name because every stage-3 checkpoint stores its stage 2's absolute path.
The `utils/queue_*.py` scripts spell out every recipe flag for flag.

### 7.1 The modes

| mode | what it does | needs |
| --- | --- | --- |
| `step2` | stages 1-2: single annotated frames, DROW's head loss, the checkpoint chosen on val AP, every annotated test frame scored | the dataset |
| `average_checkpoints.py <run>` | stage 2's weight averaging over the run's periodic checkpoints; `--val-chosen` lets val pick among the val-best checkpoint, the recipe's windows and windows centred on the run's peak | `step2 --checkpoint-every 0.25` |
| `step3a --stage2 <ckpt>` | stage 3: the candidates decoded once and cached, the recordings played as parallel streams in chunks, chosen on val AP over warmed-up windows, the whole detector scored on test | a stage-2 checkpoint |
| `score --stage2 <ckpt> --memory <ckpt>` | scores a finished pair on another split, stride, partition or range | both checkpoints |
| `step1`, `step3b`, `step4` | research modes: the memory on LFE-Peaks candidates, a prior fed back into stage 2, a slot-count replay | -- |

`calibrate_rescore.py` fits the temperature and bias of section 3.5 on val and writes them into the stage-3 checkpoint.
`tracking_baselines.py latency --device cpu --threads 4` is the CPU timing protocol.

`merge_radius_sweep.py --stage2 <ckpt> --stamp <fold ckpts>` chooses stage 2's decode on val: a merge radius per class, then a radius across classes.
Where val moves off the default (0.5 m, nothing across classes), it writes copies of the full and fold networks that decode that way, `step2_calibration.<source>.merge-<radii>-x<cross>.pth`, and stage 3 is trained on those copies.
Every reader of candidates decodes a stamped copy its own way, under its own cache key.

### 7.2 Defaults and the flags that matter

**Defaults are the simplest model**: the FROG stage 2 and the adopted memory (64 slots, no decoder features), with every plug-in of section 4.1 off.
One default is FROG's and must be overridden elsewhere: `--max-range-m 10`, which shapes the network, so stage 3 reads it from the stage-2 checkpoint and refuses the flag.
Queue scripts written before 2026-11-25 pin the old stage-3 defaults (`run_queue.OLD_STAGE3_DEFAULTS`, `--slots 256 --candidate-features`), so they still run the commands they ran.
A checkpoint loads as it was trained, whichever flags it stored.

| flag | default | used | meaning |
| --- | --- | --- | --- |
| `--dataset` | `frog` | `drow`, `jrdb`, `sixth-sense` (`sixth-sense-circle` scores only) | the recording source; stored in every checkpoint |
| `--frog-mode` | `official` | DROW `official-densified` | the partition (FROG `official` / `transferred` / `balanced`, DROW `official` / `geometry-balanced` / `geometry-shifted` / `official-densified`, Sixth-Sense `official` / `balanced` / `geometry-balanced`, each also `-sanitized` / `-stall-unscored` for a stalled laser, `memory/data-model.md`); `evaluate` refuses to mix two |
| `--seed` | 0 | 0-4 | -- |
| `--resume` | off | always in a queue | continue from `<mode>_resume.pth`, written after every evaluation |
| *step2:* `--max-range-m` | 10 | DROW 29.99, JRDB 25, Sixth-Sense 10 | the model's range; a missing or out-of-range return reads as this value |
| `--label-radius` | the dataset's | -- | one radius, or one per class |
| `--label-sigma-m` | 0.3 | -- | the soft Gaussian beam target |
| `--norm` / `--kernel-size` | `scan` / 7 | DROW, JRDB, Sixth-Sense: `position` / 5 | plug-ins |
| `--head` / `--class-norm` | `binary` / `softmax` | DROW `multiclass` | plug-in |
| `--enclose` / `--enclose-shape` / `--transplant` / `--roll-deg` / `--paste` | 0 / `room` / 0 / 0 / 0 | JRDB, Sixth-Sense `--enclose 0.5`; DROW `--transplant 0.5 --roll-deg 30 --paste 0.5` | training-only plug-ins |
| `--field-m`, `--temporal-span-s`, `--aggregator` | off | off | screened and not adopted |
| `--circular` | off | JRDB | a full-circle scan read as a circle (stored, refused off a full circle); Sixth-Sense's crop-trained weights are wrapped for the full circle by `stamp_circular.py` |
| `--batch-attention` / `--afm` | off | off | screened and not adopted |
| `--checkpoint-every` | 0 | 0.25 | periodic checkpoints, which averaging needs |
| `--max-epochs` / `--patience` / `--min-epochs` | 20 / 12 evaluations / 2 | -- | evaluations every 0.25 epochs |
| `--fold` / `--folds` / `--fold-by` | 0 / 0 / `index` | 0-1 / 2 / FROG `recording`, DROW `day` | trains a fold network for out-of-fold candidates |
| *step3a:* `--fold-stage2` | none | the two fold networks' checkpoints | out-of-fold candidates |
| `--candidate-features` | off | off | the memory also reads stage 2's decoder features |
| `--inclusive` | off | off | every class's candidates, each one's class read beside score and place |
| `--slots` | 64 | 64 | slot capacity |
| `--min-epochs` / `--patience` / `--max-epochs` | 5 / 8 / 100 | DROW, JRDB, Sixth-Sense `--min-epochs 45` | the training floor |
| `--chunk-s` / `--recurrence` / `--dim` / `--heads` | 10 / `mingru` / 64 / 4 | -- | the adopted memory |
| `--exchange` / `--learned-match` / `--coast` | off | the queues pass `--no-...` explicitly | rejected bookkeeping arms |
| `--room-frame` | on | -- | `--no-room-frame` where there is no odometry |

### 7.3 The weight files

**A checkpoint is a `torch.save`d dict**, loadable with `weights_only=False`.
It stores **its own command line**, so it rebuilds the network it was trained as with no flags passed:

| key | content |
| --- | --- |
| `model` | the `state_dict` |
| `args` | every flag of the producing run, **as strings** (`{flag: str(value)}`), plus `classes`, the head's class count |
| `dataset`, `frog_mode`, `beam_stride` | where it was trained, so a scorer refuses the wrong data |
| `epoch`, `val` | when it was saved and its val metrics |
| `chunk_s` | stage 3 only: the chunk-length stage it was saved in |
| `calibration` | stage 3 only, optional: `{temperature, bias}` from `calibrate_rescore.py`; absent means the identity |

`network_shape(args)` reads back the stage-2 keys that change which weights exist or what the input means:

- range: `max_range_m`
- input: `input_features`, `gather_width_m`, `gather_samples`
- network: `channels`, `block`, `aggregator`, `kernel_size`, `expansion`, `blocks`, `bottleneck_blocks`, `local_level`, `norm`, `field_m`, `temporal_lags`
- head: `vote_frame`, `head`, `class_norm`, `classes`
- decode, not shape: `merge_radii_m`, `cross_class_m`, present once stamped (`decode_settings`)

A key missing from an older checkpoint falls back to the constructor's default.
`object_memory(checkpoint, ...)` does the same for stage 3: the slot count, the rescoring arms, the frame and the calibration, whether the memory reads decoder features (`candidate_features`, or the older `no_candidate_features`), and whether it is inclusive (`inclusive`, `memory_classes`).
**A stage-3 checkpoint does not contain its stage 2.**
It names it in `args["stage2"]`, and the two are loaded as a pair.

| file, in the run directory | written by | what it is |
| --- | --- | --- |
| `step2_calibration.best.pth` | `step2` | the val-best stage 2 |
| `step2_calibration.epoch<E>.pth` | `step2 --checkpoint-every` | periodic checkpoints, kept whatever they score |
| `step2_calibration.last.pth` | `step2 --select last` | the last weights, DR-SPAAM's protocol |
| `step2_calibration.averaged.pth`, `averaging.json` | `average_checkpoints.py` | the recipe's average and its val ranking |
| `step2_calibration.val_chosen.pth`, `averaging.val_chosen.json` | `average_checkpoints.py --val-chosen` | val's pick, which may be the unaveraged best |
| `step2_calibration.<source>.merge-<radii>-x<cross>.pth` | `merge_radius_sweep.py` | the same weights, with the decode val chose stored as `merge_radii_m` and `cross_class_m` in its `args` |
| `step3a_object_memory.best.pth` | `step3a` | the val-best memory, the one scored and shipped |
| `step3a_object_memory.<chunk>s.best.pth` | `step3a` | the best within one chunk-length stage |
| `step2_results.json`, `step3a_results.json` | each mode | the training history and the test scores |
| `step2_resume.pth`, `step3a_resume.pth` | each mode | the whole training state, for `--resume` |
| `step3a_nan.pth` | `step3a` | the chunk and weights at a non-finite step, for diagnosis |

**Candidate caches** live in `utils/.takheliped_cache/`, one pickle per stage-2 checkpoint, split and decode.
The key carries the checkpoint's modification time, so a retrained stage 2 never reads a stale cache.
They are derived data, rebuilt on demand, about 2.4 GB per DROW stage 2.

**A release is not `.pth` files**, since loading a pickle runs code.
`export_weights.py` writes each stage 2 + stage 3 pair as `<name>.stage2.safetensors`, `<name>.stage3.safetensors` and `<name>.json`.
The JSON carries both checkpoints' stored `args` (so the shape keys, the stamped decode and the slot count), the memory's calibration, the dataset, the epochs, the source paths relative to the repository, the flags its test was read with, its dataset's licence and each file's SHA-256.
`load_pair(<name>.json)` rebuilds both networks with neither pickle nor a dataset.
`export_weights.py --restore <release>` goes the other way, writing every pair back as the two `.pth` checkpoints it was exported from, at their own paths, for the scripts that read a checkpoint by path.
Fold networks are not exported; the recipe regenerates them.
`export_weights.py --all --zip` collects every seed of every dataset and every sub-row's three seeds, marks the median-val seed of each group as recommended, and writes them to `weights_archive/<release>/` with an `index.json`, a `MANIFEST.md` and a ZIP beside them.
**The current release is `phase4-2026-12-20`**, named after the multi-seed training of the final design, the fourth phase of the project's plan, and holding 26 pairs in 101 MB; `weights_archive/` is gitignored, and no release is published until each dataset's licence is checked.

Weights trained on a dataset inherit its licence, as read on 2026-12-04 and written into every exported JSON:

| dataset | licence | source |
| --- | --- | --- |
| DROW | CC BY-NC-SA 3.0 | its authors' README |
| JRDB | CC BY-NC-SA 3.0 | a secondary source; Monash's own terms still to read |
| Sixth-Sense | CC BY 4.0 | the Zenodo record's Rights field |
| FROG | none stated on its dataset page | its benchmark repository not yet read; nothing trained on it is published without its authors' word |

So weights trained on DROW or JRDB would be released non-commercial and share-alike, and FROG's wait on its authors.
