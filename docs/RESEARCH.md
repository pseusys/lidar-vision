# Full-Scan, Non-Recursive Convolutional Architectures for 2D LiDAR Person Detection

> Formalized research statement and literature review for this repository. For a client-facing overview, see the [top-level README](../README.md); for a map of the codebase, see [AGENTS.md](../AGENTS.md).

> **This document's title names the earlier line of work, not the current one.**
> Since 2026-09-14 the project's contribution is **TAKHeLiPeD** — **T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector), *TA-KHé-Li-PeD*, called *the three-horizon detector* in everything written before 2026-09-23 — which deliberately lifts constraint 1 of §2 in favour of an object-level recurrent memory, and holds the current result (83.3% AP on FROG against DR-SPAAM's published 75.6%; [`../memory/performance-log.md`](../memory/performance-log.md)).
> Its design is [`PROPOSAL.md`](PROPOSAL.md) and the measurements it is argued from are [`PAPER.md`](PAPER.md).
> **What stays authoritative here**: §1 (the problem and the metric), §3 (the published baselines and the fidelity audit against each paper), §4 (preprocessing), §7 (related work). §2's constraints, §5's three architectures and §6's design history are kept as provenance — every accuracy number they carried is retracted (`../memory/performance-log.md`). Rewriting this document around TAKHeLiPeD is [`../TODO.md`](../TODO.md) §A.

---

## 1. Problem Statement

A mobile robot carries a 2D lidar scanner mounted at leg height (~40 cm off the ground). The scanner rotates in a horizontal plane and produces a single array of **N range measurements** per timestep — one distance value `r_i` for each beam angle `φ_i`, uniformly distributed across the sensor's field of view (DROW: N ≈ 450 beams at 0.5° spacing; FROG: N = 720 beams at 0.25° spacing over 180°; JRDB: N = 541 beams at 0.5° spacing over a 270° FoV).

The task is **beam-level classification with spatial vote regression**: for every beam `i` in every scan, predict:
1. A probability over four classes: background, wheelchair (wc), walker (wa), person/pedestrian (wp)
2. A 2D vote offset `(dx, dy)` in the sensor frame pointing toward the nearest annotation centre

Post-processing clusters the vote targets from all beams that voted "positive" into discrete person/wheelchair/walker detections (Gaussian-smoothed accumulator + peak detection), avoiding the need to predict the exact count of people.

### Key challenges

| Challenge | Description |
|---|---|
| **Scale variance** | A person at 2 m subtends ~12 beams; the same person at 8 m subtends ~3 beams |
| **Sparse targets** | People occupy <5 % of beams in a typical indoor scan |
| **Angular ambiguity** | The sensor measures range, not shape; a thin pole and a leg look similar locally |
| **Temporal drift** | The robot moves between scans, so consecutive scans are in different frames |
| **Class imbalance** | Background beams outnumber positive beams by ~20:1 |

### Evaluation metric

The standard metric is **Average Precision (AP)** at a matching radius of 0.5 m in Cartesian space, computed separately per class. Literature numbers quoted below use the DROW test set as the reference benchmark unless stated otherwise.

## 2. Goal

Existing learned 2D-LiDAR person detectors (DROW, DR-SPAAM, Li2Former) all rely on a **cutout**: a fixed-size polar window extracted around each beam, processed independently by a per-beam CNN. The cutout was a reasonable choice when these methods were designed (it gives trivial per-beam parallelism and a small, fixed input size), but it hardcodes the spatial context a beam can see and discards everything outside the window.

**This research asks: can a CNN that processes the *entire* scan at once — with no cutout, no per-beam windowing, no hand-set spatial extent — match or exceed cutout-based detectors' accuracy, while removing that fixed-window assumption?**

Three further constraints, made deliberately and stated up front so every later design choice is explainable against them:

1. **Non-recursive only.** Every architecture is built exclusively from CNN and TCN layers (plus pooling/norm/linear "glue") — no RNN/GRU/LSTM, no attention. This is an efficiency choice: it's the architectural feature expected to be the actual winning point against Li2Former (a temporal-Transformer cutout detector with O(N_beams²)/O(T²)-flavoured cost) and against any recurrent design — feed-forward, fully parallel layers are cheaper to run and trivially batchable.
2. **Raw input, no preprocessing.** Architectures consume the raw scan — angle (implicit in beam index) and distance only. No cutout and no conversion to Cartesian `(x, y)`. This is a bigger departure from prior work than it looks: DROW, DR-SPAAM, and this project's own earlier full-scan designs all rotate historical scans into the current frame using odometry before doing anything else (Section 3.2). Dropping the Cartesian conversion turns the `T`-frame window into a trivial rotating buffer at inference time — see Section 6.1.
3. **Compare against the cutout-based research.** All of the above is benchmarked against DROW, DR-SPAAM, and Li2Former, on the same datasets and the same evaluation pipeline (Section 8).

> **Lifted for one model, 2026-09-14.** The three-memory architecture (`docs/PROPOSAL.md`) lifts constraint 1 for an object-level recurrent memory confined to its slots, and constraint 2 in favour of beam-local Cartesian input, as settled with the owner on measurements made after these constraints were written. `SpaceTimeCNN`, `FullScanTCN` and `TemporalUNet` keep both constraints.

Concretely, this research proposes **three** architectures (Section 5): a joint space-time CNN, a TCN-then-CNN fusion, and a temporal U-Net — see Section 6 for why three, not two.

### 2.1 Provenance: replicated vs. novel

Every detector this repo trains or evaluates falls into exactly one of three provenance categories. This distinction matters for how to read any accuracy number produced by this codebase: a "replicated" score is a reproduction of a published result, a "novel" score is this project's own claim.

| Detector | Category | Evidence |
|---|---|---|
| `DrowDetector` | **Replicated — official weights** | Architecture is a direct port of the official DROW notebook release; loads the official checkpoint `final-WNet3xLF2p-T5-odom.rot-trainval-50ep.pth.tar` (`library/setup.py`) via `load_state_dict`, which only succeeds because the layer shapes match the original bit-for-bit. |
| `DrSpaamDetector` | **Replicated — official weights** | Module docstring states the code matches "the official SpatialDROW implementation"; module structure is deliberately nested to load the official checkpoint `dr_spaam_e40.pth` exactly. |
| `LFEPeaksDetector` / `LFEPPNDetector` | **Replicated — official weights (ONNX)** | Loads the authors' own exported ONNX models (`LFE-Peaks.onnx`, `LFE-PPN.onnx`, hosted at `robotics.upo.es/~famozur/onnx/`) via `onnxruntime.InferenceSession` — genuine published-model inference, not a reimplementation. |
| `Li2FormerDetector` / `OfficialLi2FormerDetector` | **Two classes: ours from the paper's prose, and the authors' own code -- GPL-3.0, no weights, no recipe** | **Corrected 2026-11-01: official code does exist** (`ai-winter/Li2Former-v1`), downloaded rather than vendored, and `OfficialLi2FormerDetector` wraps it; Section 3.3.1. `Li2FormerDetector` was written from the paper's description before that repository was found and **is not Li2Former** -- one temporal encoder layer, no cross-beam path -- so nothing measured from it may fill a Li2Former row. Their tree ships **no weights and no training recipe**, so any AP reported for the official class is a reproduction attempt under *this project's* recipe, not a confirmed match to their reported 0.764 (DROW) / 0.814 (JRDB). |
| `AlgorithmicDetector` | **Prof. O. Aycard's classical algorithm, ported — not this work, and not from any of the SOTA papers compared here** | The algorithm is **due to prof. O. Aycard**, whose C++ implementation (`cpp_core/sources/detector.cpp`, header comment "Person detector using 2 lidar data / Written by O. Aycard") is what this repo builds and calls; **it must be credited to him in any write-up, and only the pybind11 binding, the Python wrapper and the evaluation harness around it are this project's**. It is a distinct two-tier leg+chest clustering/tracking algorithm — not Pantofaru's ROS `leg_detector`, not Arras et al., not Leigh et al. (Section 2.2) — included as this repo's non-learned reference point rather than as a port of any baseline used by DROW/DR-SPAAM/Li2Former/FROG. A formal bibliographic reference for it is still to be obtained from the author (`../TODO.md` §A). |
| `SpaceTimeCNNDetector`, `FullScanTCNDetector`, `TemporalUNetDetector` | **Novel — proposed by this work** | No prior paper describes these architectures, so no official weights could exist; each must be trained locally. Individual sub-components (SE blocks, Inception-style branching, causal TCN, U-Net skip connections) are explicitly credited to their originating papers in the code (Section 5), but the overall architectures and their combination are this project's own design. |

### 2.1.1 Fidelity audit: how precisely is "replicated" replicated?

The categories above are the right level of description, but "replicated" is not automatically "pixel-perfect" — every replicated/reimplemented detector was audited line-by-line against its official source (code where public, paper text otherwise). Findings, most severe first:

- **`LFEPeaksDetector` / `LFEPPNDetector` — one functional deviation found and fixed, one remaining.**
  - ~~**LFE-Peaks was missing the paper's centroid-merge/NMS step.**~~ **Fixed.** The FROG paper (§5.2.4) describes finding peaks in the segmentation signal, then merging nearby centroids ("Centroids that are close together are interpreted as legs or part of legs, and merged together into final person detections using a NMS-like process"). `LFEPeaksDetector.detect()` previously reported every raw `find_peaks` hit as its own detection, so a person whose two legs produced two separate peaks would score as two detections instead of one. It now runs the same greedy centroid-merge as `LFEPPNDetector`'s NMS (`_merge_nearby()`, shared by both classes), with a `merge_radius` defaulting to `_PERSON_RADIUS = 0.4 m` — a reasonable value for "same person's leg parts," but not one the paper states explicitly, since it doesn't give an exact radius either.
  - **Cross-dataset zero-padding is still an unverified extrapolation — not fixed, and not straightforward to fix.** The FROG paper only ever evaluates LFE on FROG's own 720-beam scans; it never describes running it on DROW (450 beams, 225° FoV) or JRDB (541 beams, 270° FoV). This repo's zero-padding of shorter scans to 720 (`_pad_to_trained`) is this project's own invention, and it does not resample to FROG's 0.25°/beam angular resolution — so on DROW/JRDB, beam index no longer corresponds to the same physical angle the network was trained on. Treat any DROW/JRDB numbers from LFE as a known-approximate cross-dataset transfer, not a faithful replication (this was already flagged as a caveat in Section 3.4, but the padding scheme itself is now confirmed unverified against the paper, not just "may degrade").
  - ~~The exact input-normalization formula and the LFE-PPN anchor count (31) could not be located in the paper text; the PPN depth-spacing formula in this repo's code omits a `-1` term the paper's formula has (~3% scale difference).~~ **Settled empirically, 2026-09-10, by reading `lfe_ppn.onnx` and scoring the plausible conventions against the published 66.5% AP** (`CHANGELOG.md`): 30 anchors (the model's own output shape), endpoint-inclusive `linspace(0.2, 10.0, 30)` — i.e. the `-1` form is right, 68.1% against the step form's 67.5% — and **both offset channels normalised by their own anchor cell's extent**, which is what the decoder had wrong (raw metres 50.5% against anchor-spacing 65.8-68.5%). Channel 0 of `grid` is already sigmoided inside the graph.

- **`DrowDetector` — matches with one minor preprocessing deviation.** `load_state_dict` is called strict (no `strict=False` anywhere), and the network definition is character-for-character identical to the official `DROWNet3LF2p` (verified directly against `VisualComputingInstitute/DROW`'s `v2/Clean Final* [T=5,net=drow3xLF2p,odom=rot,trainval].ipynb`) — channel progression, kernel sizes, LeakyReLU(0.1), pooling, dropout, weight init, and the T-sum temporal fusion are all identical. The one confirmed deviation: the official `cutout()` uses `cv2.INTER_AREA` (box-filter averaging) when downsampling a window to 48 samples and `cv2.INTER_LINEAR` only when upsampling; this repo's `cutout()` always uses linear interpolation regardless of direction. Since near-range detections typically downsample, this changes the input feature distribution at close range — a real if minor deviation from the original preprocessing (it does not affect weight loading, since it's a data-preparation step, not a model parameter).

- **`DrSpaamDetector` — matches with one training-only deviation.** `load_state_dict` is strict at both call sites, and the conv blocks, spatial-attention formula, published hyperparameters (`alpha=0.5`, `window_size=11`, `N_SAMP=56`, pedestrian-only head), and detection heads all match the official `VisualComputingInstitute/DR-SPAAM-Detector` source exactly. The one confirmed deviation: this repo's training-time forward pass explicitly `.detach()`es the auto-regressive template on all but the last timestep, whereas the official training code back-propagates through the full T-step chain with no detach. This has no effect on inference (loaded weights are identical either way) but means retraining from scratch here would not exactly reproduce the official training dynamics.

- **`TemporalUNetDetector`** — see Section 6.4; the U-Net implementation itself is confirmed correct against the canonical definition, but its relationship to LFE's *actual* backbone needed a correction (below).
- **`SpaceTimeCNNDetector`** and **`FullScanTCNDetector`** — see Sections 5.1 and 5.2; both had at least one inaccurate/overstated literature citation that has been corrected.

**Two of the three were retired on 2026-10-31**: `FullScanTCNDetector` and `TemporalUNetDetector` are gone from the code, last existing at commit `98b0716`. Their sections below stay as written, because this is the design record and the audit of a design does not expire with its implementation. `SpaceTimeCNNDetector` was kept, so Section 6.2's architecture is the only one of the three that can still be run.

### 2.2 SOTA baselines mentioned in the literature but not replicated here

The four papers this research compares against (Sections 3, 7) each report their own baseline comparisons. Collated across all of them, three classical detectors recur that this repo does **not** implement:

| Baseline | Used as a comparison point by | Why not replicated here |
|---|---|---|
| **ROS `leg_detector`** (Pantofaru, ROS package, 2010) — jump-distance leg clustering + random-forest classifier + Kalman-filter tracking, off-the-shelf pretrained model | DROW (IROS 2018), Li2Former (TIM 2024), and FROG (2025) all use it as their weakest baseline | Consistently the lowest-scoring method in every one of those papers' own tables (e.g. FROG Table 4: mAP 15.8 vs. 73+ for DROW3/DR-SPAAM). This repo already carries a non-learned reference point, prof. O. Aycard's `AlgorithmicDetector` (Section 2.1) — replicating a second classical leg-tracker would duplicate that role without adding anything to the actual research question (full-scan vs. cutout **deep** architectures). **Reconsidered and declined 2026-10-11**, on the owner's proposal to prefer it precisely because it is the official, better-maintained ROS answer: see below. |
| **Segment-based detector, Arras et al.** (ICRA 2007) — jump-distance segmentation + boosted-features classifier on hand-crafted geometric features | DROW (IROS 2018), Li2Former (TIM 2024) | No official training code was ever released — even the DROW paper itself had to fall back on a third-party ROS reimplementation (Linder & Breuers et al.) rather than the original. Replicating it here would itself be an unverified reimplementation, several steps removed from the actual paper, for a baseline that isn't part of this project's own architectural question. |
| **Joint leg tracker, Leigh et al.** (ICRA 2015) — Kalman-filter tracker jointly associating pairs of leg clusters into person tracks | DROW (IROS 2018), Li2Former (TIM 2024) | The DROW paper's own evaluation found it stops producing detections beyond ~7 m range and requires per-dataset threshold retuning to be usable at all — a known, paper-acknowledged limitation of the two-leg-assumption approach, not a competitive comparison point for this project's learned-detector research. |
| **PeTra** (Guerrero-Higueras et al., Frontiers in Neurorobotics, 2019) — full 2D U-Net over a 256×256 rasterized occupancy-grid image, with an external leg-pairing post-process | FROG (2025), as its "modern leg-based" baseline | Already discussed as the closest *related* full-scan work in Section 7.2 — but its task framing differs (binary occupancy-grid segmentation, not this project's shared beam-classification-plus-vote-regression head) and it is markedly slower in FROG's own benchmark (~28 ms/scan vs. <2 ms for LFE, ~14 ms for DROW3/DR-SPAAM). A fair replication would need a separate evaluation harness rather than a drop-in addition to the shared pipeline. |

**The `leg_detector` question, reopened and settled 2026-10-11.** The owner asked whether it should *replace* Aycard's
detector rather than merely be skipped, on the reasonable grounds that it is the detector a ROS user would actually reach for
and is better explored and maintained than an algorithm written for one lab. Three findings decided it, and the resolution was
to **cite it rather than measure it**:

1. **It is not the rule-based counterpart it looks like.** `leg_detector` extracts hand-crafted features from laser clusters —
   point count, width, linearity, circularity, boundary regularity — and feeds them to a **trained OpenCV random forest shipped
   with the package**. It is a classical-*ML* baseline. Aycard's detector is the only genuinely rule-based point in this
   comparison, so substituting one for the other would not swap like for like; it would delete a category.
2. **A number for it here would be zero-shot, and this repo has a rule about that.** Its shipped forest was trained on the
   authors' own data at their own sensor height, so a FROG score would be cross-regime transfer reported beside in-domain
   numbers — the exact mixing `AGENTS.md` rule 3 exists to prevent, requiring the caveat restated at every mention.
3. **Obtaining one costs days, not hours.** It is a ROS 1 catkin package, so it means either replaying FROG as `LaserScan`
   messages inside the Docker image and capturing its output, or porting its feature extraction and forest and verifying the
   port against the original. "Maintained" also cuts the other way: ROS 1 is end-of-life and this detector has no ROS 2
   successor in the `people` stack.

So it is named here as the standard ROS answer and as the weakest baseline in three of the four papers this project compares
against, with no row of our own — **revisited only alongside a real-ROS deployment of TAKHeLiPeD**, where its own stack is
available and the comparison would sit in its natural setting instead of being ported into ours.

No other model variants were found published alongside `LFEPeaksDetector`/`LFEPPNDetector`: the FROG paper's own benchmark (Table 4) and the authors' file host (`robotics.upo.es/~famozur/onnx/`) contain exactly these two ONNX exports for the LFE family — `LFE-Peaks.onnx` and `LFE-PPN.onnx`, both already bundled here — alongside unrelated models from the same lab's other projects (object detection, dialogue ontologies), not additional LFE variants.

---

## 3. Previous Research and Baselines

These are already reproduced and runnable in this repo (`train.py --detector drow|drspaam|li2former`, `evaluate.py --lfe-peaks --lfe-ppn`).

### 3.1 DROW — Beyer, Hermans, Leibe (ICRA 2016, IROS 2018)

**Reference:** Beyer, Hermans, Leibe. *DROW: Real-Time Deep Learning-Based Wheelchair Detection in 2-D Range Data*. ICRA 2016 / RA-L 2017 extension. arXiv:1603.02636; 3-class extension (wheelchair/walker/person) in the IROS 2018 paper, arXiv:1804.02463.

> "We present a method to detect, segment, and track multiple people in a 2-D range scan... obtaining state of the art detection results." — abstract

#### Key idea: the cutout

For each beam `i`, a window of `S = 48` neighbouring beam ranges is extracted in polar coordinates and centred on beam `i`. This **cutout** forms a 1D signal of length 48 that encodes the local angular neighbourhood of the beam.

A shared 1D CNN is applied to every cutout independently — beams are processed in parallel with no cross-beam communication during feature extraction. The network has three convolutional blocks followed by two upsampling heads (class logits and vote offset).

#### Temporal aggregation: fixed sum

When using `T` consecutive scans, the per-beam CNN is applied to each timestep independently, producing `T` feature vectors per beam. These are simply **summed** across the time dimension before the detection heads. All timesteps are weighted equally; the network has no way to down-weight a noisy or motion-blurred frame.

```
for each timestep t = 1…T:
    cutout_t[i]  = extract_48_beams(scan_t, beam_i)
    feature_t[i] = CNN(cutout_t[i])          ← no cross-beam communication

feature[i] = Σ_t feature_t[i]               ← fixed sum, equal weights
logit[i], vote[i] = detection_head(feature[i])
```

#### Odometry alignment

Before feature extraction, historical scans are rotated into the current scan's coordinate frame using the robot's odometry (differential rotation Δθ between timesteps). Only rotation is applied — translation is ignored, approximating that the robot has moved little between T consecutive frames.

#### Performance (DROW test set)

| Class | AP |
|---|---|
| Person (wp) | 0.619 |
| Wheelchair (wc) | 0.658 |
| Walker (wa) | 0.520 |

#### Identified weaknesses (motivating this research)

1. **Zero cross-beam communication**: the CNN processes each 48-beam window in complete isolation. Two adjacent beams, each individually ambiguous, cannot reinforce each other's detection.
2. **Fixed temporal weighting**: a scan frame where the person was occluded or the sensor returned a spurious reading contributes equally to the sum.
3. **Fixed receptive field**: the 48-beam cutout is hardcoded; the network cannot look further or closer based on what it sees.
4. **Polar-only representation**: the cutout contains raw range values. The CNN must learn to be invariant to the physical distance of the person, which changes the angular width of the cluster.

#### ⚠ Annotation quality concern — verified against source (Section 8)

The DROW dataset uses **sparse annotations**: only ~5% of recorded scan frames in each sequence carry ground truth labels (measured directly on the bundled data: 17,665 of 341,147 raw train scans = 5.18%, matching the DROW paper's own abstract — "464k laser scans, out of which 24k were annotated" = 5.17%). Annotated frames are not scattered arbitrarily; they land at a regular ~1-in-5 cadence (median gap = 5 raw scans = 0.4 s between consecutive annotated frames).

This was initially assumed to create a "false-negative label noise" training pathology — unannotated frames being penalised as if any detection on them were a false positive. **That assumption was checked against the actual training/eval code and does not hold**: `LidarFrameDataset`'s sample index (`utils/train.py`, `LidarFrameDataset.__getitem__`) enumerates only `(sequence, det_idx)` pairs — one entry per *annotated* frame — so loss is computed exclusively at labelled frames. Unannotated frames are never used as supervision targets; `DROW_Dataset.get_scan()` / `FROG_Dataset.get_scan()` pull the T-frame temporal window from the dataset's separate, dense, continuous raw-scan array (all ~341k DROW scans, not just the labelled 17,665), so the window ending at an annotated frame is real consecutive sensor data, not backfilled or interpolated. This matches the official DROW-v2 reference loader's `get_batch()` (`times = arange(iscan - ntime*dtime+1, iscan+1, dtime)`, same repeat-padding at sequence start) almost exactly.

The real, verified limitation is **coverage, not label noise**: DROW train has far fewer supervised examples than FROG, on two axes at once — 6.1× fewer annotated frames (17,665 vs 108,356) *and* 2.9× fewer people per annotated frame (1.35 vs 3.93, measured directly), for a combined **~17.8× fewer total person-annotation instances** (23,910 vs 425,407). This scarcity is the direct cause of the DROW-native training results in Section 8.1.1/8.5 — see the overfitting evidence there (val loss regressing from epoch 2 onward on a model regularised the same way as its FROG counterpart).

Additionally, ground truth positions were obtained by correlating lidar timestamps with an external reference (camera footage or motion capture), introducing **temporal synchronisation error** at fast motion speeds. Annotations very close to the sensor (< 1 m) or at the edge of the field of view are known to be less reliable due to projection ambiguity.

The FROG dataset was recorded specifically to address the coverage problem: every scan frame is annotated, at a much higher per-frame person density, providing a far denser training signal.

### 3.2 DR-SPAAM — Jia, Hermans, Leibe (IROS 2020, RA-L 2022)

**Reference:** arXiv:2004.14079.

DR-SPAAM retains the DROW cutout extraction and per-beam CNN but replaces the fixed temporal sum with an **auto-regressive spatial attention mechanism** that directly addresses DROW's weaknesses (1) and (2).

This project's implementation is the official **SpatialDROW** from the RA-L 2022 release, loaded from the published checkpoint `dr_spaam_e40.pth`.

#### Architecture: four conv blocks + spatial attention gate

```
Block 1  (1→128,  3 layers) + MaxPool(2)  ↘
Block 2  (128→256, 3 layers) + MaxPool(2)  → 256-ch feature map per beam (14 pts for S=56)
                                             ↓ spatial attention gate
Block 3  (256→512, 3 layers) + MaxPool(2)
Block 4  (512→128, 2 layers) + AvgPool
Conv1d heads → logits (1 or 4 classes), votes (2)
```

#### Auto-regressive spatial attention (the "A" in DR-SPAAM)

After blocks 1–2, each beam has a feature map `f_t[i]` (spatial, not pooled). The temporal aggregation uses an **auto-regressive template** rather than explicit temporal attention weights:

```
template_0 = f_0[:]              ← initialised from first scan in window (detached)

for t = 1…T−1:
    feat_t[i] = encode(scan_t, beam_i)   ← blocks 1–2

    # spatial attention: beam i attends to ±window/2 neighbours in template
    attn_weight[i,j] = softmax( embed(feat_t[i]) · embed(template[j])
                                for j in i−K … i+K )
    template[i] = α · feat_t[i]  +  (1−α) · Σ_j attn_weight[i,j] · template[j]
                  ↑ current feat       ↑ attended historical template

final_feature[:] = decode(template[:])   ← blocks 3–4 + heads
```

Key properties:

- **Stop-gradient on template input**: gradients only flow through the current scan's encode/gate path, not back through the full T-step chain (prevents BPTT instability).
- **Local angular context** (±5 neighbours, `window_size=11`): beam `i` can observe its closest angular neighbours in the historical template.
- **Alpha blending** (`alpha=0.5`): the gate blends current features with the attended template, preventing the template from collapsing to a running mean.
- **56-pt cutouts** (`N_SAMP=56`): published weights use a 56-sample polar window instead of DROW's 48.
- **Pedestrian-only output**: published weights (`dr_spaam_e40.pth`) output a single sigmoid class (person only). This project's training configuration uses 4 classes.

#### Ablation results from the paper

| Component | AP (wp) | Δ vs DROW |
|---|---|---|
| DROW (sum only) | 0.619 | — |
| Temporal attn only | ~0.640 | +2.1 pp |
| Spatial attn only | ~0.659 | +4.0 pp |
| DR-SPAAM (both) | **0.696** | **+7.7 pp** |
| DR-SPAAM RA-L (2022) | **0.720+** | **+10+ pp** |

#### ✅ Fidelity gap found, root-caused, and fixed (Section 8)

Running the published `dr_spaam_e40.pth` weights through this repo's evaluation pipeline on the DROW test set originally gave **25.8% wp AUC**, far below the 70.3–72.3% its authors report. Four explanations were tested directly rather than assumed:

1. **Input/cutout shape mismatch?** Ruled out — `DrSpaamDetector.N_SAMP=56` is read correctly by the shared cutout-extraction code (`_extract_input`), verified by direct inspection: cutout tensors are `(450, 5, 56)`, matching the published weights' expected shape exactly.
2. **Wrong `load_published()` construction args?** Ruled out — `alpha=0.5, window_size=11, num_pts=56, pedestrian_only=True` were checked against the official DR-SPAAM-Detector repo's own training config (`dr_spaam/cfgs/dr_spaam.yaml`) and match exactly.
3. **Postprocessing (vote-clustering) hyperparameter mismatch?** Tested directly and ruled out — the official config's `vote_kwargs` (`vote_collect_radius=0.157`, `min_thresh=9.4e-5`, `blur_sigma=1.46`, vs. this repo's shared defaults of `0.5`/`1e-3`/`2.0`) were substituted in for an isolated re-run: **26.2% wp AUC — no meaningful change** from the 25.8% baseline.
4. **Temporal window depth?** The official `dr_spaam.yaml` specifies `num_scans: 10` (the DROW-only `drow5.yaml`, a *different* network type, uses 5) — `load_published()` was defaulting to 5. Fixed (`evaluate_auc()` now reads `net.num_scans` when present instead of always using `dataset.time_frame`), but a direct forward-pass comparison at T=5 vs T=10 on the same real frame showed **no meaningful difference** in output confidence — not the cause, though the fix is correct and kept for fidelity.

The actual root cause, found by cloning the official [DR-SPAAM-Detector](https://github.com/VisualComputingInstitute/DR-SPAAM-Detector) repo and diffing the real `scans_to_cutout()` source (not just the config) against this repo's `cutout()`: `dr_spaam.yaml`'s `cutout_kwargs` specify `window_width: 1.0, window_depth: 0.5` — narrower and shallower than DROW's own defaults (`window_width: 1.66, window_depth: 1.0`, which this repo's `cutout()` hardcoded unconditionally for every cutout-based model). Worse, the official implementation **normalises** the centred cutout by dividing by `window_depth` (`ct = (ct - dists) / window_depth`) — a step this repo's `cutout()` was missing entirely. For DROW's own published weights (`window_depth=1.0`) that division is a no-op, which is why `DrowDetector` was unaffected and looked fine throughout; for DR-SPAAM's published weights (`window_depth=0.5`) the missing division under-scales every feature by 2×, compounded by clipping to the wrong (2× too wide) depth tunnel in the first place.

**Fix**: `cutout()` in `drow_utils.py` now divides the centred window by `thresh_dist` (backward-compatible no-op at the DROW default of 1.0); `DrSpaamDetector` gained `WIN_SZ=1.0` / `THRESH_DIST=0.5` class attributes (matching `dr_spaam.yaml`), threaded through `_extract_input()` in `train.py`. Re-running the DROW eval after the fix: **wp AUC 25.8% → 68.1%** — landing just under the 70.3% of the paper those weights come from (**69.08%** once the detector is run in its own streaming form), and sensibly *above* `DrowDetector`'s own (also-fixed-pipeline) 66.5% wp AUC, matching the paper's ordering (DR-SPAAM > DROW). *(The published figures in this paragraph were corrected 2026-11-04: both baselines had been set against numbers no primary source holds -- `memory/performance-log.md`.)* The earlier "structurally under-confident" pattern (median max-confidence 0.465 on real positive frames, vs. `DrowDetector`'s 0.98) was exactly what a 2× feature-scale shrink would produce — consistent with this being the actual cause, not a deeper attention-mechanism bug as originally suspected.

#### Limitations of DR-SPAAM

1. **Still uses fixed 56-beam cutouts**: the CNN has no access to raw data beyond 56 beams, and the cutout boundary is hardcoded.
2. **Spatial attention operates on compressed features**: neighbouring beams only communicate *after* independent CNN processing. Raw-signal cross-beam context is impossible.
3. **Local attention only** (±5 neighbours): each beam can see only its closest neighbours. Global scan structure (e.g., two legs of the same person widely separated) is not captured.
4. **Performance-driven design**: DR-SPAAM was developed under real-time constraints (ROS node, embedded hardware). Many architectural choices reflect computational budget rather than theoretical optimality.

### 3.3 Li2Former — Yang et al. (IEEE TIM 2024)

**Reference:** Yang et al. *Li2Former: Omni-Dimension Aggregation Transformer for Person Detection in 2-D Range Data*. IEEE Trans. Instrumentation and Measurement, 2024. DOI: 10.1109/TIM.2024.3420353.

Li2Former retains the cutout-based input representation but replaces DR-SPAAM's spatial attention with a **temporal Transformer** that attends over T consecutive cutouts per beam independently.

```
For each (beam, timestep) pair — cutout width P = 64 samples:

  _ConvBackbone(1 → d_model=512):
    Stage 1: Conv1d(1→64)×2  + Conv1d(64→128)  + MaxPool(2)   → P/2 positions
    Stage 2: Conv1d(128→128)×2 + Conv1d(128→256) + MaxPool(2)  → P/4 positions
    Stage 3: Conv1d(256→256)×2 + Conv1d(256→512) + AdaptiveAvgPool(1) → 1 position
    → (B*N*T, 512) feature vector per (beam, timestep)

Reshape to (B*N, T, 512)
+ Sinusoidal positional encoding over T timesteps
TransformerEncoder(d_model=512, nhead=8, 1 layer)  ← temporal self-attention
Mean-pool over T  → (B*N, 512)

Classification head : Linear(512 → 1)            binary person logit
Regression head     : Linear(512 → 1024) → ReLU → Linear(1024 → 2)  vote offsets
```

Key properties:

- **Temporal attention, not spatial**: DR-SPAAM attends across neighbouring beams at a fixed timestep; Li2Former attends across T timesteps for a single beam. The two mechanisms are complementary.
- **Wider cutout** (P=64 vs. 48 for DROW, 56 for DR-SPAAM): more angular context per beam.
- **Binary output** (person vs. background): the sigmoid probability is placed in the pedestrian slot for compatibility with the unified evaluation pipeline.
- **No published weights, but published code**: their repository ships neither weights nor a training recipe, so reproducing their figure means retraining under a recipe of our own -- Section 3.3.1 for what their code contains, and `train.py --detector li2former_official` for the class that runs it. The bullet this replaces said no official code existed, which was wrong.
- Recurrent-free in the RNN sense, but uses a temporal Transformer — exactly the kind of component constraint 1 (Section 2) excludes from this project's own proposed architectures, and the comparison point that constraint's efficiency argument is made against.

#### 3.3.1 The authors' released code, and the basin in their regression objective

**Added 2026-11-01; it corrects the "no official code" claim above.** The authors do publish an
implementation -- `ai-winter/Li2Former-v1`, GPL-3.0, pinned here at commit `a19e134` and **downloaded, never vendored**,
because this repository is MIT: `library/setup.py` fetches it into the gitignored `takheliped/include/li2former_upstream/`
and `OfficialLi2FormerDetector` adapts it at call time. The code block above is `Li2FormerDetector`, this project's earlier
reading of the paper's prose, which has one temporal encoder layer and no cross-beam path and is therefore **not** the
published architecture.

Their tree is a **ROS deployment copy**: no weights, no training recipe. The optimiser, schedule and epoch count used here
are consequently this project's, and the only check available without weights is whether their network, trained here,
reaches their published figure.

**Their `MODE` is the architecture, and only two of its four values are the paper's.** `TEMPORAL` -- the value in their only
published config, `cfgs/ros_li2former.yaml` -- runs the 1-layer temporal encoder alone and never calls the 3-layer spatial
encoder; `SPATIAL` is its mirror. Omni-Dimension Aggregation, the paper's contribution and its title, is `SERIAL` or
`PARALLEL`, which run both dimensions and, in `PARALLEL`, fuse them through an MLP. A config shipped for a robot is not the
configuration a paper's table was measured on.

**Two shapes in their heads and losses matter more than anything in the backbone.** The first is a clamp: their `reg_head`
ends in `nn.ReLU()`, so both vote channels are non-negative, while their own `global2local` produces a signed `dx` and their
own augmentation negates it on a coin flip -- against a zero-mean symmetric target the best non-negative constant is 0, and
the ReLU's dead zone has exactly zero gradient. The second is their **adaptive focus mechanism**, which the paper credits
with the difference between 76.4% and 74.8%. It does not average the vote error; it averages the error weighted by a bell
over the error itself:

```
e      = ||pred_reg - target_reg||_2            per positive beam
w(e)   = a * exp(ln(1/3) * (e/r - 1)^2)         a = 1.5, r = 0.35 * alpha = 0.525 m
loss   = mean(e * w(e))
```

`w(e)` peaks at `e = r` and falls to a third of that at `e = 0` and `e = 2r`, which is the stated intent: a beam that is
already nearly right and a beam that is hopeless both matter less than one in between. **The consequence is in the product,
not the weight.** `e * w(e)` peaks at `e = 1.34 r = 0.70 m` and **decreases monotonically for every larger error** -- 0.051
at 1.5 m, 7e-7 at 2.5 m. Past 0.70 m the gradient on that beam reverses sign: moving its vote *further* from the target
lowers the loss, and the contribution then decays to numerically nothing. The far side of the peak is an **escape basin**,
so `loss_reg -> 0` has two preimages -- every vote on target, or every positive beam escaped -- and the classification term
cannot tell them apart, because it never reads the vote.

Two consequences for anyone training this objective, ours or theirs:

- **Watch the error, not the loss.** The loss is two-to-one onto the error, and one of the two branches is failure.
- **The basin is crossed by the tail, not the mean.** At a typical error near 0.17 m the trapdoor sits at about 4x it, so
  what leaves first is a minority of hard beams; the collapse is therefore abrupt and late, not visible from epoch 1.

**Their decoder differs from this project's as well**, and in a way worth stating because it is the other half of any
comparison: they project each beam's vote to global x-y and greedily suppress within 0.5 m, while this project accumulates
every beam's vote into a 0.1 m grid, blurs it and collects within 0.3 m. Their metric is `sklearn` AP over a greedily
matched PR curve; ours is trapezoidal AUC over a Hungarian-matched one. What the two halves are worth, measured by running
all four combinations over one inference pass, is in [`../memory/performance-log.md`](../memory/performance-log.md) with the
rest of the numbers; the history is in [`../CHANGELOG.md`](../CHANGELOG.md). **Their code is used exactly as released** --
the basin and the clamp are reported, not patched (owner's instruction, 2026-11-02).

#### 3.3.2 Checked against the paper itself (2026-11-26)

The owner obtained the published PDF (IEEE TIM vol. 73, 2024, article 8505612). It is kept locally, uncommitted, as
`references/Yang2024_Li2Former_TIM.pdf`. What it settles:

- **The architecture** (Section III, Fig. 2):
  - 1-D convolutional backbone over cutouts (1x1, 3x3, 1x1 blocks with max pooling);
  - three cascaded ODA blocks, each a temporal Transformer encoder in the main stream;
  - a batched-spatial encoder in an auxiliary stream, used in training only and attending across `B x C` tokens, the
    samples of a mini-batch and their cutouts;
  - a time pooling that mixes average and max pooling with learned weights;
  - two-layer MLP heads for class and position.
  The code block in section 3.3 is this project's earlier reading and has none of the auxiliary stream; section 3.3.1
  says so.
- **The training recipe is in the paper** (Section IV-A3), although the repository has none:
  - Adam, batch size 16, 40 epochs, learning rate 1e-4 decayed exponentially each iteration to 1e-6;
  - `T = 5`, three ODA blocks (Table III), the adaptive focusing mechanism at alpha 1.5 and delta 0.33 (Table V);
  - the same cutout parameters as DROW and DR-SPAAM;
  - trained on an RTX 4090, tested on an RTX 2060.

  This project's reproduction trained at batch 1 for 12 epochs (forced by memory). **At batch 1 the batched-spatial
  encoder has nothing to attend across**, so it never trained the mechanism the paper adds. That is a cause the port
  could not avoid on this hardware, and one the reproduction's 48.1% has to carry.
- **The DROW figures are person AP**, Table I, DROW test:
  - Li2Former-A (`T=5`): 76.4% at 0.5 m and 72.5% at 0.3 m, peak F1 72.0, EER 71.8;
  - Li2Former without the AFM: 74.8%;
  - 10.55 GFLOPs and 66.9 FPS on the RTX 2060.

  The 76.4% equals DROW3's agnostic AUC by coincidence only. Their DROW **val** AP is 55.3% (Tables III and V), which
  they attribute to val holding more distant people, the same val-test asymmetry this project measured.
- **Their JRDB is not this project's JRDB.** Section IV-A1 synthesises 2D input from "a 10-cm horizontal slice around
  human knee position" of JRDB's 3D point cloud and ignores labels under four points. The baselines in their JRDB
  columns were scored on that input too (DROW `T=5` 76.5%, DR-SPAAM 76.8%). So their 81.4% cannot be set against any
  number read from JRDB's 2D lasers.
- **Their baseline rows** come from Jia et al. 2021's pseudo-label work, with and without pseudo labels (DROW `T=5`
  69.8 / 72.6%, DR-SPAAM 69.9 / 71.1% on DROW). They are not DROW3's 71.7% or DR-SPAAM's 70.3% as this project quotes
  them. Each cell keeps its own source.
- **Speed on a robot** (Table VI, a Pepperl+Fuchs R2000, the RTX 2060 laptop): Li2Former-A at 28.6 FPS and 4.18 GB,
  against DROW `T=1` at 50.7 and DR-SPAAM at 49.3. These are GPU figures, so they sit beside a CPU table, not in it.
- **Their stated limits** (Section V): more parameters and a lower frame rate than CNN detectors, and trouble with
  pedestrians moving fast.

### 3.4 LFE-Peaks and LFE-PPN — Amodeo et al. (2025)

**Reference:** Amodeo, Pérez-Higueras, Merino, Caballero. *FROG: A new people detection dataset for knee-high 2D range finders*. Frontiers in Robotics and AI, 2025. arXiv:2306.08531.

The LFE detectors are inference-only ONNX baselines from the FROG benchmark paper. They differ from all other detectors in two important ways: they operate on a **single scan with no temporal context**, and they use a **1-D U-Net FCN** (the LFE backbone) applied directly to the normalised raw scan vector rather than cutout windows.

```
Input: (1, N=720, 1)   — normalised range vector  (1.0 = near, 0.0 = far)
1-D U-Net FCN (encoder-decoder with skip connections)
→ per-beam probability map (1, N, 1)
```

They differ only in the detection head:

| Variant | Head | Post-processing |
|---|---|---|
| **LFE-Peaks** | Per-beam sigmoid probability | `scipy.find_peaks` on the 1-D probability map |
| **LFE-PPN** | Anchor grid: N/6 sectors × 30 depth anchors × 3 outputs | Anchor decoding + greedy distance-based NMS |

**LFE-Peaks' graph, read out of the released ONNX file** (2026-10-10 -- the port attempt was dropped, but the trace it produced is the architecture, which the paper's prose does not give). `lfe_peaks.onnx` holds **29 convolutions and 53,258 parameter
values**, and walking its dataflow gives the architecture exactly -- which the published paper's prose does not:

    stem        a 1x1 lift of the raw scan to 32 channels, kept for the first residual, beside a kernel-9 convolution on the
                single raw channel and a 1x1 into 32 channels, with a folded batch norm
    block 1     depthwise 7 -> pointwise 1 -> kernel 5, each followed by a folded norm, added to the lift
    blocks 2-3  the beams' maximum taken and broadcast back, concatenated to **64** channels, through a depthwise 9 (groups 64)
                and a pointwise back to 32, then the same three convolutions as a residual branch
    blocks 4-5  the same, but the concatenation is first projected 64 -> 32 by a 1x1 and then widened again to **128**
    head        1x1 to one channel, a bias, a sigmoid

A port built to that order reproduced the graph's convolution inventory **exactly** -- every shape, kernel and grouping in
sequence -- which is the structural claim that matters. **What stopped it** was the dataflow of blocks 4 and 5: the graph
concatenates the projected branch back in a way that reaches 128 channels through an `Expand` whose semantics did not fall out
of the node list, and guessing it would have produced a network we could not call LFE's. **Two things a future attempt should
know:** the released weights are *not* needed -- they only verify the port, and training from scratch under their recipe
reproducing ~65% verifies it better -- and the remaining work is reading `Expand`/`Concat` shapes at nodes 104-118 and 148-164
with a shape inference pass rather than from `node.input` alone.

Key constraints: single-scan only (no odometry, no temporal history); trained on 720-beam FROG scans (inference on 450-beam DROW or 541-beam JRDB scans requires zero-padding — see the fidelity caveat below); class-agnostic (person confidence only); ONNX inference only (weights are bundled automatically; re-training is not supported within this framework).

**This is the closest prior work to this project's own proposed architectures** — see Section 7.2.

> **Fidelity caveat (Section 2.1.1 has the full detail).** The ONNX weights this repo loads are the authors' own published models — the *network* is exact. The Python wrapper around it has one remaining known gap: zero-padding non-720-beam scans (DROW, JRDB) to run LFE cross-dataset is this project's own extrapolation, never described or tested in the paper, and does not correct for FROG's different angular resolution — treat DROW/JRDB numbers as an approximate cross-dataset transfer, not a faithful replication. (A second gap — LFE-Peaks reporting every raw `find_peaks` hit as its own detection, omitting the paper's centroid-merge step — has been fixed: `LFEPeaksDetector` now runs the same greedy NMS-style merge described in the paper, via a shared `_merge_nearby()` helper also used by `LFEPPNDetector`. The merge radius, `_PERSON_RADIUS = 0.4 m`, is this project's own choice — the paper describes the merge step but does not state an exact radius.)
>
> **Two more gaps found and fixed while producing Section 8's numbers.** (1) `LFEPPNDetector` hardcoded 31 depth anchors per sector (`_N_ANCHORS = 31`, from the design formula `(FAR-NEAR)/(0.8·RADIUS)`), but the bundled published ONNX model's actual output shape is `[..., 30, 3]` — 30 anchors, not 31 — so every evaluation of LFE-PPN crashed with an index-out-of-bounds error. Fixed by reading the anchor count from the ONNX model's own output shape at load time instead of hardcoding the design estimate. (2) `evaluate.py`'s LFE evaluation path computed recall as `(true positives found) / (true positives found)` — i.e. against its own detections, not against the total ground-truth annotation count — so a frame where the detector found nothing at all near a real person contributed nothing to the denominator either, and recall was structurally guaranteed to approach 1.0 regardless of how many people were missed outright. This inflated LFE-Peaks' FROG AUC(wp) to 86.2%, ~21 points above the paper's own 64.9% AP — implausible for a same-network, same-weights evaluation. Fixed by routing LFE through the same `_prec_rec_2d` PR-curve code every other model uses (recall against total GT, missed detections counted). After the fix, LFE-Peaks measures **74.6%** — much closer to the paper's 64.9% (the residual gap is a normal, explainable margin: different eval-frame sample, this repo's own `_merge_nearby` radius choice, etc. — not another metric artifact). LFE-PPN was less affected by the recall bug (67.7% either way, coincidentally close to its own 66.5% published figure) but is reported post-fix for consistency.

---

### 3.5 Memory inside a detector, and detector-plus-tracker: what already exists (searched 2026-09-28)

Searched before claiming novelty for TAKHeLiPeD's object memory. The claim that survives the search is narrower than "memory
inside the model", and is stated at the end of this section.

**A recurrent memory inside a 2D-LiDAR person detector already exists: DR-SPAAM's own template.** Its auto-regressive half keeps
backbone features as a template and updates them recurrently as each scan arrives (Section 3.2). That memory is **per beam and
spatial**, not keyed to objects, and spans about 0.15 s. So "in-network temporal state for 2D range data" is prior art; the object
keying and the horizon are not.
It is not the only one: **Deep Tracking** (Ondruska & Posner, AAAI 2016) and **Deep Tracking on the Move** (Dequaire et al., IJRR 2018) carry a learned recurrent memory over raw 2D laser scans for seconds, through occlusion, keyed by grid cell rather than by object (§7.4.1).

**Object-level memory fused into detection is prior art in other modalities.**

- **MAD, Agro et al., CVPR 2025 (Waabi).** A transformer fuses detector proposals with proposals from a **memory bank of past
  beliefs**, storing explicit trajectory forecasts so an object's pose can be queried at any timestamp. On Waymo Open and
  Argoverse 2 it adds +2.5 to +7.6 AP over the detectors it wraps. Its motivation is word for word ours: detectors see only a
  0.1-0.3 s window, and memory fills what occlusion and a narrow field of view remove. Differences: 3D automotive LiDAR and
  camera, a forecast-carrying memory bank, and no embedded-cost constraint.
- **Tokmakov et al., ICCV 2021, "Learning to Track with Object Permanence".** CenterTrack plus a spatio-temporal **ConvGRU**
  memory over the whole history, trained end to end for detection and tracking, explicitly to localise fully occluded objects.
  Video RGB, scene-level recurrent state rather than per-object slots.

**Detector plus tracker on 2D LiDAR, including on an embedded platform, also exists, and its components are named.**
"Autonomous Navigation in Dynamic Human Environments with an Embedded 2D LiDAR-based Person Tracker" (arXiv 2412.15000, 2024)
runs **DR-SPAAM, not retrained**, followed by **Norfair** (SORT generalised to several points per detection), developed against
JRDB and evaluated on three own recordings against motion capture: **MOTA 85.45%**, MOTP under 0.2 m, at **20 Hz on a Jetson
Xavier NX**. It is strictly **tracking-by-detection**: the detector runs, the tracker associates, and the paper describes **no
feedback from tracker to detector**. DR-SPAAM's own release has likewise been paired with SORT and trajectory prediction in
deployments.

**That modularity is the gap this project occupies, and it is measurable.** A tracker that reports each detection with the detector's own
score can remove a false positive but never lift a person above the threshold. On FROG, **99.1% of the people TAKHeLiPeD's
memory "loses" at a shared threshold were pushed under it by rescoring while a live slot sat on them**
(`../memory/slot-design-evidence.md`), and rescoring before the threshold beats SORT on *identical* candidates at every setting.
SORT cannot reach those people by construction -- not for want of seeing them (this repository's replay feeds it every candidate down to 0.01), but because it only filters.
**The tracking literature does have a way to lift them:** CBMOT's score refinement raises a detection's score from its track's confidence (Benbarka et al., IROS 2021), and ByteTrack's second association pass is built for low-score detections (Zhang et al., ECCV 2022).
**Re-measured 2026-10-09 on the then-adopted stage-2 recipe:** the tuned tracker lifts the candidates from 82.19% to 83.51% and the memory to 85.87%, +2.36 over the tracker at every seed, though at one matched false-positive rate the two now find the same people. **That stage 2 has since been superseded by the freeze and this comparison has not been repeated on the new candidates**: the memory's own gain over them is +3.49 pp (86.29% over 82.80%), but the tracker's is unmeasured, so the +2.36 margin belongs to the 2026-10-09 measurement and not to the frozen model. **Measured 2026-10-03 (§7.4.5), old recipe:** ByteTrack with CBMOT's track confidence, tuned on val, lifts the same candidates from 77.66% to 80.96% AP -- about half of what the memory adds -- and the proposed memory is **+2.90 pp above it**, every seed's block-bootstrap interval above zero.
**JRDB** ships image-plane (2D) and point-cloud (3D) person *tracking* benchmarks beside its detection ones, but none on its 2D laser (§7.4.1). The older
laser-based people-tracking literature (Arras, Luber, Linder and the SPENCER work; Leigh et al., ICRA 2015) is substantial.
So a reviewer will not accept "nobody combines a learned 2D-LiDAR detector with tracking" -- they do, modularly, and on embedded
hardware.

**What is left, and it is worth stating precisely.** For knee-height 2D LiDAR person detection, TAKHeLiPeD contributes an
**object-keyed memory inside the detector that acts before the threshold**, at **constant per-frame cost** (4.3-4.6 ms, flat from
64 to 720 slots), exploiting a **measured ~10 s horizon** (`../memory/slot-design-evidence.md` E1) rather than DR-SPAAM's ~0.15 s
template or MAD's forecast bank. Three further findings sharpen it, all from the slot study (2026-09-29/30).

**The learned per-slot state is the mechanism, not decoration.** Removing it and rescoring from the bookkeeping alone -- value,
age, time since match, displacement, hit rate -- costs, at two seeds, 1.40 pp of AP, 1.30 pp at 0.3 m, **1.60 pp of recall at
matched false positives (1.9x its bar)** and **13.80 pp of coasting precision (1.7x its bar)**. Three of the four clear their
three-sigma bars; **AP, at 1.40 against a 1.45 bar, does not**, so the claim is carried by recall and coasting rather than by
AP. It is still the only ablation of this design that has ever cost anything. Before it, "the state is learned rather than hand-coded" was the weakest of the claims separating this work from
tracking-by-detection; it is now the strongest, and the coasting collapse says why -- with no current measurement, only carried
state separates a genuinely occluded person from a stale slot.

**The attention usually assumed necessary for a slot memory is not needed.** Rule-based association plus a linear-time per-slot
recurrence ties the full model on every metric at three seeds, with 43% fewer parameters and 18% less time per frame.

**The feedback path does not work here, and the measurement says why.** Rendering the slots back into stage 2 contributes
+0.0012 / -0.0022 / +0.02 pp across three configurations, including a ground-truth prior with the rescoring head removed so
nothing could compete with it. The cause is capacity, measured rather than argued: the prior carries **0.012-0.045% of that
layer's input magnitude** -- 2 channels against 256, non-zero in 2% of sectors, at the most downsampled layer. The ceiling is
small in any case: only **1.91% of annotated people** are missed with *no* candidate for rescoring to raise while a live slot
holds them, and every one of those is already coasting. **So the paper claims rescoring before the threshold, not feedback**,
and reports the feedback result as a measured negative with its ceiling stated.
The accurate name for the mechanism, from the tracking literature, is a **learned, causal, object-keyed track-before-detect over a detector's sub-threshold candidates** (§7.4.1); "acts before the threshold" alone is track-before-detect's defining idea, not a new one.

**What the write-up must therefore do:** cite 2412.15000 and JRDB's tracking benchmark rather than claiming the combination is
untried; position against MAD and Tokmakov as memory-augmented detection in other modalities; and keep the comparison against a
*properly tuned* detector-plus-tracker baseline, which is the SORT sweep this project already ran on its own candidates.
SORT is not the strongest such baseline: the one a tracking reviewer will ask for is ByteTrack, with CBMOT's score refinement, on the same candidates including the sub-threshold ones -- now run, and the comparison to quote (§7.4.5).

## 4. Preprocessing

### 4.1 Raw sensor data

Each scan is a 1D array of `N` range measurements:

```
scan = [r_0, r_1, …, r_{N-1}]    r_i ∈ [r_min, r_max] metres
```

The beam angles are fixed and sensor-specific:

```
φ_i = φ_min + i · Δφ             (uniformly spaced, e.g. Δφ = 0.5° = 0.00873 rad)
```

### 4.2 Coordinate representation: the `(r, x, y)` triplet, and why it was dropped

For each beam `i` in each aligned scan:

```python
x_i = -r_i * sin(φ_i)    # lateral  (DROW frame: x = sideways)
y_i =  r_i * cos(φ_i)    # forward  (DROW frame: y = forward)
```

giving a 3-channel per-beam input `(r_i, x_i, y_i)`. This was the representation used by this project's own early full-scan designs (and, implicitly, by the cutout approach's post-hoc vote geometry):

- **`r` (polar range)** tells the network how far away a beam endpoint is, which a fixed-kernel CNN cannot otherwise infer — a person at 2 m spans ~12 beams, at 8 m only ~3.
- **`(x, y)` (Cartesian)** lets a 1D conv kernel detect a person's roughly constant-diameter body (~0.5–0.8 m) as a dense point cluster directly, without learning trigonometry from `r` and beam index.
- **Not `(x, y)` alone**: loses the explicit distance/scale signal.
- **Not first differences `(Δr, Δx, Δy)`**: a 1D CNN with kernel `[-1, +1]` can compute these internally; providing them as input is redundant.
- **Redundancy**: `x² + y² = r²`, so the three channels are not independent — this creates a null space in the first conv layer's weights but does not prevent learning.

**Current default (Section 5 architectures): raw range only, no Cartesian channels.** `drow_utils.raw_scan(scans_hist)` returns `(T, N_beams, 1)` — just the range value per beam per timestep, no transformation at all. The `(r, x, y)` representation and its supporting function `aligned_scan_xyz()` have been removed; nothing in the currently active architectures calls it anymore. This is deliberate — see constraint 2 in Section 2.

### 4.3 Odometry alignment

When stacking `T` consecutive scans, the robot moves between frames. Only the **rotation component** of odometry (Δθ) is corrected for — translation is negligible over T=5 frames at typical indoor robot speeds:

1. Compute the accumulated rotation `Δθ_k` from odometry between `t−k` and `t`.
2. Shift each beam's angle: `φ'_i = φ_i + Δθ_k`.
3. Re-sample onto the original beam grid via nearest-neighbour: `r'_j = r_i` where `i = round((φ'_j − φ_min) / Δφ)`.

`--align-scans` (default: **on**) applies this rotation correction to the raw-scan representation via `aligned_raw_scan()` in `drow_utils.py`, shifting all T frames simultaneously via vectorised NumPy indexing with linear interpolation. When odom data is absent (FROG without an `_odom.npz` file), the shifts are zero and the output is identical to the unaligned baseline. Pass `--no-align-scans` to reproduce the unaligned variant as an ablation — this was the original design (no odometry dependency at inference time, simpler rotating buffer), and whether alignment actually helps accuracy is deliberately left as an open empirical question for Section 8 rather than assumed.

### 4.4 Cutout extraction (DROW / DR-SPAAM / Li2Former only)

The cutout approach replaces the full-scan input with a fixed-width polar window extracted around each beam:

```
cutout[i] = [r_{i-24}, r_{i-23}, …, r_i, …, r_{i+23}]   ← raw range values only (width 48 for DROW)
```

This discards all cross-beam information beyond the window, uses raw `r` values only, and hardcodes the spatial context window. It is kept for compatibility with the cutout-based baselines' training pipeline and inference API; the full-scan architectures in Section 5 do not use it.

---

## 5. The Proposed Architecture: TAKHeLiPeD

**T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector), named 2026-09-23. Frozen
2026-10-18, after every architectural alternative this project could test had been tested; what each one cost is in
[`../memory/detector-architectures.md`](../memory/detector-architectures.md) and the measurements behind them in
[`../memory/slot-design-evidence.md`](../memory/slot-design-evidence.md). **Mechanism only here** -- results live in
[`../memory/performance-log.md`](../memory/performance-log.md), history in [`../CHANGELOG.md`](../CHANGELOG.md).

### 5.0 What it is, and why it does not fit the pipeline the rest of this document describes

Every detector in Section 3 is a function of `T` consecutive scans: stack a window, predict, discard the window. The
standard way to add persistence on top is a tracker -- detect per frame, associate across frames, smooth. TAKHeLiPeD does
neither. **It takes one scan per call and carries an explicit object memory as state**, so what persists is not a smoothed
track but a set of slots the network reads and writes, and there is no post-hoc association stage at all.

That makes it the standing exception to this project's own shared-pipeline structure, and it is a deliberate one. The
argument is in Section 7.4 and rests on one measurement: a frozen detector plus a *tuned published tracker* --
ByteTrack with CBMOT confidence, swept on validation -- gains **+1.33 pp** over its own candidates, while the memory gains
**+3.49 pp**, a margin of **+2.16 pp** with every seed's bootstrap interval above zero (the frozen stage 2's three seeds,
re-run 2026-10-31). If a tracker could do this, the memory would not be worth its parameters.

The final memory (2026-12-03), trained on out-of-fold candidates, gains **+4.77 pp** over the same three stage-2
checkpoints (87.56% over 82.79%); the trackers were not replayed against it, so the matched margin is still the
freeze's.

**Three stages, one of which is not learned:**

| stage | reads | writes | learned? |
| --- | --- | --- | --- |
| 1, features | one raw scan | 10 pose-invariant per-beam channels | no |
| 2, calibration network | those channels | a person logit and a centre vote per beam | yes |
| 3, object memory | the decoded candidates and the robot's pose | rescored candidates, and the slots carried to the next call | yes, except the bookkeeping |

### 5.1 Stage 1 -- per-beam features, and the one thing they deliberately do not do

Ten channels per beam: the range, the range minus a local median over an 11-degree window, and each neighbour's endpoint
in the beam's own frame relative to the beam's endpoint (`beam_features`). All pose-invariant, so a turning robot does not
change them.

**`sanitize_ranges` is the whole of this project's dataset-specific preprocessing, and it is one rule**: anything that
means "nothing within `max_range_m`" -- non-finite, non-positive, or at or past the limit -- becomes `max_range_m` itself.
FROG writes a missing return as `+inf` or 61.0 m, DROW as 29.96 m; both arrive as 10.0 m and no loader needs to know which
dataset it is reading. That was the owner's constraint, not an implementation convenience: **the model should be feedable
with raw data**, with noise handled inside the model rather than in a per-dataset cleaning step.

### 5.2 Stage 2 -- a single-scan ConvNeXt U-Net

A 1-D U-Net over the beam axis, built from ConvNeXt blocks, with widths (32, 64, 128) at `N`, `N/2` and `N/4` beams and a
bottleneck over `N/8` sectors; a 3-tap convolution across bottleneck sectors; a DROW-style head giving each beam a
person logit -- or one score per annotated class, where the dataset has more than one -- and a 2-D vote toward
the person's centre. 960,323 parameters.
**It reads one scan. It has no state and no pose**, which is what makes the temporal claim in Section 7.4 attributable to
stage 3 rather than shared between them.

| component | borrowed from | how faithfully |
| --- | --- | --- |
| ConvNeXt block: depthwise `k=7`, norm, 1x1 widen by 4, GELU, 1x1 narrow, residual | Liu et al., *A ConvNet for the 2020s*, CVPR 2022 | **Faithful in 1-D except for the norm.** The block order, the inverted bottleneck and the expansion ratio are as published, with `Conv1d` over beams in place of `Conv2d` over pixels. The norm is **not** ConvNeXt's: its LayerNorm standardises each position over its channels, where `GroupNorm(1, C)` on a `[B, C, N]` tensor standardises over the channels *and every beam of the scan*, so every block rescales each beam by the whole scene's statistics and the receptive field is the whole scan whatever the kernels (corrected 2026-11-10; an earlier version of this table called the two the same). It is PoolFormer's *Modified Layer Normalization* (Yu et al., CVPR 2022). `--norm position` builds the published one. The deviation, where it came from and what it measures: [`STAGE2_NORMALISATION.md`](STAGE2_NORMALISATION.md). |
| Encoder-decoder with skip connections at each scale | Ronneberger, Fischer, Brox, *U-Net*, MICCAI 2015 | **Faithful in structure**, with strided convolutions for downsampling rather than max-pooling and `interpolate` + concatenate on the way up. |
| Per-beam classification plus a 2-D vote to the person's centre | Beyer et al., *DROW*, RA-L 2018 / *Deep Person Detection in 2D Range Data*, IROS 2018 | **The head is DROW's**, and so is the voting formulation -- this is the one piece of the proposed detector that is deliberately not novel, because it is what makes the comparison against DROW3 and DR-SPAAM an architecture comparison rather than a head comparison. What differs is what feeds it: a whole scan rather than a per-beam cutout. |
| ~~Whole-scan global max concatenated to every bottleneck sector~~ -- **removed 2026-10-25** | -- | **Measured and dropped**. It was the one component here with no source claimed and the one a cutout detector cannot have at all, so it was the natural candidate for "what does seeing the whole scan buy?" The answer is nothing measurable: **82.24% against the three control seeds' 82.19%**, and the whole detector on its candidates scores 86.20% against 86.40%, inside the 1.32 pp bar, for 16,384 parameters. The full-scan input still matters -- a fixed-beam kernel over a whole scan beats a resampled cutout by 1.42 pp -- but *explicit* whole-scan context does not. `--aggregator` still builds it, because older checkpoints load with it. |
| Weight averaging over a validation-chosen window of periodic checkpoints | Izmailov et al., *Averaging Weights Leads to Wider Optima and Better Generalization*, UAI 2018 (SWA) | **Faithful in spirit, simplified in practice.** SWA's cyclical learning-rate schedule is not used; the average is taken over consecutive periodic checkpoints from a single plateau-scheduled trajectory, and the window is chosen on validation. It gained in 15 of 18 stage-2 runs, +0.66 pp mean. |

**The head is a swappable component, and the dataset chooses it.** Until 2026-11-07 the head could emit one
thing: a person logit. `DatasetSpec` had meanwhile recorded three classes for DROW and printed all three in
every parameter table, so a dataset whose labels this architecture could not express was a limit on the
adaptivity claim -- and DROW is that dataset, with **56.4% of its annotated test objects** wheelchairs or
walkers, trained as background. The head now takes its structure from the dataset the way the stem and the
encoder already took their parameters:

| head | class columns | what the forward pass returns |
| --- | --- | --- |
| `binary` (the default; FROG and JRDB) | 1 | a person logit `[B, N]` and a vote `[B, N, 2]` |
| `multiclass`, `softmax` (DROW) | 1 + classes, background first | class logits `[B, N, 1 + C]` and the same vote |
| `multiclass`, `sigmoid` | classes, no background column | class logits `[B, N, C]` and the same vote |

Three properties make this a generalisation rather than a second architecture. **The vote regression is
shared**, which is DROW3's and DR-SPAAM's own split (`conv_cls (n_cls)` beside `conv_reg (2)`): two classes on
one beam regress to the same centre and differ only in score, so localisation is unaffected by how many classes
exist. **A one-class `sigmoid` head is numerically identical to `binary`** -- the same counts, the same
`pos_weight`, the same reduction -- so a binary checkpoint folds into it with the extra columns silent and
computes exactly what it computed before; a `softmax` head adds a background column and a denominator, so the
same fold is refused rather than padded. And **the soft person target survives**: the adopted recipe's metric
Gaussian softens the person column and leaves the other classes their published hard 1, which is what keeps a
multi-class arm one variable away from the chain it is compared with.

**The object memory stays class-agnostic**, on the owner's call (2026-11-06), and the reason is that
persistence is a property of an object rather than of its label. Until 2026-11-25 each candidate reached the memory
with a pool of **stage 2's own decoder features**, which under a multi-class head carry the class signal; the final
memory reads score and place only (Section 5.3), and on DROW it is fed the person candidates and rescores persons. An
*inclusive* memory that reads every class's candidates with their class beside score and place was measured and is
off by default: it lifts wheelchairs and walkers and costs persons 2.9 pp (`ARCHITECTURE.md` section 4.1). What a
class-agnostic memory cannot do is temporally smooth a *label*: two objects at one place share one persistence score and the class is decided by the head on
the current frame alone, so a label flickering between wheelchair and pedestrian stays flickering. That is
invisible to `wp-AUC`, which scores one class at a time, and would show up only in a label-stability or
confusion measure. Per-class slot state is the fix if it ever matters.

**A fixed-beam first layer, on measured grounds.** The obvious objection is that a person subtends 42 beams at 2 m and 9 at
9 m, so a fixed `k=7` kernel is scale-wrong nearly everywhere -- which is exactly what DROW's range-adaptive cutout fixes,
and what Tier 0's 1-NN probe priced at **+2.5 pp**, concentrated at long range. Giving stage 2 that adaptive read was built
and measured: it scored **1.42 pp worse**. The probe measured what a *capacity-free* classifier gains
from scale normalisation; a trained network of a million parameters evidently learns it, and paying a resample to hand it
over costs. **The honest statement is that the fixed window is not a simplification we are defending but a result.**

**Parts switched on by the data, not by default.**
The architecture above is FROG's, and every part below is off unless a measured property of a dataset calls for it.
When each is on, and the evidence for it, is `ARCHITECTURE.md` section 4.1; this table is the mechanism and its source.

| part | mechanism | borrowed from |
| --- | --- | --- |
| per-position normalisation | each block normalises every beam over its own channels, ConvNeXt's LayerNorm, in place of the scan-wide `GroupNorm(1, C)` | Liu et al., CVPR 2022, as published |
| depthwise kernel 5 | the blocks' kernel shrinks from 7 to 5 beams, which sets the receptive field once the norm no longer spans the scan | -- |
| synthetic room | a training scan, with probability 0.5, reads at each beam the nearer of its own return and a random rectangle about the sensor, every side pushed behind every label | no source claimed |
| background transplant | the same, with the wall a real annotated training scan holding nobody, laid under the scan by `min` | no source claimed; the inverse of copy-paste augmentation (Ghiasi et al., CVPR 2021), which pastes objects into scenes |
| beam roll | half the training scans yawed by up to 30 deg, labels with them | standard rotation augmentation |
| densified bursts | the scans between two annotated ones labelled by interpolating the labels at both ends, where they pair one to one | no source claimed |
| circular padding | every padded convolution, and stage 1's neighbours, wrap from the last beam to the first on a full-circle scan | Arreghini et al., 2026, circular convolutions |
| training floor | stage 3 trains at least 45 epochs before early stopping may stop it, where val is one or a few recordings | -- |

### 5.3 Stage 3 -- an object memory of slots, in room coordinates

64 slots (256 until 2026-11-25; the two tie). Each carries a world position and velocity, where it started, its age, the time since it last matched, a recent
match rate, an accumulated **value**, and a learned state vector. Per call: the robot's pose puts the candidates into room
coordinates, rule-based bookkeeping decides which slot each candidate belongs to and which slots live or die, a
minGRU updates each surviving slot's state, and a rescoring head adjusts every candidate's score
using the slot matched to it. 43,714 parameters at a 64-wide state; the slots are state, not parameters.

**It learns from candidates its stage 2 did not fit.** Stage 2 fits its training recordings much harder than it fits
recordings it never saw, so a memory trained on stage 2's training candidates learns to rescore detections better than
the ones it will meet. Each training recording's candidates therefore come from one of two **fold** networks, each a
stage 2 trained without that recording, while test reads the full stage 2. This is out-of-fold prediction as used to
train the second level of a stacked model (Wolpert, *Stacked generalization*, Neural Networks 1992), applied to a
recurrent rescorer rather than a combiner. It has one consequence for the input: a fold network's decoder features are
not the full network's, so the memory reads each candidate's **score and place only**, and nothing of stage 2's
features. The folds split by recording on FROG, by calendar day on DROW and by index on JRDB.

**`dt` reaches the bookkeeping, not the state update.** The recurrence was a `dt`-aware selective cell until
2026-10-23 and is now minGRU, which takes a *step*. Elapsed seconds still drive the rule-based half -- slot
positions, velocities, ages, time since match, and the value fade -- so the design is still rate-aware; what it no
longer claims is a *learned* function of elapsed time. Section 5.3's table says why, and `TODO.md` steps 1-2 (DROW at
12.5 Hz against FROG's 40.01) are where the distinction can finally be measured.

**The bookkeeping is not learned, and that is the design.** Spawning, matching, eviction and retirement run under
`no_grad` as explicit rules, because they are discrete decisions with no gradient to give. Only the slot state, the
recurrence and the rescoring head are trained. An earlier sweep tested whether a learned association would do better and found
**96.9-97.0%** of annotated people already had a matching slot at every rule setting -- there was nothing left to recover.

| component | borrowed from | how faithfully |
| --- | --- | --- |
| A fixed set of slots, each a vector, competing to explain the current observations | Locatello et al., *Object-Centric Learning with Slot Attention*, NeurIPS 2020 | **The abstraction, not the mechanism.** Slot Attention assigns observations to slots by iterated competitive soft attention within a frame; here assignment is a hand-coded one-to-one match in metric space across frames, and the slots persist between calls rather than being re-initialised per input. The debt is the idea that a scene is a set of addressable object states, not the attention routine. **The attention routine was implemented and not scored**: the published update trained 19 epochs and then hit a non-finite-gradient guard whose cause was never found, and it was abandoned rather than debugged because it was tracking behind its own control. So this row's claim stands as written -- the debt is the abstraction -- and the honest footnote is that the mechanism was attempted here and has **no measurement**, not that it was tested and lost. |
| Per-slot recurrence: **minGRU** | Feng et al., *Were RNNs All We Needed?*, arXiv 2024 | **Faithful.** The minimal GRU: one input-dependent forget gate, no reset gate, no dependence of the gate on the previous state. It is used as published, per slot, with the slot's own statistics concatenated to its input. **Adopted 2026-10-23 over the bespoke alternative described in the row below**, on the grounds that the two tie and a citable cell is more defensible than a re-implemented one. |
| ~~`dt`-aware selective diagonal recurrence, decay learned per slot over 1-60 s~~ -- **not adopted**, kept as `--recurrence selective` | Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv 2023 | **Measured against minGRU and the plain GRU, and it ties** (0.52 pp across five runs against a 1.32 pp bar). What it took from Mamba was the shape -- a diagonal state whose decay is a *function of the input* -- plus a real-time term that is not in Mamba at all, `exp(-dt * rate)` in seconds rather than per step. **The real-time term has never acted on FROG, and that is the honest statement:** `frame_periods` feeds stage 3 a running average of stamped intervals whose 5-95% spread is 24.50-25.53 ms, so the input the mechanism exists to read is a constant to within 1%, and the 1.04 pp cost of fixing the rate priced the *learned decay*, not the `dt`. The flaky-stream sweep then found the dt-aware rule the **most** fragile of the three under dropped frames (-1.16 pp against minGRU's -0.40). It stays principled and untested: a 12.5 Hz dataset is the test, and `TODO.md` step 2 is it. |
| Slots in **room** coordinates rather than the sensor frame | -- | **No source claimed**, and it is the choice the whole design rests on: a static object stays put in room coordinates and drifts with the robot in sensor coordinates, so "has this thing been here for a minute?" is answerable in one frame and not the other. It needs odometry, which is the cost. |

**What stage 3 does not have, each removed by its own measurement**: no cross-attention association (E7), no slot-to-slot
self-attention (E6, the only O(K^2) term), no coasting head (it fired 2/0/0 times across 72,533
person-free frames and removing it cost nothing measurable), and no bound on the rescoring correction (O1: a +-4 logit
tanh silences the head rather than stabilising it).

### 5.4 Decoding, and the one parameter that was swept properly

Stage 2's per-beam logits and votes become candidates through **`nms-mean`**: beams in probability order, each kept beam's
vote a detection, every vote within 0.5 m suppressed, and each detection placed at the probability-weighted mean of the
votes it suppressed. That last clause is the difference from the official DR-SPAAM `nms_predicted_center`, which keeps the
best beam's own vote.

The radius and the decoder family were both swept at matched false positives over three seeds (17,
34): 0.4 m buys close pairs and loses far range, 0.6 m does the reverse, a range-split decoder is dominated by both its
parents, and a union of two decoders adds nothing a single threshold can exploit. **Overall recall moves less than the
seed spread across the whole family**, so 0.5 m is reported as the middle of a flat optimum rather than a tuned value.

### 5.5 What a reader should take from this section

The architecture is **one scan in, a set of object states carried out**, and its two defensible novelties are the
whole-scan context in stage 2 and the room-frame slot memory in stage 3. Everything else is either borrowed and cited
above, or was tried and removed with a number attached. The parts that look like simplifications -- a fixed-beam first
layer, hand-coded association, no attention anywhere in the memory -- are each the surviving side of a measured
comparison, and Section 6 is where the alternatives went.

## 6. Design History: Architectures Tried and Dropped

### The three full-scan architectures this project proposed before TAKHeLiPeD

**Superseded, and kept for provenance.** Sections 5.0-5.5 of this document used to propose these three; they are the
project's own first line of work, nothing has been trained on them since 2026-09, and the project keeps
`SpaceTimeCNNDetector` so the decisions made on it stay reproducible while removing the other two.

**One of them shaped everything that followed.** The 2026-09-10 history ablation on `SpaceTimeCNN` found it was a
five-frame *averager*: shuffling its temporal window cost **0.5 pp** while freezing it cost 4.1. A `T`-frame architecture
that does not care about the order of its frames is not a temporal model, and that single result is why this project
rebuilt around an explicit memory instead of a wider window -- and why the proposed detector reads **one** scan. Its
single-frame score of **63.0%** is what the acceptance criteria were written against.

The citation audits below were done against each cited paper and several did not survive; they are kept verbatim because
the method is reusable and because a retracted citation is worth more on the record than off it.

#### 6.1 Design choices that apply to all three

**Raw scan representation.** See Section 4.2 — `(T, N_beams, 1)`, no Cartesian channels.

**Rotating buffer for the `T`-frame window.** Because there's no realignment step required for correctness, maintaining the `T`-scan window at inference time reduces to a fixed-size circular buffer: evict the oldest scan, append the newest, O(1) per measurement. This is already implemented — `LiveDataset.push_measure()` (`library/takheliped/datasets/live_dataset.py`) uses a `collections.deque(maxlen=time_frame)`, which evicts the oldest entry automatically on `append()`.

**What got dropped, and why.** This project previously had four full-scan detector classes; two were removed for violating the non-recursive constraint (Section 2, constraint 1) — see the two removed classes below for what they were and why they were tried. What's left, `SpaceTimeCNNDetector` and `FullScanTCNDetector`, were already non-recursive before that constraint was stated explicitly; `TemporalUNetDetector` (Architecture C) was added afterward as a controlled ablation against LFE (Section 6.4).

#### 6.2 Architecture A — Joint Space-Time CNN (`SpaceTimeCNNDetector`)

**What it does:** reshapes the input to `(1, 1, N_beams, T)` and treats it like a 1-channel image, where the height axis is the beam index and the width axis is time. A stem + two dilated "joint" 2-D conv blocks mix beam and time together from the very first layer; multi-scale Inception-style blocks (parallel branches at kernel sizes 3/5/9, increasing dilation) then specialize along the beam axis (for scale-invariance — near people are wide in beam-space, far people are narrow) and the time axis (for motion).

**Explainability, verified against each cited paper (Section 2.1.1 has the audit methodology) — not every claimed inspiration held up equally well:**

| Block | Borrowed from | Why |
|---|---|---|
| Residual skip connections everywhere | He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 (ResNet) | **Verified accurate.** Every block does `out + skip(x)`, with a 1×1 projection shortcut when channels change — a textbook ResNet shortcut, faithfully implemented (`_JointConvBlock`, `_MultiScaleBlock`, `DilatedScanBackbone`). |
| Squeeze-and-Excitation channel gating | Hu, Shen, Sun, *Squeeze-and-Excitation Networks*, CVPR 2018 | **Verified accurate.** `_SEBlock`'s global-avg-pool → 2-layer bottleneck MLP → sigmoid → channel-wise multiply matches Hu et al. almost line-for-line. |
| Multi-branch, multi-kernel-size blocks merged via 1×1 conv | Szegedy et al., *Going Deeper with Convolutions*, CVPR 2015 (Inception/GoogLeNet) | **Loose inspiration, not a faithful port.** `_MultiScaleBlock` does run parallel kernel-size branches concatenated and 1×1-projected — the core motif is real — but it diverges from actual Inception: branches use anisotropic `(k,1)`/`(1,k)` kernels along a single axis rather than square 2D multi-scale kernels, there's no pre-branch 1×1 bottleneck (Inception's actual compute-saving trick), and SE + residual are bolted on, which GoogLeNet's Inception module never had. A person's beam-width varies 4× between near and far range (Section 1), which is the real motivation for the multi-kernel idea, independent of how closely it tracks GoogLeNet specifically. |
| Joint (not factorized) space-time convolution in the early layers, cited as video-CNN literature (e.g. C3D) | ~~Tran et al., *Learning Spatiotemporal Features with 3D Convolutions*, ICCV 2015 (C3D)~~ | **Inaccurate citation — removed.** C3D's defining feature is a *true 3D convolution* over two spatial axes plus time. This architecture has only one spatial axis (beam index); the "joint" stem/blocks are ordinary `Conv2d` over a beam×time grid, not a volumetric 3D kernel. Citing C3D overstates a kinship to volumetric video CNNs this design doesn't have. No single published architecture was found that matches this beam×time-grid treatment closely enough to cite directly (it doesn't match range-image LiDAR CNNs like SqueezeSeg/RangeNet++ either, which use azimuth×elevation, not beam×time) — **the honest framing is that this is an original design combining the ResNet/SE/Inception-style ideas above, not a port or close variant of any single published architecture.** |

#### 6.3 Architecture B — Causal TCN + Spatial CNN (`FullScanTCNDetector`) -- **retired 2026-10-31**

**What it does:** a small causal temporal-convolutional stack runs over each beam's own `T`-frame history *first* (collapsing time to a single per-beam summary), and only then does the spatial `DilatedScanBackbone` mix across beams — so spatial mixing has access to motion-aware features from the start, which Architecture A's joint-from-layer-1 design has to learn implicitly instead.

| Block | Borrowed from | Why |
|---|---|---|
| Causal dilated 1-D convolution, "chomp" padding | Bai, Kolter, Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*, arXiv 2018 (coined "TCN" in this sense); causal dilated convs originate in van den Oord et al., *WaveNet*, arXiv 2016 | A feed-forward, fully parallel alternative to recurrence (GRU/LSTM) with the same left-to-right dependency structure — directly satisfies constraint 1 while keeping order-sensitivity (unlike plain mean-pooling, which is permutation-invariant in time). **Verified against the paper's official reference implementation (`locuslab/TCN`): this is a *simplified* TCN block, not a faithful port** — see the deviation list below. |
| Dilated 1-D conv stack, dilation 1→2→4→8, residual skip (`DilatedScanBackbone`) | He et al. (ResNet); dilated convs from Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*, ICLR 2016 | Receptive field grows exponentially (3→7→15→31 beams) with only linear parameter growth — covers a standing person (~12 beams at 2 m) without a hand-picked fixed window. **Verified**: the dilation schedule matches Yu & Koltun, and there is a real skip connection — but it is *one* residual wrapping the entire 4-layer stack end-to-end, not He et al.'s pattern of a shortcut around every ~2-conv block. Should be described as "a single global residual wrapper," not "ResNet-style residual learning." |

**Deviations from the canonical TCN block (`locuslab/TCN`'s `TemporalBlock`), confirmed by direct comparison:** this repo's `_TemporalTCNBlock` uses **one** dilated causal conv per block where the reference uses **two** (compensated by stacking two single-conv blocks at dilations 1, 2 — 2 total conv layers here vs. 4 in two canonical blocks at the same dilations); **GroupNorm instead of weight normalization** (not documented as a substitution anywhere in the code); only **two dilation levels** (1, 2) rather than the reference's arbitrary-depth schedule (receptive field 7 is just enough to cover T=5, but this is a materially shallower network than "a TCN" in the general sense); and **no final activation after the residual sum** (the reference applies `ReLU(out + res)`; this repo returns `out + skip(x)` directly). The residual connection itself and the causal chomp padding size are both correct. These are reasonable efficiency simplifications for a fixed T=5, B=1 inference setting — but the architecture should be described as **"a simplified causal TCN block, following Bai et al.'s general design but not a faithful port of their reference implementation,"** not as "a TCN" without qualification.

**Architecture A vs. B is a deliberate ablation, not two unrelated designs:** "should space and time be fused jointly from layer 1, or should time be collapsed first and space handled afterward?" is analogous to the question studied for video CNNs by Xie et al., *Rethinking Spatiotemporal Feature Learning: Speed-Accuracy Trade-offs in Video Classification*, ECCV 2018 (joint 3-D convolution vs. factorized 2-D-spatial + 1-D-temporal designs). Architecture A is the "joint" point in that design space; Architecture B inverts the factorized order further by doing time *before* space rather than after.

#### 6.4 Architecture C — LFE-with-Time U-Net (`TemporalUNetDetector`) -- **retired 2026-10-31**

**What it does:** a standard 1-D U-Net backbone (Ronneberger et al., MICCAI 2015) with the single-channel input replaced by T-channel input (one channel per historical scan). Operates over the beam axis — each encoder stage halves N_beams by MaxPool1d(2), the bottleneck sees the full scan compressed 8×, and the decoder upsamples back with skip connections from each encoder stage restoring spatial precision. Default head is heatmap (matching LFE-Peaks).

**Verified against the canonical U-Net definition — correct, no bugs.** All six defining properties were checked directly against the code: symmetric 3-stage encoder/decoder depth, a genuine two-conv "double conv" block at every stage, MaxPool1d downsampling (not strided conv), skip connections via channel-wise **concatenation** (not addition — confirmed no accidental ResNet-style shortcut bug), a bottleneck stage, and `F.interpolate(size=skip.shape[-1])` upsampling that exactly matches each skip's spatial size regardless of non-power-of-2 beam counts (450, 720). This is a faithful, correctly-implemented U-Net.

**Correction — this is *not* actually "LFE's backbone + time."** The original framing below ("Architecture C adds only temporal context to LFE's backbone and head, isolating temporal contribution") was checked directly against the FROG paper's description of LFE's real architecture (§4.1) and does not hold up: LFE's own backbone is **not** a textbook U-Net. It's three residual blocks, each containing three depthwise-separable convs at kernel sizes [9, 7, 5], each with an *internal* residual addition and a "global aggregator" (global max-pool concatenated at every position) — none of which `TemporalUNetDetector` has. LFE also keeps channel width roughly constant at 32 (bumping to 64 only at the deepest level) and downsamples by 2× and 3× (chosen so that 450-point scans divide evenly), whereas this repo's `TemporalUNetDetector` doubles channels every stage (C→2C→4C→8C) and downsamples by three successive ×2 pools. LFE uses BatchNorm; this repo uses GroupNorm.

So `TemporalUNetDetector` is honestly **a fresh, textbook U-Net given a temporal input** — not LFE's own backbone with time added. That's a legitimate, defensible architecture in its own right (see the citation table below), but the ablation framing needs correcting: Architecture C isolates "**temporal context + a from-scratch U-Net backbone**" against LFE, not "temporal context only." The row below is corrected accordingly.

| Model | Backbone | T | Head | What changes vs previous row |
|---|---|---|---|---|
| LFE-Peaks | LFE's own backbone (3 residual blocks, depthwise-separable multi-kernel convs, constant ~32ch, global aggregator) | 1 | heatmap | — |
| **Architecture C** (TemporalUNet + heatmap) | **Canonical U-Net** (symmetric encoder-decoder, doubling channels, MaxPool/concat-skip — *not* LFE's own backbone topology, see correction above) | **5** | **heatmap** | **+temporal context, and a different (though comparably-scoped) backbone** |
| Architecture A + heatmap (SpaceTimeCNN) | dilated 2D CNN | 5 | heatmap | backbone only |
| Architecture A + drow (SpaceTimeCNN) | dilated 2D CNN | 5 | DROW votes | head only |
| Architecture B + drow (FullScanTCN) | TCN + dilated 1D CNN | 5 | DROW votes | fusion order |

| Block | Borrowed from | Why |
|---|---|---|
| Encoder-decoder with skip connections | Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015 | Skip connections restore fine beam-level precision lost by pooling: the bottleneck encodes "is there a cluster of short-range readings here?" globally; the skip at E1 restores exactly which beam carries that reading. |
| T input channels | Same strategy as Architecture A's stem `Conv2d(1, C, 3×3)` treating T as the width axis | The simplest way to extend a single-frame U-Net stem to multi-frame input — not literally LFE's own stem (LFE's backbone is not this U-Net topology, see the correction above), but the same general idea of putting T in the channel dimension of the first layer. |
| GroupNorm instead of BatchNorm | Wu & He, ECCV 2018 | LFE's Keras model uses BatchNorm, which degrades at B=1 inference; GroupNorm avoids that failure mode. Framed here purely as a normalization choice — it is not, by itself, what makes this backbone differ from LFE's (see the backbone-topology correction above; GroupNorm is one of several differences, not the only one). |
| BEAM_BATCH=True (vs BEAM_BATCH=False for A and B) | DrSpaamDetector (same flag) | The U-Net pools over the beam axis: flattening the batch to (B×N, T, 1) would let MaxPool1d pool across scan boundaries and corrupt the encoder-decoder alignment. |
| MaxPool1d(2) + F.interpolate(size=skip.shape[-1]) | Standard U-Net | 720 beams (FROG) and 450 beams (DROW) are not powers of 2; matching the skip's exact size avoids padding artifacts. |

**What the U-Net skip connections do and do not do.** A common misreading: skip connections do NOT directly connect beam 0 to beam 719. They connect each *encoder layer* to its *mirror decoder layer at the same spatial resolution*. What connects distant beams indirectly is the bottleneck, where the N//8-beam compressed representation has a large effective receptive field through the Conv1d(k=3) layers.

#### 6.5 Cross-cutting hyperparameters

| Hyperparameter | Value | Why |
|---|---|---|
| Time window `T` | 5 frames | At a typical robot update rate of ≈ 10 Hz, T=5 covers 500 ms — long enough to observe a single walking half-cycle (≈ 400–600 ms per step, Winter 1990). |
| Dropout | 0.1 | Light regularisation; output heads are regularised by the data volume (FROG's train split is 108,356 annotated frames — every scan is labeled, Section 3.1 — measured directly during Section 8's evaluation run, correcting an earlier ≈20k estimate here). |
| GroupNorm | largest power-of-2 group count | Wu & He, *Group Normalization*, ECCV 2018 — batch-size-independent, unlike BatchNorm at inference `B=1`. |

<details>
<summary>Per-architecture design-choice tables (channel widths, kernel sizes, receptive fields)</summary>

#### Architecture A — SpaceTimeCNNDetector

| Design choice | Value(s) | Origin & reasoning |
|---|---|---|
| Base channels `C` | 96 | GoogLeNet/Inception's second-stage channel count. For 3-branch parallel blocks of C/3 = 32 ch each, 96 prevents channel collapse; fits within a ~2–3M parameter budget on FROG-scale scans. |
| Stem | 1 × `Conv2d(1, C, 3×3)` | Minimal entry point, lifting 1 input channel to C. |
| Joint blocks | 2 × `Conv2d(C, C, 3×3)` at dilations (1,1) and (2,2) | Borrowed from DeepLab v3 / ASPP (Chen et al., ICLR 2018) — two dilation levels build a modest receptive field on both axes before the factorized multi-scale stages. |
| Spatial stages | default 3 (`n_spatial_stages`), dilations **1, 4, 16** (optional 4th: 64) | Powers-of-4 (WaveNet convention) cover more angular extent with fewer stages: 3 stages + k=9 branches give a 177-beam receptive field (≈ ±44° at 0.5°/beam). |
| Spatial kernel sizes | (3, 5, 9) | At 0.5°/beam: a person at 2 m subtends ≈ 28 beams; at 8 m ≈ 7 beams — parallel branches let the network learn which size to weight (Inception motivation). |
| Temporal stages | 2 × `_MultiScaleBlock` on the time axis, kernel sizes (3, 5, 7) | Stage 1 (k=3): velocity-like patterns; Stage 2 (k=5, applied to Stage 1's output): acceleration-like patterns, reaching the full T=5 window. |
| SE reduction ratio | 8 | Default from Hu et al. (CVPR 2018); 12-channel bottleneck for C=96. |
| Mean collapse over T | — | Motion is already encoded in the channel dimension after the temporal stages; mean-pooling discards the raw T axis without losing information. |

#### Architecture B — FullScanTCNDetector

| Design choice | Value(s) | Origin & reasoning |
|---|---|---|
| TCN channel width | 64 | Smaller than Architecture A's 96 — the TCN stage only summarizes T, it isn't the main spatial-reasoning stage. Matching `tcn_channels = backbone_channels = 64` avoids an extra projection at the handoff. |
| Number of TCN layers | 2, dilations **1, 2** | With kernel_size=3: total receptive field = 1 + 2×1 + 2×2 = 7 > T=5. Two causal layers are the minimum to cover the full 5-frame window. |
| Causal "chomp" padding | pad left by `(k−1)×dilation`; drop trailing `2×dilation` positions | Guarantees output position `t` depends only on input positions `≤ t` — same left-to-right dependency as a GRU, via masked convolution instead of recurrence. |
| Last-timestep selection `[:, :, -1]` | — | The causal TCN output at `t=T−1` has seen all `T` prior steps; equivalent to a GRU's final hidden state, without the permutation-invariance of mean-pooling. |
| DilatedScanBackbone | 4 × `Conv1d(C, C, 3)` at dilations **1, 2, 4, 8**; 1×1 end-to-end residual skip | Receptive field = 1 + 2×(1+2+4+8) = 31 beams ≈ ±7.5° ≈ 0.8 m at 3 m range — spans a standing person's shoulder width (≈ 0.5 m) with margin. |

#### Architecture C — TemporalUNetDetector

| Design choice | Value(s) | Origin & reasoning |
|---|---|---|
| Base channels | 32 (`unet_channels`) | Four stages: 32→64→128→256 channels, ~650k total parameters — lighter than SpaceTimeCNN (≈1-2M). |
| Number of encoder stages | 3 | Three MaxPool1d(2) stages compress 720 beams to 90 in the bottleneck. |
| Bottleneck channels | 8C = 256 | Standard U-Net doubling per stage. |
| Decoder upsample | `F.interpolate(size=skip.shape[-1], mode='linear')` | `ConvTranspose1d` introduces checkerboard artifacts at non-power-of-2 input sizes; linear interpolation exactly matches the encoder's spatial size. |
| Default head | heatmap | Matches LFE-Peaks, making Architecture C the cleanest extension of LFE; `--head drow` available for ablation. |

</details>

#### 6.6 Alternative detection head — Gaussian heatmap (`--head heatmap`)

Both Architecture A and B supported a heatmap head as a drop-in replacement for the default DROW-style head; Architecture C defaulted to it. TAKHeLiPeD's head is DROW's (Section 5.2) and has no heatmap variant. Everything else (backbone, training loop, evaluation) is unchanged. This is an **ablation**, not the primary method: the DROW head is kept as default elsewhere because it keeps the comparison with DROW/DR-SPAAM/Li2Former head-neutral.

| Design choice | Value | Origin & reasoning |
|---|---|---|
| Target type | 1D Gaussian heatmap over N_beams; one Gaussian per annotated person, summed and clipped to [0, 1] | CenterNet (Zhou et al., *Objects as Points*, CVPR 2019) object-center heatmap targets, applied in 1D. |
| Gaussian width σ | **2 beams** (`--heatmap-sigma`, default 2.0) | FWHM ≈ 4.7 beams ≈ 2.35° at 0.5°/beam. σ=1 is too sparse; σ≥4 lets adjacent-person Gaussians overlap at typical ≤1 m inter-person spacing. |
| Loss | Weighted BCE (`pos_weight = n_neg / n_pos`, clamped to 200) against the soft Gaussian target | Compensates the ≈50:1 background-to-foreground ratio; the soft target spreads gradient over ≈2σ beams rather than only the exact peak. |
| Output head | `nn.Linear(C, 1)` | Strictly simpler than the DROW head's two branches — if it achieves comparable AUC with fewer parameters, that is evidence vote regression was the weak link, not the backbone. |
| Decoder | `scipy.signal.find_peaks(sigmoid(output), height=0.3, distance=5)` | `height=0.3` suppresses background noise; `distance=5` beams (≈2.5°, ≈0.17 m at 2 m) separates peaks below typical inter-person spacing but above the Gaussian FWHM. |
| Why it may outperform the DROW head for full-scan architectures | — | The DROW vote-regression head was designed for cutouts, where a beam at the cluster edge must predict an offset without seeing the cluster center. Full-scan backbones (31–177 beam receptive fields) *do* see the cluster center, so a heatmap peak is a more direct target. |
| Evaluation compatibility | — | The decoder outputs (x, y, confidence) triplets placed in column 3 (person class) of the same `(N_dets, 4)` array `_process_detections`/`_prec_rec_2d` expect — no pipeline changes needed. |

---


This project previously had four full-scan detector classes; two were removed for violating the "non-recursive only" constraint (Section 2). Kept here as a record of what was tried and why — not part of the current comparison.

### FullScanCNNDetector — removed

Used a GRU for temporal aggregation after a dilated 1D CNN backbone processed each timestep independently:

```
For each timestep t independently:
  Conv1d(3,    64,  kernel=3, dilation=1 ) → receptive field  3 beams
  Conv1d(64,  128,  kernel=3, dilation=2 ) → receptive field  7 beams
  Conv1d(128, 256,  kernel=3, dilation=4 ) → receptive field 15 beams
  Conv1d(256, 256,  kernel=3, dilation=8 ) → receptive field 31 beams
  Conv1d(256, 256,  kernel=3, dilation=16) → receptive field 63 beams
  → (N_beams, 256) per timestep

Temporal: GRU over T, per beam → (N_beams, 256)
Detection heads: Conv1d(256, 4) + Conv1d(256, 2)
```

Dropped because the GRU violates the non-recursive constraint. The class was deleted from `full_scan.py`.

### FullScanTransformerDetector — removed

Used global multi-head self-attention over all N_beams simultaneously, after a dilated CNN backbone:

```
Full-scan dilated CNN backbone  → (N_beams, T, C)
BeamSelfAttention               → each beam attends to all N_beams (at each T)
Temporal mean-pool over T       → (N_beams, C)
Detection heads
```

The most expressive beam-level architecture in the family (content-adaptive, global beam-to-beam attention via a `N_beams × N_beams = 202,500`-entry attention matrix per layer), but self-attention isn't a CNN/TCN primitive, so it violates constraint 1 — and in the one same-footing benchmark run available, it was both the slowest (~1.5 s/scan on CPU) and lowest-scoring of the four full-scan models. Class deleted, along with the now-unused `BeamSelfAttention` helper. An earlier version used a GRU for temporal aggregation here too; it was replaced with mean-pooling since at T=5 the recurrence added negligible benefit while blocking DirectML — but mean-pooling is permutation-invariant in time, so this architecture structurally cannot use motion direction (approaching vs. receding) at all, unlike FullScanTCNDetector (Section 6.3).

### Architecture comparison (including removed architectures, for provenance)

| Architecture | Beam communication | Temporal | Fusion order | Input representation | Status |
|---|---|---|---|---|---|
| DrowDetector | None (per-beam cutout) | Fixed sum | space-then-time | Polar range only | active |
| DrSpaamDetector | Local (±5 beams, auto-regressive) | Learned blending | joint (auto-regressive) | Polar range only | active |
| ~~FullScanCNNDetector~~ | Local → growing (dilated, up to ±15 beams) | GRU | space-then-time | (r, x, y) full scan | **removed** |
| SpaceTimeCNNDetector | Local (spatial + temporal jointly) | Implicit (2D conv) | joint | raw range only, full scan, unaligned by default* | active |
| ~~FullScanTransformerDetector~~ | Global (all N beams) | Mean-pool | space-then-time | (r, x, y) full scan | **removed** |
| FullScanTCNDetector | Local → growing (dilated, up to ±15 beams) | Causal TCN | **time-then-space** | raw range only, full scan, unaligned by default* | **retired 2026-10-31** (code at `98b0716`) |
| TemporalUNetDetector | Global (bottleneck) + local (skips) | T input channels | joint | raw range only, full scan, unaligned by default* | **retired 2026-10-31** (code at `98b0716`) |
| Li2FormerDetector | None (per-beam cutout) | Transformer (T steps) | time-then-space | Polar range only | active |
| LFEPeaksDetector / LFEPPNDetector | Global (U-Net, full scan) | None (single scan) | n/a | Normalised range only | active |

\* `--align-scans` (default on) applies odometry rotation correction; see Section 4.3.

All active detectors are accessible via `takheliped.detectors.DETECTOR_REGISTRY`; the trainable ones (no published weights) via:

```bash
python train.py --detector drow|drspaam|spacetime_cnn|li2former
```

---

## 7. Related Work

### 7.1 Cutout-based detectors — see Section 3 for full technical detail

- **DROW** — Beyer, Hermans, Leibe, arXiv:1603.02636 / arXiv:1804.02463.
- **DR-SPAAM** — Jia, Hermans, Leibe, IROS 2020, **arXiv:2004.14079** (this document previously cited `2004.14064`, an unrelated paper — a one-digit transcription error, now fixed).
- **Li2Former** — Yang et al., IEEE TIM 2024, DOI: 10.1109/TIM.2024.3420353.

All three share the cutout: a fixed-size polar window per beam, processed by a per-beam CNN with no (DROW) or only local (DR-SPAAM, ±5 beams) cross-beam communication during feature extraction, and no (DROW), auto-regressive (DR-SPAAM), or temporal-attention (Li2Former) handling of the time axis.

### 7.2 Full-scan / no-cutout detectors — is this novel?

**Short answer: the full-scan idea itself is not unprecedented, but the specific combination this research proposes — full-scan + raw/unaligned-by-default input + multi-frame temporal context + beam-classification-with-vote-regression, using only non-recursive primitives — appears to be.** Three prior works are close enough to discuss directly:

1. **LFE-Peaks / LFE-PPN** — Amodeo et al., Frontiers in Robotics and AI, 2025, arXiv:2306.08531. **This is the closest prior work.** It applies a 1-D U-Net FCN directly to the raw, full-scan range vector (no cutout) — the same "give the network the whole raw scan" idea used here, including the non-Cartesian, single-channel input (Section 3.4). The key difference: LFE is **single-scan only** — no temporal window at all. This research's contribution relative to LFE is adding the `T`-frame time axis as a first-class input dimension via three different non-recursive fusion strategies (Section 5).

   **Relationship to "extending LFE."** Both Architecture A and B can be read as principled extensions of the LFE spatial idea:

   - *Replace the encoder–decoder with dilated convolutions.* LFE's U-Net compresses the beam axis then reconstructs it via upsampling + skip connections. Architectures A and B use dilated convolutions with `same` padding throughout — the beam axis is never downsampled, so no decoder is needed. This is the same substitution DeepLab (Chen et al. 2015) made in image segmentation: dilated ("atrous") convolutions expand the receptive field without sacrificing spatial resolution.
   - *Add the temporal axis, via three fusion strategies.* Architecture A fuses space and time jointly from layer 1; Architecture B summarizes time first via a causal TCN, then mixes space; Architecture C gives LFE's general "full-scan, U-Net-family backbone + heatmap head" idea a temporal input, though — as corrected in Section 6.4 — via a from-scratch canonical U-Net rather than a literal port of LFE's own multi-kernel residual backbone, so it isolates "temporal context + backbone redesign" rather than temporal context alone. Neither A nor B's question was available in LFE since it had no time axis at all.

   The detection head is also different by default: LFE finds persons via local peak detection (Peaks variant) or a proposal network (PPN variant); Architectures A and B default to DROW-style per-beam 4-class logits plus 2D vote-offset regression — the same head used by every cutout baseline, making accuracy numbers directly comparable without a bridging step. The heatmap head (Section 6.6) is the point of contact with LFE's own approach.

2. **PeTra** — Guerrero-Higueras et al., Frontiers in Neurorobotics, 2019, DOI: 10.3389/fnbot.2018.00085. Projects raw 2-D LIDAR returns into a 256×256 binary occupancy grid and segments leg positions with a full U-Net — also full-scan, also no cutout. Differs in task framing (binary occupancy-grid segmentation + a separate tracker, vs. per-beam multi-class detection + vote regression directly on the polar scan) and is markedly slower (≈300 ms/scan reported vs. single-digit-to-low-double-digit ms for the cutout baselines).
   > "the occupancy map is defined as a 256 × 256 matrix, with a resolution of about 2 cm." — Section on input representation.

3. **TCN + 2-D LIDAR precedent (different task)** — Luo, Poslad, Bodanese, IEEE IoT Journal, 2020, DOI: 10.1109/JIOT.2020.2984544. Applies a TCN to **already-extracted trajectories** to classify 15 activity types — TCN-after-detection, not TCN-for-detection. Evidence that TCNs are a known, working tool in this sensor domain, but doesn't address detection itself the way Architecture B does. Cited as precedent, not as a competing baseline.

No paper found in this search combines full-scan (no-cutout), raw input, a multi-frame temporal window, the beam-classification-plus-vote-regression detection head used by DROW/DR-SPAAM/this project, **and** an exclusively non-recursive architecture. That combination — not any one piece alone — is the actual novelty claim to make.

### 7.3 Adjacent 3-D LiDAR literature (context, not a fair baseline)

Full-scan, no-cutout CNNs are the *standard*, not the exception, in 3-D LiDAR object detection — range-image-based detectors (e.g. Sun et al., *RSN: Range Sparse Net*, CVPR 2021; *Fully Convolutional One-Stage 3D Object Detection on LiDAR Range Images*, 2022) run ordinary 2-D convolutions over the whole range image. Useful context for why "full-scan CNN" is a reasonable thing to try, but these papers are 3-D, multi-object, autonomous-driving-scale, and not a fair comparison row for this project's 2-D, person-only, robot-scale setting.

### 7.4 Person tracking: what this project must cite, and what it suggests (surveyed 2026-09-28)

TAKHeLiPeD's stage 3 associates candidates with slots, keeps an existence score per slot, coasts through misses and retires a slot when its score fades.
That is a tracker in structure, even though it is scored as a detector, so the literature it will be judged against is multi-object tracking (MOT) as much as person detection.
Until this survey the repository cited only SORT, the MOTR family, CenterTrack, MAD, Tokmakov et al. 2021 and the classical laser trackers of §2.2.
Venues below were checked against abstracts, proceedings pages or code, not re-read in full — the standard of `PROPOSAL.md` §13.

#### 7.4.1 Six claims the tracking literature qualifies

| claim, as this repository states it | what the literature says | consequence |
| --- | --- | --- |
| "A post-hoc tracker only ever sees detections that survived the threshold" (§3.5, `../memory/dataset-properties.md`) | Not even true of this repository's SORT baseline, which is fed every candidate down to 0.01 (`replay_sort`, `tracker_sweep.py`) -- SORT sees them but only filters, reporting each with its own score. **CBMOT** (below) raises a detection's score from its track's confidence, which is the capability the memory is credited with. **ByteTrack** (Zhang et al., *ECCV* 2022, arXiv 2110.06864) associates *every* box, matching low-score detections to still-unmatched tracks in a second pass, precisely to recover occluded people. **OC-SORT** (Cao et al., *CVPR* 2023) re-associates lost tracks from their last real observation | SORT is not the strongest post-hoc baseline. The one that tests "memory inside the detector" is ByteTrack with CBMOT's score refinement on the *same* 64 candidates, sub-threshold ones included (E14), plus CBMOT's rule on the memory's own bookkeeping (E15) |
| The slot value rule is this project's design (`PROPOSAL.md` §5.5) | `v <- v + gain * (1 - v) * s` is **CBMOT**'s "multiplication" score update `c = 1 - (1 - c)(1 - s)` generalised by a gain (Benbarka, Schröder & Zell, *IROS* 2021, arXiv 2107.04327); CBMOT also decays unmatched tracklets (by a constant per step, where TAKHeLiPeD decays exponentially in seconds) and deletes them on score rather than on a miss count. Track existence as a recursively updated probability goes back to **IPDA** (Mušicki, Evans & Stanković, *IEEE Trans. Automatic Control* 1994) | Cite CBMOT and IPDA for the value rule, and keep "ours" only for value-ranked *replacement*, which never fires on FROG. D2 (latest score instead, +0.60 pp) is CBMOT's count-based-against-confidence-based comparison, where confidence-based won by up to +1.83 AMOTA on nuScenes — a contrast worth one sentence in the write-up |
| In-network temporal state for 2D range data exists only as DR-SPAAM's template (§3.5, before this survey) | **Deep Tracking** (Ondruska & Posner, *AAAI* 2016) and **Deep Tracking on the Move** (Dequaire et al., *IJRR* 2018, from a moving platform) run a recurrent network over raw 2D laser scans and learn to keep occluded objects in memory. `PROPOSAL.md` §12 already lists them as an alternative, but §3.5's novelty argument did not | The surviving claim narrows again: **object-keyed**, and scored as person detection on a public benchmark. Their memory is an occupancy grid keyed by place, the addressing `../memory/rejected-ideas.md` shows failing when it is hand-built |
| Memory acting *before* the threshold is what separates TAKHeLiPeD from a tracker (§3.5, `PAPER.md`) | This is the defining idea of **track-before-detect** (TBD): integrate unthresholded evidence over time and declare a weak target only once its track is convincing (particle-filter TBD, Salmond & Birch, *American Control Conference* 2001; a learned TBD, Fishel et al., *ICASSP* 2024). In video detection, **Seq-NMS** (Han et al., arXiv 1602.08465, 2016) rescores weak detections from high-scoring linked ones | Name stage 3 a **learned, causal, object-keyed track-before-detect over a detector's sub-threshold candidates**. That is accurate, citable and still distinctive; "before the threshold" alone is not |
| JRDB "ships 2D and 3D person tracking benchmarks" (§3.5, before this survey) | JRDB's 2D tracking benchmark is **image-plane** boxes in panoramic video; its 3D benchmark is **point clouds**. It has no 2D-laser benchmark ([jrdb.erc.monash.edu/benchmark](https://jrdb.erc.monash.edu/benchmark/)); tracking is ranked by MOTA and also scored with OSPA, CLEAR-MOT, HOTA and identity metrics | A 2D-laser tracking result on JRDB means projecting the 3D tracks and their identities to the ground plane on train/val, outside the leaderboard; say so wherever it is quoted |
| AP conceals a constant absolute false-positive rate, so a metric that charges for it is needed (`PAPER.md`) | **GOSPA** (Rahmathullah, García-Fernández & Svensson, *FUSION* 2017, arXiv 1601.05585) is an established metric on finite sets of *point* targets that decomposes into localisation error, missed targets and false targets, without normalising by cardinality — the per-frame FP/FN accounting `PAPER.md` builds by hand. **OSPA** and **OSPA(2)** (Nguyen, Rezatofighi et al., *TPAMI* 2023) are JRDB's own | Cite GOSPA as the metric the argument calls for, and report it beside AP (E16); it needs no identities, so it works on FROG |

#### 7.4.2 Laser people tracking: the lineage to cite

| work | what it does | where it applies here |
| --- | --- | --- |
| Arras, Grzonka, Luber & Burgard, *ICRA* 2008 | multi-hypothesis leg tracker: legs tracked separately, people as leg pairs, **occlusion probabilities adapted to the situation** | O2: an occluded person should coast and a vanished phantom should not (E19) |
| Luber, Tipaldi & Arras, *IJRR* 2011, "Place-dependent people tracking" | learns per place where people appear and disappear, as priors for the tracker | the working form of place-keyed memory: it pays when a platform revisits places for long, which is exactly `../memory/rejected-ideas.md`'s reopen condition for role C |
| Luber & Arras, *RSS* 2013; Linder, Breuers, Leibe & Arras, *ICRA* 2016 (SPENCER) | social-group tracking; laser and RGB-D tracking in dense airport crowds, released as a ROS framework | group interaction is what the slot exchange was meant to learn, and E6 found it earns nothing on FROG — a contrast to state. SPENCER is also the ready-made deployment baseline for `../TODO.md` §E |
| Leigh, Pineau, Olmedo & Zhang, *ICRA* 2015 | leg tracker, the classical baseline of DROW and Li2Former | already cited (§2.2) |
| Guerrero-Higueras et al., *Frontiers in Neurorobotics* 2019 (PeTra) | its title is a *tracking* paper: U-Net leg segmentation plus leg-pair tracking | already cited as a detector (§7.2); cite it as a tracker too |
| Aguirre & García-Silvente, *Neural Computing and Applications* 35, 2023 | leg detector trained on camera auto-labels, plus a Kalman tracker, reported above Leigh's | self-supervision (E18) |
| Jia, Steinweg, Hermans & Leibe, *ICRA* 2021 | 2D-LiDAR detectors trained on camera pseudo-labels, close to manual-label performance | self-supervision (E18); same group and code base as DR-SPAAM |
| Plozza et al., *SAS* 2024 (arXiv 2412.15000) | DR-SPAAM + Norfair, MOTA 85.45%, 20 Hz on a Jetson Xavier NX | already cited (§3.5); its recordings are the transfer test |
| Arreghini, Nava, Carlotti, Paolillo & Giusti, arXiv 2607.21309 (July 2026) | planar-LiDAR person detection and 2D pose from factorised space-time blocks over **30 scans (3 s at 10 Hz)**, odometry-reprojected; a Kalman filter tracks in field tests; **65.9 / 66.4% AP on FROG** at d = 0.5 m, 2.9-3.4 ms on a robot CPU, ~40k parameters, trained by cross-modal self-supervision on the authors' own data | the newest published FROG detector, and a temporal one: a 3 s window lands at LFE's level, which agrees with `PAPER.md`'s claim that a window is not the lever. Confirm its training regime (zero-shot or FROG-trained) before it enters `../memory/performance-log.md` |
| Wang, Thorpe, Thrun, Hebert & Durrant-Whyte, *IJRR* 2007 (SLAMMOT); Vu & Aycard, *ICRA* 2009 | detection and tracking of moving objects (DATMO) from a moving laser platform, separating static from dynamic structure | the classical frame for room-coordinate slots (D1) and odometry drift (E2, E11). Vu & Aycard is prof. Aycard's own laser DATMO work: context for the citation request, **not** the reference for `AlgorithmicDetector` |

#### 7.4.3 Tracking methods closest to stage 3

| work | mechanism | relation to TAKHeLiPeD |
| --- | --- | --- |
| Tracktor (Bergmann, Meinhardt & Leal-Taixé, *ICCV* 2019) | the detector's own regression head carries last frame's boxes forward, so the detector *is* the tracker | a detector-in-the-loop precedent for E12's feedback, beside CenterTrack (cited) |
| Detect to Track and Track to Detect (Feichtenhofer, Pinz & Zisserman, *ICCV* 2017) | joint detection and cross-frame regression; tracks rescore detections | the video-detection precedent for "tracking raises detection AP" |
| MOTRv2 (Zhang, Wang & Zhang, *CVPR* 2023) | a pretrained detector's proposals become the queries of an end-to-end tracker | the transformer form of stage 2's candidates feeding stage 3 |
| SimTrack (Luo, Yang & Yuille, *ICCV* 2021); PnPNet (Liang et al., *CVPR* 2020) | joint detection and tracking from raw point clouds, association, birth and death read off one map; tracking in the loop of an end-to-end LiDAR network | "memory inside the detector" in 3D LiDAR, beside MAD (cited) |
| 3D-MAN (Yang et al., *CVPR* 2021); PF-Track (Pang et al., *CVPR* 2023) | a memory bank of past proposals attended by the detector; past and future reasoning over object queries, cutting ID switches by 90% | same; PF-Track's future reasoning is what stage 3's constant-velocity prediction does by rule |
| Tokmakov, Jabri, Li & Gaidon, *ICML* 2022 | object permanence learned **self-supervised**, by a random walk along memory | slots trained on unlabelled recordings (E18) |
| ImmortalTracker (Wang et al., arXiv 2111.13672) | never terminates a track; predicts through darkness | E1's "never emptied" is already its best row (83.88%); an immortal-slot arm costs one evaluation |
| SimpleTrack (Pang et al., *ECCV Workshops* 2022) | decomposes 3D MOT into pre-processing, association, motion model and life cycle; two-stage association | the vocabulary for stage 3's fixed rules in a write-up |
| GNN-PMB (Liu et al., arXiv 2206.10255) | Poisson multi-Bernoulli filter on LiDAR detections, with an existence probability per track | the random-finite-set statement of a slot's value |
| DeepMOT (Xu et al., *CVPR* 2020) | a differentiable Hungarian proxy trains trackers on MOTA and MOTP | the relaxation D5 names for making spawn and eviction trainable |
| Schöller, Aravantinos, Lay & Knoll, *RA-L* 2020 | a constant-velocity model beats learned pedestrian predictors | justifies stage 3's constant-velocity slot prediction |

#### 7.4.4 Metrics

| metric | needs identities | fits |
| --- | --- | --- |
| GOSPA (*FUSION* 2017) | no | FROG and DROW, every frame; splits into localisation, missed and false |
| OSPA; OSPA(2) (*TPAMI* 2023) | OSPA no; OSPA(2) yes | JRDB's own |
| CLEAR-MOT: MOTA, MOTP (Bernardin & Stiefelhagen, 2008) | yes | JRDB (ranked by MOTA), Plozza et al. |
| HOTA (Luiten et al., *IJCV* 2021) | its DetA no; AssA yes | DetA is a detection score; AssA needs identities |
| IDF1 (Ristani et al., *ECCV Workshops* 2016) | yes | as above |

FROG carries no identities, so only the identity-free rows apply to this project's headline dataset.

#### 7.4.5 Experiments this suggests

Proposed 2026-09-28, approved 2026-10-02, and **E14-E16 and E20-E22 run 2026-10-02/03**; the predictions and the scored outcome are in `../memory/experiments/2026-09-tracking-claims.md`. In one paragraph: SORT and ByteTrack as published lose to the bare candidates (77.40 / 76.49% against 77.66%); ByteTrack with CBMOT's track confidence, tuned on val, gains +3.30 pp (80.96%), but only with a confidence decay, since persistent phantoms otherwise saturate as people do; the proposed memory is +2.90 pp above that, every seed's interval above zero, and its edge over the tuned rule sits on occluded people and new trajectories; GOSPA ranks it best by a smaller margin (0.502 against 0.530); and the whole streaming detector runs at 12.9 ms per frame on the GPU and 19.5 ms on four CPU threads. E19 ran as S2; E17 and E18 wait for JRDB.

| # | what | cost | what it decides |
| --- | --- | --- | --- |
| E14 | ByteTrack, and OC-SORT's re-update, on the same stage-2 candidates with the sub-threshold ones included, scored by AP with a track score | evaluation only | whether the memory's +5.68 pp exceeds a 2022 post-hoc tracker given the same sub-threshold evidence — the first comparison a tracking reviewer will ask for |
| E15 | CBMOT's score refinement: rescore each candidate from its slot's rule value, which `manage_slots` already computes, with no learned head | evaluation only | the hand-coded twin of E10; with E14, whether the learned part adds anything to rules published in 2021-2022 |
| E16 | GOSPA per frame beside AP, for the published detectors, stage 2 and stage 3 | evaluation only, same pass as E14 | puts `PAPER.md`'s false-positive argument into an established metric |
| E17 | score the slots *as a tracker* (HOTA, MOTA, IDF1, OSPA(2)) where identities exist: JRDB's 3D tracks projected to the ground plane, and Plozza et al.'s mocap if they share it | needs the JRDB loader | a second result: a detector whose memory is also a competitive tracker, against DR-SPAAM + Norfair and DR-SPAAM + ByteTrack |
| E18 | self-supervised slot training, or label densification from slot tracks (Tokmakov 2022; Jia 2021; Qi et al., *CVPR* 2021, offboard auto-labelling) | a research branch | whether DROW's ~95% unlabelled scans and FROG's extra recordings can train the memory |
| E19 | an occlusion input for the coasting head: whether a nearer return lies on the slot's bearing (after Arras 2008) | one training run | O2 found the head cannot tell a remembered person from a remembered phantom; occlusion explains a person's absence and not a chair's |

E14 and E15 came first because they could falsify the headline claim at no training cost; they narrowed it instead (above).

#### 7.4.6 Who claims a *detection* gain from tracking or object memory (checked 2026-09-29)

The owner's question: does any of this literature claim that tracking raises detection accuracy, as TAKHeLiPeD's +5.68 pp over its own candidates does?
**Yes, outside 2D LiDAR; no one inside it.**
Tracking-by-detection papers (ByteTrack, OC-SORT, CBMOT, Plozza et al., PeTra, Leigh, Arras, SPENCER) report tracking metrics only (MOTA, HOTA, IDF1, localisation error), never the detector's AP.
The claims come from memory-augmented and multi-frame *detection*:

| work | data | causal | claimed detection gain |
| --- | --- | --- | --- |
| MAD (Agro et al., *CVPR* 2025) | 3D LiDAR and camera; Waymo, AV2 | yes | **+2.5 to +7.6 AP** over the detectors it wraps, all classes |
| MoDAR (Li, Qi et al., *CVPR* 2023, arXiv 2306.03206) | 3D LiDAR, Waymo; a Kalman tracker plus MultiPath++ forecasts fed back as virtual points | online: 9.1 s of past; offline: past and future | **pedestrian AP, online: +1.5 to +3.4** (L1/L2, three detectors, Table 1); the headline +7.2 / +11.1 L2 mAPH (online / offline) is mostly heading, which point detection does not score |
| Detect to Track and Track to Detect (*ICCV* 2017) | video, ImageNet VID | no: tubes linked over the whole video | 74.2 -> 79.8 mAP (+5.6) over its frame-level R-FCN |
| 3D Auto Labeling (Qi et al., *CVPR* 2021); Seq-NMS (2016) | 3D LiDAR; video | no | "significant gains", on par with human labels; weak detections rescored from linked strong ones |
| DR-SPAAM (*IROS* 2020) | 2D LiDAR | yes, ~0.15 s template | +1.9 AP on FROG (5 scans against 1): temporal, not tracking |
| Arreghini et al. (arXiv 2607.21309, 2026) | 2D LiDAR | yes, 3 s window | 65.9 / 66.4% FROG AP; its Kalman tracker only smooths field demonstrations |

What this means for the write-up:

- **TAKHeLiPeD would be the first 2D-LiDAR detector to report a detection gain from object-level memory**, as far as this search reaches: +5.68 pp AP at 0.5 m over its own candidates, three seeds.
- **The within-model gain is the defensible number, not 83.3% against 75.6%.** The latter is ours measured here against DR-SPAAM's published figure (`../memory/interpreting-evaluation.md`), and 75.6% is DR-SPAAM's, not DROW3's 73.9%.
- **Cross-domain magnitudes do not compare.** MAD's and MoDAR's gains are 3D-box AP on Waymo and AV2; ours is point AP on FROG. Cite them as the same phenomenon in other sensors, never as a smaller number.
- **E14 decides what the gain is attributed to, not whether it exists.** If ByteTrack on the same candidates recovers most of it, the finding "tracking raises 2D-LiDAR detection AP by several points" is still unclaimed on this sensor; the novelty then moves from the learned memory to the finding and its cheapest mechanism.
  **Decided 2026-10-03 (§7.4.5): both halves.** A tuned ByteTrack + CBMOT recovers 3.30 of the memory's 6.20 pp and the learned state the remaining 2.90, so the write-up reports a detection gain from tracking on 2D LiDAR, which no one has published, and a learned memory that clearly beats the best rule.

#### 7.4.7 Classical trackers on the published detectors

The same trackers on LFE-Peaks' and LFE-PPN's detections (`../utils/tracker_sweep.py --tracker byte / byte-cbmot`), read as `../docs/PAPER.md` reads SORT: false positives removed per false negative added, populated frames, against the untouched detector.

| | LFE-Peaks | LFE-PPN |
| --- | --- | --- |
| SORT, `min_hits` 3 | 4.1 (AP 63.7%) | 10.4 (AP 68.6%) |
| ByteTrack, `min_hits` 1 | 4.4 (AP 62.7%) | **27.6** (AP 68.0%) |
| ByteTrack, `min_hits` 10 | 3.4 (AP 60.9%) | 17.8 (AP 67.2%) |
| merge radius 0.30 -> 0.40 m (`PAPER.md`) | **21.9** | **~63** |

ByteTrack trades far better than SORT on LFE-PPN's dense phantom field and about as well on LFE-Peaks, and the merge radius still dominates both: `PAPER.md`'s conclusion that no post-hoc stage beats a post-processing constant survives a 2022 tracker. Untuned CBMOT confidence (no decay) collapses AP on both detectors (49.8-51.2% and 36.6-39.4%), for the saturation reason above.

### 7.5 Further work found through Li2Former's references (2026-11-26)

Read in Li2Former's reference list. None is a baseline this project measures; each is a citation candidate for the
paper's related work, with the point it would support.

- **Taipalus and Ahtiainen**, "Human detection and tracking with knee-high mobile 2D LIDAR", IEEE ROBIO 2011,
  pp. 1672-1677 (read 2026-11-26). The earliest knee-height 2D-LiDAR person detection on a mobile robot found here.
  It is the sensor placement TAKHeLiPeD's name commits to, so it belongs at the head of the related work.
  - **Setup**: a Hokuyo URG-04LX at 0.56 m, 240 deg, 682 points, 4.094 m maximum range, 10 Hz, on a differential-drive
    robot in an office.
  - **Method**: hand-set leg heuristics on Euclidean clusters (cross-section, circumference, straightness), legs
    paired within 0.5 m, and a per-candidate "human existence probability" updated each scan. The probability rises
    when the candidate has moved more than 1, 3 and 10 m, so motion is part of the evidence.
  - **Results**: four one-subject runs differing only in clothing, true-positive rate 81.5-87.5%, mean position error
    2.7-3.6 cm. No AP, no second detector.
  - **What it supports here**: its stated "real drawback of LIDAR-only detection" is that stationary people look like
    the background, and its fix is an aggressive decay of belief on stationary candidates. That is the failure stage
    3's object memory addresses by learning rather than by a hand-set decay.
  - Its annotated data was published at `jemma.hut.fi/LIDAR`, a Helsinki University of Technology host that no longer
    exists under that name; not recovered.
- **Weinrich, Wengefeld, Schroeter and Gross**, "People detection and distinction of their walking aids in 2D laser
  range data based on generic distance-invariant features", IEEE RO-MAN 2014, pp. 767-773 (read 2026-11-26).
  Classifying walking aids in 2D laser data before DROW. It is the prior work for this project's per-class DROW reading
  and the inclusive memory.
  - **Features**: from each segment's first beam, a baseline of fixed metric width (1.0 m) and depth (3.0 m),
    cut into 15 strips of about 6.7 cm; each strip's average, minimum and maximum beam distance to the baseline is a
    feature. The extraction area is set in metres, not beams, so a person reads the same at any range. That is prior
    art for a metric rather than angular receptive field, the question behind this project's per-beam normalisation
    and kernel-size plug-ins.
  - **Data**: SPINELLO (Spinello and Siegwart, ICRA 2008, public, beam-labelled, a static laser), and their own HOME
    (laser at 23 cm) and REHA (40 cm, with 5,093 wheelchair and 4,219 walker labels). Both are SICK S300 at 0.5 deg,
    270 deg.
  - **Sensor height changes the data**: clearly separated legs fall from 59% of persons at 23 cm to 35% at 40 cm, and
    merged legs rise from 24% to 37%, because a higher plane cuts the legs nearer the hip. They therefore train one
    classifier per dataset. This is the measured reason a detector trained at one height should not be assumed to
    transfer to another.
  - **Results**, as the best F1 over the AdaBoost threshold at a 0.7 m match: HOME, persons 0.97 against 0.90 for
    Arras et al.'s features; REHA, persons with and without aids 0.99 against 0.86, and the walking aid correct for 86%
    of detections against 57%. Feature extraction takes 2.5 ms on one 2.8 GHz core.
  - The code is Gandalf, below.
- **Mozos, Kurazume and Hasegawa**, "Multi-part people detection using 2D range data", International Journal of
  Social Robotics vol. 2 no. 1, 2010, pp. 31-40. Lasers at three heights (legs, upper body, head), each with Arras et
  al.'s boosted features. Cited by both papers above, as the multi-height alternative to one knee-height plane.
- **Jia, Steinweg, Hermans and Leibe**, "Self-supervised person detection in 2D range data using a calibrated camera",
  IEEE ICRA 2021, pp. 13301-13307, arXiv 2012.08890 (read 2026-11-26). It is **the source of the JRDB figures this
  project quoted from a README**: Table II, "3D annotation" supervision, DROW3 82.9% and DR-SPAAM 84.9% at 0.5 m
  (76.2 / 78.5% at 0.3 m).
  - Its protocol is this project's: JRDB's two 2D lasers merged to 1,091 points, the 27 training sequences split 17
    for training and 10 for testing, labels kept with at least 5 points within 0.5 m.
  - Its DROW3 recipe is the one `queue_jrdb_cutout.py` follows: Adam at 1e-3, 40 epochs, batch 8, exponential decay
    from epoch 10 to 1e-6.
  - It trains on pseudo labels made from an RGB person detector, and reaches 77.3% (DROW3) and 75.5% (DR-SPAAM).
- **Martín-Martín et al.**, "JRDB: A dataset and benchmark of egocentric robot visual perception of humans in built
  environments", IEEE TPAMI vol. 45 no. 6, 2023, pp. 6748-6765. The dataset's journal citation.
- **Chen, Liu, Wu, Wang and Song**, "LoPF: An online LiDAR-only person-following framework", IEEE TIM vol. 71, 2022,
  DOI 10.1109/TIM.2022.3212521 (read in full 2026-11-26, the owner's copy). Person following from a **3D LiDAR**
  (Velodyne VLP-16, 16 rings, about 1 m up) on a quadruped and a wheeled robot.
  - **Detection, per cluster**: the ground is removed by RANSAC and outliers statistically, Euclidean clustering is
    refined by dp-means, and each cluster gets five features. Four are hand-made: point count, nearest distance, and
    two 2D histograms on its PCA planes. The fifth is an 8x8x4 normalised occupancy cube. A two-branch network
    classifies the cluster: dense layers on the four, a small 3D U-Net on the cube.
  - **Detection results**: cluster accuracy 92.75%, against 85.5% with the four hand-made features alone and 88.25%
    with the cube alone. 71 us a cluster, 14.2 ms a second at 20 clusters and 10 Hz. Trained on 6,101 clusters from
    L-CAS and their own recordings.
  - **Following**: an unscented Kalman filter with nearest-neighbour association; a position filter that takes the
    nearest candidate near the target's last place; and an online RBF-SVM re-identifier. It retrains every 30 s on
    clusters labelled automatically (the followed target against other people, with stored object clusters as fixed
    negatives) and is consulted only when the target is lost.
  - **Results**: no AP. Precision 0.459 and 0.102 m position error on L-CAS against two 3D detectors, Koide et al.
    2019 and Yan et al. 2020; following time, ID switches and precision on their own recordings. They state crowds
    and dense occlusion as limits.
  - **For this project**: its detection is a per-cluster classifier, DROW's per-cutout design with a 3D input, and
    its persistence is a hand-built filter. It is not a comparison point: different sensor, different task metric. Two
    ideas carry over, both recorded as proposals in `TODO.md`:
    - **target re-identification by an online classifier on self-labelled data** -- the piece the ROS follow-me node
      would need once TAKHeLiPeD's memory drives it, and their following metrics (time on target, ID switches) to
      evaluate it;
    - **retraining on the robot from its own labels**, which, turned to detection, is online adaptation to a place,
      the condition under which this project's models fail most (test places unseen in training).
- **Hou, Yu and Tao**, "BatchFormer: Learning to explore sample relationships for robust representation learning",
  IEEE/CVF CVPR 2022, pp. 7256-7266. The mechanism behind Li2Former's batched-spatial encoder, and why its
  reproduction at batch 1 is not Li2Former's regime (section 3.3.2).
- **Bouazizi, Ye and Ohtsuki**, "2-D LiDAR-based approach for activity identification and fall detection", IEEE IoT
  Journal vol. 9 no. 13, 2022 (first two pages read 2026-11-26): a static 2D LiDAR a few centimetres above the floor,
  in a room, classifying activities and falls with LSTM and CNN models for elderly monitoring. A different task and a
  static sensor, so context only. **Wang, Chang, Yang and Xu**, "LiDAR-based dense pedestrian detection and
  tracking", Applied Sciences vol. 12 no. 4, 2022: further 2D-LiDAR human-perception work, context only.

Found on the way, through the papers above and the searches for them:

- **Arreghini, Nava, Carlotti, Paolillo and Giusti** (IDSIA), "Factorized spatio-temporal convolutions for human
  pose estimation from planar lidar", arXiv 2607.21309, July 2026, read 2026-11-26. **The closest design to this
  project's yet**:
  - a full-scan network (no cutout), about 40k parameters, with circular 1D convolutions over a 360 deg scan;
  - causal temporal convolutions over 3 s of scans, motion-compensated into the current pose by odometry;
  - trained on their own data, a front laser at 95 mm and a rear one at 329 mm;
  - FROG at 0.5 m (Table II): 66.4% in 3.36 ms on a robot's CPU, where TAKHeLiPeD reads 86.3-87.5% in about 19 ms.

  Its two ideas this project has not used are circular convolutions on a full circle (proposed for JRDB) and a
  motion-compensated history fed to stage 2, which this project's coarse temporal convolution tried and rejected end
  to end.
- **Arreghini et al.**, "Sixth-Sense: self-supervised learning of spatial awareness of humans from a planar LiDAR",
  ARSO 2026. The same group's prior work. Its dataset, extended in the 2026 paper, is on Zenodo
  (DOI 10.5281/zenodo.14936069).
  - **What it is**: two planar 2D lasers on a TIAGo robot, a front Sick TiM561 at 95 mm and a rear YDLIDAR TG15 at
    329 mm, fused into one 360-ray scan at 1 deg; labels are per-ray presence, distance and orientation, made by an
    RGB-D body tracker. The RGB-D camera is the only 3D sensor, and it is used for labels, so no slicing is needed.
  - **What is public** (checked 2026-11-26): Zenodo holds one version, 2025-02-27, 3.5 GB, eleven HDF5 recordings:
    `corridor` (7), `break_area` (2) and `lab` (2). The `lab` recordings also carry OptiTrack motion-capture positions,
    which the released code uses as the test labels, over the full 360 deg. The 2026 paper's larger collection
    (14 days, an added Office environment, an 8k-sample OptiTrack test) cites the same DOI but is not a released
    version.
  - **Code** (`idsia-robotics/sixth_sense_lhpe`, MIT): training, testing and a **pretrained model**, so their detector
    can be scored on this project's metric and this project's on theirs.
  - **Comparison numbers**: only the authors' own. The ARSO paper reports one operating point on the `lab` recordings,
    71% precision and 80% recall. The 2026 paper's Table I, on its unreleased test split and as a mean of three
    seeds, gives AP 48.5% for the Sixth-Sense fully convolutional baseline and 51.3-54.8% for the ST-Block variants.
    No DROW3, DR-SPAAM, LFE or Li2Former figure exists on it.
  - **Their AP is not this project's AP**, though both match at 0.5 m with one-to-one assignment:
    - it is integrated over a fixed grid of 28 thresholds;
    - each ground-truth person is a set of rays (the person's ray dilated by one either side) and every positive ray
      enters the matching as its own target;
    - a frame in which nothing matches adds its false positives and drops its false negatives.
    **Checked on the data (2026-11-26): the released labels mark each person on three rays**, so their released scorer
    caps recall near a third. Run on their own released model it reads 10.32% AP with recall stopping at 31%, where
    this project's AP on the decoded people reads 63.98% (`CHANGELOG.md`). Their published figures therefore cannot
    be reproduced from the release, and are not set beside this project's.
  - **Recorded, not used** (owner, 2026-11-26), then reopened the same day and **added as a fourth dataset before
    phase 4** (owner): trained on the head camera's 64-ray crop, the one place its training labels exist, and tested
    on the crop and on OptiTrack's full circle, on the split of their released model (`memory/data-model.md`). Its
    lasers sit at ankle and shin height, not knee height, and its training labels are self-supervised rather than
    annotated.
  - **Their released model** is the paper's fully convolutional baseline: 32,360 parameters, a 43-ray receptive field
    with circular padding, reading the row's 30 newest fused scans. `utils/sixth_sense_baseline.py` runs it and their
    scorer as released, and scores the same outputs with this project's AP at 0.5 m.
- **Jia, Hermans and Leibe**, "2D vs. 3D LiDAR-based person detection on mobile robots", IROS 2022, arXiv 2106.11239
  (saved, not yet read through). DR-SPAAM against CenterPoint on JRDB. Overall 3D wins, but on the persons the 2D
  laser actually sees they are about equal, and 2D is faster. That bears directly on what JRDB's 2D labels can be
  expected to score.
- **Aguirre and García-Silvente**, "Using a deep learning model on images to obtain a 2D laser people detector for a
  mobile robot", IJCIS vol. 12, 2019. Image-to-laser label transfer before Jia et al.
- **Gandalf** (TU Ilmenau, `TUI-NICR/gandalf_detector`, GPL-3.0; repository read 2026-11-26): the code of Weinrich
  et al.'s walking-aid features. It publishes no evaluation numbers, and the group's dataset page now returns 404.
  - **Input**: one `sensor_msgs/LaserScan` on the topic `laser`. Any resolution and field of view pass through
    unresampled. No odometry or TF is needed. Two lasers have to be merged into one scan first.
  - **Segmentation**: in metres and beams: jump distance 0.1 m, maximum range 10 m, at least 3 beams a segment. The
    beam count's meaning in metres changes with angular resolution.
  - **Classifier**: AdaBoost over decision trees on the "generic distance-invariant" segment features. Two shipped
    models: person against background (the default), and a three-stage tree for person, walker and wheelchair.
  - **Training**: the training sensor, height and data are undocumented. Retraining is "not supported until yet" and
    no trainer ships.
  - **Output**: a `geometry_msgs/PoseArray` of positions, **with no class and no score**. The class shows only as a
    marker colour, and with no score it gives one precision-recall point, F1, not AP, as `AlgorithmicDetector` does
    here.
  - **Build**: ROS1 catkin, tested on Hydro and Indigo only, C++0x, OpenCV 2-era `ml`, so it would need porting to
    this project's Noetic image.
  - **Limits it states**: one person can give two detections, one per leg, and static objects are false positives
    without a tracker.

Saved locally in `references/` (gitignored):
Li2Former, Jia 2021, Jia 2022, JRDB (arXiv 1910.11792), BatchFormer (arXiv 2203.01522), Arreghini et al. 2026, and,
fetched by the owner, Taipalus and Ahtiainen (DOI 10.1109/ROBIO.2011.6181529), Weinrich et al.
(DOI 10.1109/ROMAN.2014.6926346), Bouazizi et al. (DOI 10.1109/JIOT.2021.3127186) and Chen et al., LoPF
(DOI 10.1109/TIM.2022.3212521).

---

## 8. Evaluation Results

The full evaluation history — every number measured, the bugs found while producing them, and the tuning sweeps run since — has moved out of this document.

This section used to hold that material inline; splitting it out is what keeps this document usable as a citation-grade research write-up rather than a running lab notebook.

- **The standing comparison against published SOTA** (accuracy per architecture per dataset, ms/frame): [`../memory/performance-log.md`](../memory/performance-log.md).
- **Individual runs and the `dtime`/NMS/threshold/tracker sweeps**: [`../CHANGELOG.md`](../CHANGELOG.md).
- **How to read a number correctly** — which regime it's from, what it doesn't correct for, what it's not comparable to: [`../memory/interpreting-evaluation.md`](../memory/interpreting-evaluation.md).
- **What was tried and didn't pay**, with what would reopen it: [`../memory/rejected-ideas.md`](../memory/rejected-ideas.md).
- **The dated history of every finding and fix** — the DR-SPAAM cutout-normalization bug, the LFE-PPN anchor/recall bugs, the FROG odometry and session-splitting bugs, and everything else that happened along the way: [`../CHANGELOG.md`](../CHANGELOG.md).

---

## 9. Reference Quotes

A reference collection of direct quotes, for citing in an eventual writeup without re-fetching sources.

**On the cutout's limitations (motivating this research):**
> "DROW... obtaining state of the art detection results" but uses a fixed-size cutout with "zero cross-beam communication: the CNN processes each 48-beam window in complete isolation." — Section 3.1 above, summarizing Beyer et al. 2016/2018.

**On DR-SPAAM's design intent:**
> DR-SPAAM "addresses the sparsity problem of 2D LiDAR points by fusing multiple scans... using an alternative forward looking strategy that is more computationally efficient" than backward-looking fusion requiring explicit scan alignment. — paraphrased from Jia, Hermans, Leibe (IROS 2020), via secondary summary; verify exact wording against arXiv:2004.14079 before quoting in a final writeup.

**On the FROG dataset's motivation (also this project's training data):**
> "[We] propose a benchmark based on the FROG dataset, and analyze a collection of state-of-the-art people detectors." — Amodeo et al., arXiv:2306.08531 abstract.

**On LFE's full-scan, no-cutout design — the closest prior art:**
> LFE-Peaks and LFE-PPN use "a 1-D U-Net FCN... applied directly to the normalised raw scan vector rather than cutout windows" and are "single-scan only: no odometry, no temporal history." — Section 3.4 above.

**On PeTra's full-scan occupancy-grid design:**
> "the occupancy map is defined as a 256 × 256 matrix, with a resolution of about 2 cm." — Guerrero-Higueras et al., *Frontiers in Neurorobotics* (2019), Section on input representation.
> "PeTra spends ≈0.3 s on calculating a location estimate... LD [Leg Detector baseline] spends ≈0.1 s" — same paper, on inference cost.

**On TCNs vs. recurrent models generally (motivating Architecture B):**
> Bai, Kolter, and Koltun's 2018 evaluation is the paper that established "TCN" as a name for causal dilated convolutional networks and showed they "convincingly outperform" canonical recurrent architectures (LSTM, GRU) "across a diverse range of tasks and datasets, while demonstrating longer effective memory." (Standard characterization of arXiv:1803.01271 — verify exact wording against the paper before quoting verbatim in a submitted paper.)

> The quote above is flagged "verify before quoting" because it was reconstructed from training-knowledge / search-engine summary rather than a directly fetched primary-source passage — re-fetch the primary source before using it as a verbatim quote in a submitted paper.
