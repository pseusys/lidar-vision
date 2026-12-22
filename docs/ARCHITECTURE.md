# TAKHeLiPeD — the architecture, frozen on FROG

**T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector) — person detection from a
single knee-height 2-D LiDAR.

> **STATUS: FINAL 2026-12-03 on FROG, DROW and JRDB** (phase 4, `CHANGELOG.md`), **and 2026-12-07 on Sixth-Sense**.
> FROG `official`, three seeds: **87.56%** wp-AUC (sd 0.11 pp), **10.55 ms** median on the CPU against a 25 ms frame
> period (p99 13.12), **0.353** phantoms per person-free frame at the calibrated operating threshold.
> DROW `official`, five seeds: **76.67%** (sd 1.06) with the range paste, its drop-in since 2026-12-10, and 73.48%
> (sd 2.61) without it; 8.58 ms against 78.7 ms. JRDB, three seeds: **76.03%** (sd 1.01), 14.48 ms against 66.7 ms.
> Every seed and every reading: `memory/performance-log.md`, section "Phase 4"; every speed here is the comparison
> table's one session (2026-12-21, `docs/COMPARISON.md`), and the speeds in the sections below are the sessions they
> name.
>
> **The architecture was frozen on FROG on 2026-10-30** at 86.29% (section 5, whose tables are the freeze's and stay
> reproducible from its artifact). Phase 4 changed how its memory is trained, not what it is: out-of-fold candidates
> without stage 2's decoder features, and 64 slots in place of 256 (section 6.4). FROG's stage 2 is the freeze's own
> three seeds.
>
> **DROW and JRDB** are the FROG architecture with the plug-in parts of
> [section 4.1](ARCHITECTURE.md#41-plug-in-parts-and-when-each-is-on) switched on by a stated condition (section 6).
> **Sixth-Sense** (section 6.5) is final since 2026-12-07: JRDB's configuration trained on the camera's crop and read
> on the full circle, its memory fed the full circle with its loss inside the camera's window; three seeds, **74.50%**
> (sd 4.11) on the full circle against OptiTrack, 10.81 ms against a 100 ms period.

This document is **per-dataset by design**. The structure is general; the *parameters* are fitted to FROG and are
expected to differ elsewhere. Later datasets get their own parameter sections rather than edits to this one.

---

## 1. Why FROG was the development dataset

Four properties, and the first is the one that mattered most.

**40.01 Hz.** FROG is the fastest of the three datasets here by a wide margin — DROW runs at 12.5 Hz and annotates
every fifth scan. A detector whose entire claim is about *temporal* evidence needs frames close enough together that
"what was here a moment ago" is a real question, and dense enough annotation to score it. FROG gives a 25 ms frame
period and annotates every frame.

**A large, varied venue.** The robot covers **670–1,260 m of path per recording** across a floor **120–250 m** wide
(`memory/dataset-properties.md`). That matters for a design whose central claim is *room* coordinates: the property
being exploited is that a static object keeps its world coordinate across a 150 m traversal, which is a stronger
statement than "a room".

**Hand-made annotations on real public behaviour.** A science museum gives crowds, queues, people standing still at
exhibits and people walking through — the stationary/moving mix the memory is supposed to exploit, rather than a
scripted route.

**Published baselines to compare against on the same split** — LFE-Peaks and LFE-PPN, both scored here under the same
protocol.

**The honest caveat**: FROG is one venue. Agreement with DROW on the shape of the temporal curve is evidence the
effect is not venue-specific; it is not evidence that it is universal (`memory/dataset-properties.md`).

---

## 2. How the architecture was chosen

The caveats these verdicts carry -- single seed against a three-seed
control, and the recurrence the design-rule screen ran with -- are stated below and collected with every other
caveat in [`PAPER.md`](PAPER.md)'s "Limitations" section.

Fourteen architectural questions were measured against E13's **1.32 pp** three-sigma bar on FROG `official` test,
stride 5. **Two were load-bearing.** The full ledger with numbers is in
[`../memory/detector-architectures.md`](../memory/detector-architectures.md); this is the summary.

| question | verdict |
| --- | --- |
| **per-object addressability** | **load-bearing** — one global state keeps only **6%** of the memory's gain |
| **object vs spatial binding** | **load-bearing** — room-cell slots at the same capacity keep **44%** |
| recurrence: selective / GRU / minGRU (16) | tie → minGRU, because a citable cell beats a re-implemented one |
| association: mutual / Hungarian (43) | tie on accuracy **and** CPU → mutual |
| position refinement (46) | tie; coverage unchanged → dropped |
| the 1 s curriculum (41) | tie, 24% cheaper → **removed** |
| whole-scan aggregator (40) | tie → **removed** |
| slot-state width (49) | tie, **−28% CPU** → **`dim 64`** |
| attention heads (49) | tie, no cost change → 4 |
| stage-2 beam target (44a) | **+0.69 pp at three seeds** → **soft Gaussian** |
| the published voteless head (44b) | −7.4 pp even on its own objective → dropped |
| block, widths, depth, kernel, expansion (19, 45) | all tie → defaults kept |
| sensor-frame vote targets (18) | **worse** → beam frame |
| Slot Attention's own update | **not trainable at this horizon, and 31.45 ms on the CPU** |

**Nine ties are the finding about everything except the two load-bearing rows.** Each was resolved toward the cheaper
or simpler option, which is why the adopted model is *smaller* than the one the project started with.

**The bookkeeping and training rules were screened the same way, and are reported as they stand** (owner's call,
2026-11-03). These are the knobs that decide how a slot is held and how the rescoring is trained rather than what the
model is, each one flag on top of the adopted configuration, one seed against the control's three:

| arm | what it changes | AP | FP/frame | recall | reading |
| --- | --- | ---: | ---: | ---: | --- |
| **adopted control**, 3 seeds | -- | **85.49-86.35%** | 0.849-1.239 | 81.17-87.76% | the range everything is read against |
| no rescore gate (T1) | a zero-initialised head instead of a scalar gate | 86.20% | 0.690 | 80.20% | inside |
| no coasting head | the coasting head removed | 86.08% | 0.885 | 82.63% | inside |
| coasting weight 3x (O2) | the coasting loss weighted up | 85.84% | 1.161 | 86.72% | inside |
| latest value (D2) | the latest score holds a slot, not accumulated value | 85.76% | 1.052 | 85.57% | inside |
| plateau schedule (T2) | a plateau schedule instead of cosine | 85.72% | 1.118 | 86.01% | inside |
| metric gather | a first layer reading 1.66 m of arc, not 7 beams | 85.28% | 1.068 | 85.23% | **0.21 pp below the floor** |
| fixed decay (D3) | one decay time for every slot instead of a learned one | 84.45% | 0.774 | 80.40% | **1.04 pp below the floor** |
| bounded rescoring (O1) | the correction clipped to +-4 logits | 82.22% | 3.045 | 93.37% | **4.13 pp below; the head is silent** |

**Two of these are load-bearing and the rest are interchangeable.** The decay must be **learned** and the rescoring
must be **unbounded** -- O1's bound silences the head outright, and its AP is exactly its candidates'. Everything
else moves AP less than the control's own seed spread. Read with two caveats, both stated rather than worked around:
a single seed against three is "no evidence of a difference", **not** equivalence; and this screening carried the
**`selective`** recurrence, which was the adopted one until minGRU replaced it, and the two tie within **0.52 pp** --
inside the control's own 0.86 pp spread. **The fixed-decay row cannot be re-measured on the current model at all**,
since a decay time is a parameter only `selective` has, which makes its 84.45% the last word on that question rather
than an open one. The value rule's own constants were then trained rather than screened (`gain` 0.100 -> 0.085,
`fade_time_s` 10.0 -> 8.94 s, AP +0.86 against a 1.32 pp bar), so the hand-set numbers defend themselves too.

> **Why that arm has no score, stated as what was measured** (2026-10-28). The arm did not hit an
> implementation bug; it hit an instability that is a property of the idea as applied here. Published Slot Attention
> re-initialises its slots from a learned Gaussian on every input, so it backpropagates through `iterations`
> applications of `state = state + mlp(state)` and no more. This architecture's slots **persist**, so over a 10 s chunk
> that residual is applied `iterations` times per frame for 399 frames -- about 1,200 deep in one backward graph.
> Replaying the failing batch on its own weights, the gradient arriving at the carried state grows **2.1x per frame**
> (5.3e-1 at frame 290, 1.1e16 at frame 240), overflows to `inf` about 60 frames back, and becomes `NaN` 40 frames
> after that; the forward loss stays finite the whole way, and `GRAD_CLIP` runs after `backward`, so it cannot
> intervene. A length bisect on the same batch is monotone -- 50 frames gives a finite gradient norm of 8.81, 150 gives
> `inf`, 300 gives `NaN`.
>
> **So the published update rule is not a drop-in for a persistent memory at this horizon**, and scoring it requires
> choosing a stabiliser. `--state-grad-clip` is that stabiliser: it bounds each frame's gradient as it is produced,
> leaves the forward bit-identical, and held over all 399 frames with no non-finite parameter gradient. A carried-state
> LayerNorm was tried first and **made the divergence faster** (3.3x per frame against 2.1x), because the explosion is
> in the Jacobian product and LayerNorm's `1/sigma` backward removes the damping a growing state had provided.
>
> **The arm is nonetheless unaffordable.** A matched CPU sweep (`iterations` 1 against 3, otherwise identical) puts
> three iterations at **31.45 ms against FROG's 25 ms period**, 26% over at the median and ~40% over at p99; scaled onto
> the adopted `dim 64` it is about 26.2 ms, still over, while two iterations would fit near 22.0 ms. Three iterations is
> the published setting, so the row can be filled but not adopted.

**What the two load-bearing results mean together.** The global-state ablation says the memory must be **addressable**; the binding arm says the
addressing must be **to objects, not to places**. Neither alone is the contribution — together they are.

---

## 3. The architecture

Three stages. Stage 2 reads **one scan** and has no state, so every temporal claim belongs to stage 3.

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

    NMS --> CAND["candidates at frame t<br/>P × (score, x, y) + pooled features"]
    POSE["robot pose x, y, θ<br/>+ dt since previous frame"]
    PREV[("slot memory — held by the caller, not by stage 3<br/>read as slots at t−1 · written back as slots at t<br/>K × (alive, value, position, velocity,<br/>origin, age, since-match,<br/>hit-rate, learned state)")]

    %% Stage 3's inputs and outputs are wired below `end`: Mermaid draws a node inside every subgraph whose body
    %% mentions it, so an edge to PREV, POSE or CAND written in here would pull that node back into the box.
    subgraph S3["Stage 3 — object memory (STATEFUL across frames) · ① → ⑤ all run inside frame t"]
        ENCODE["encode<br/>5 geometric + 32 pooled → dim"]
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

**The edge from `slots at t` back into the slot memory is the architecture's whole point.** The memory is drawn
outside stage 3 because that is where it lives in the code: `ObjectMemory` holds no state between calls, every
caller does `slots = out.slots`, so stage 3 takes the slots as an input and returns the new ones as an output beside
its detections. Stages 1 and 2 are
*stateless*: they see one scan and nothing else, which is what makes every temporal claim attributable to stage 3.
Stage 3 is a **recurrence over frames** — `step(candidates, pose, dt, slots) → (detections, slots′)`, and the caller
carries `slots′` into the next call. A person who was seen a moment ago is still in a slot; that is how the memory
rescores a weak candidate the single-scan detector would have discarded.

Two consequences follow from the loop and are worth stating with it. It is **online and causal** — one scan per call,
no lookahead, no `T`-scan window, which is why the detector runs at batch 1 on a robot. And the state is **carried
per stream**, so `reset` exists to empty it at a recording boundary; without that, one recording's slots would leak
into the next.

### Stage 1 — per-beam features, no parameters

`sanitize_ranges` maps every "nothing within range" encoding — FROG's `+inf` and 61.0 m, DROW's 29.96 m — onto one
value, so **the model is fed raw data with no per-dataset cleaning step**. `beam_features` then gives each beam its
range, its deviation from a median window, and deltas to four neighbours: **10 channels**, no learned parameters.

### Stage 2 — a single-scan ConvNeXt 1-D U-Net

A 1-D U-Net over the beam axis built from ConvNeXt blocks (depthwise `k=7`, `GroupNorm(1, C)` -- over the channels and
every beam of the scan, not ConvNeXt's per-position LayerNorm, so each block sees the whole scene's statistics; see
[`STAGE2_NORMALISATION.md`](STAGE2_NORMALISATION.md) -- inverted
bottleneck ×4, GELU, residual), widths (32, 64, 128) at `N`, `N/2`, `N/4`, a bottleneck over `N/8` sectors with a 3-tap convolution across
sectors, and skip connections on the way up. The head is **DROW's**: a person logit and a 2-D vote toward the person's
centre per beam — deliberately unchanged, so the comparison against DROW3 and DR-SPAAM is an *architecture*
comparison and not a head comparison.

**Trained against a soft Gaussian beam target**: each beam's classification target is
`exp(−d² / 2σ²)` in **metres**, clipped to 1 where people overlap, over exactly the beams the hard label marked
positive. The vote loss and the class balance are untouched.

Decoding is **`nms-mean`**: beams in probability order, each kept beam's vote a detection, votes within 0.5 m
suppressed, the detection placed at the probability-weighted mean of the votes it suppressed.

*It has no state and no pose.*

### Stage 3 — an object memory of slots in room coordinates

`K` slots. Each carries a **room-frame position and velocity**, where it started, its age, time since it last matched,
a recent match rate, an accumulated **value**, and a learned state vector.

Per call: the robot's pose puts candidates into room coordinates; **rule-based bookkeeping under `no_grad`** decides
which slot each candidate belongs to (mutual nearest within a gate) and which slots live, spawn, are evicted or
retire; **minGRU** updates each surviving slot's state; a **biased recall attention** lets each candidate read the
slots near it, with an additive distance bias `−d² / 2σ²`; and a **rescoring head** adjusts each candidate's score
from its own encoding plus what it recalled.

> **a defect in ② — fixed and priced, 2026-10-28.** A slot spawned this frame has `events.match_index == -1`,
> which `clamp(min=0)` turned into candidate 0, the frame's strongest, while the mask `matched | refill` still let it
> in; the fix is the selection its two sibling lines already used, `where(refill, events.source, events.match_index)`.
> **It was worth 0.39 pp** — inside the 1.32 pp bar and under the seed spread — so the sweep's absolute levels stand.
> The diagram draws the fixed rule, and a class audit of all ten sentinel-clamp sites found no other instance.

**The bookkeeping is not learned, and that is the design** — spawning, matching, eviction and retirement are discrete
decisions with no gradient to give. Only the slot state, the recurrence and the rescoring head are trained.

**What stage 3 does not have**, each removed by its own measurement: no cross-attention association (E7), no
slot-to-slot self-attention (E6, the only O(K²) term), no coasting head, no bound on the rescoring
correction (O1), no curriculum.

### The identity layer — a gallery of lost identities (adopted 2026-11-27)

Detection AP never asks whether a person keeps one identity; a follower does. Each reported person carries the
identity of the slot that holds them, and a slot keeps an absent person about 9-10 s. Measured on JRDB's track
identities, a person keeps the identity that first found them for a fifth of their frames, and 91% of the ID switches
are churn: a person who reappears after their slot has faded, or away from where it was predicted, gets a new
identity (411 after a gap, 367 in view, of 850).

**The gallery** (`identity_replay.Gallery`, `relink`) sits after stage 3 and changes no detection. An identity whose
person is no longer reported is kept for `keep_s`. A newcomer that turns up within `radius_m`, plus the distance a
person walking at 1.5 m/s could cover since the loss, inherits the identity instead of a new one. Place and time only;
**1.0 m and 1 s**, chosen on JRDB's val identities among 18 galleries (`identity_replay.py`, `GALLERY_RADII_M`,
`GALLERY_KEEP_S`, with and without a hand-over between two identities in view).

| JRDB test, seed 0 | IDF1 | ID switches | time on target | MOTA |
| --- | ---: | ---: | ---: | ---: |
| the memory's slot identities | 46.46% | 850 | 21.4% | 41.7% |
| **the same, through the gallery** | **50.13%** | **483** | **28.4%** | 42.2% |
| SORT on stage 2's candidates, through its own val-chosen gallery (0.3 m, 3 s) | 51.71% | 359 | 26.2% | 34.2% |

Time on target is LoPF's: the share of each person's frames on which they carry the identity they were first given.
Each tracker reports at its own val peak-F1 threshold. **With the gallery SORT edges the memory on IDF1 and switches,
and stays under it on time on target and MOTA**: with both galleried, what separates them is mostly what each one
reports, not how it links it. An appearance embedding that
would choose the heir by look tied on test and was not adopted (`memory/rejected-ideas.md`). These are one seed on
one dataset.

---

## 4. Parametrisable

These are **structural choices held fixed** and **values expected to change per dataset**. Everything in §5 is a
value for FROG, not a property of the method.

| parametrisable | flag | why it is dataset-dependent |
| --- | --- | --- |
| input beam count `N` | from the dataset | FROG 720 over 180°, DROW 450, JRDB 1091 over 360° |
| `max_range_m` | `--max-range-m` | sensor and venue |
| slot capacity `K` | `--slots` | how many people are ever simultaneously in view |
| slot-state width `dim` | `--dim` | capacity/CPU trade, retuned per deployment target |
| attention heads | `--heads` | — |
| recall width `sigma_m` | — (replay knob) | person spacing and match radius; set on a trained model by `slot_experiments.py sigma`, deliberately not a training flag |
| association gate `gate_m` | — | match radius |
| value fade `fade_time_s` | — | how long an absent person should be remembered |
| beam-target width | `--label-sigma-m` | annotation radius and beam density |
| NMS radius | — (`NMS_DIST_M`) | person spacing; a module constant at 0.5 m, swept over three seeds and reported as the middle of a flat optimum |
| chunk length | `--chunk-s` | frame rate — 10 s is 399 frames at 40 Hz, 125 at 12.5 Hz |
| recurrence | `--recurrence` | `mingru` adopted; `selective` reads real elapsed time and is untested where the rate varies |
| frame | `--room-frame` | needs odometry; `--no-room-frame` where there is none |

### 4.1 Plug-in parts, and when each is on

**Every part below is off by default**, so a command without any of these flags trains the frozen FROG architecture.
Each one is switched on where a measured property of the data calls for it, and is otherwise left off. The table is
the decision in one place. The evidence is seed 0 against seed 0 unless a row says otherwise, so a difference inside a
dataset's seed spread is a tie. The spreads: DROW's stage 2 2.2-3.5 pp, its whole detector 0.5-2.8 pp; FROG's whole
detector sd 0.17 pp; JRDB's stage 2 3.0 pp.

**Stage 2, the network itself.** These change the weights or the inference.

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **per-beam normalisation** -- ConvNeXt's own LayerNorm in each block, in place of `GroupNorm(1, C)` over the whole scan | `--norm position` | off | **on** | **on** | **on** | the test set is recorded in places the training set never saw (below) | stage 2: DROW +11.1 pp (five seeds), JRDB +5.7 pp, FROG -1.5 pp; whole detector: DROW +10.95 pp, JRDB +5.62, FROG -0.65 pp on matched averaging; +1.0 ms CPU |
| **depthwise kernel 5** | `--kernel-size 5` | 7 | **5** | **5** | **5** | with the per-beam norm, whose receptive field is the kernels' own | +3.8 pp on DROW under the per-beam norm; smaller kernels add nothing more |
| **softmax head over the dataset's classes** | `--head multiclass --class-norm softmax` | n/a | **on** | n/a | n/a | the dataset annotates person-like classes (DROW's wheelchairs and walkers) | DROW stage 2 +2.7 pp (five seeds); whole detector +7.58 pp (seeds 0-1) |
| metric receptive field (range-gated kernels) | `--field-m 1.0` | off | off | off | off | not found | +4.23 pp on a weaker DROW stage 2, nothing on the adopted one (-2.06 / +0.47 pp); FROG -2.7 pp; JRDB ties; +3.0 ms CPU |
| coarse temporal convolution over past frames | `--temporal-span-s 2.5` | off | off | off | off | not found | DROW stage 2 +2.70 pp, whole detector -0.62 pp (74.44 against 75.06%): the memory takes back what it adds |
| whole-scan aggregator | `--aggregator` | off | off | off | off | -- | a tie on FROG, and 16,384 parameters saved |
| circular padding -- stage 1's neighbours, the pad to the U-Net's divisor and every padded convolution wrap from the last beam to the first | `--circular` | refused | refused | **on** | **at inference** | the scan is a full circle, so its first and last beams are neighbours (Arreghini et al. 2026's circular convolutions) | JRDB stage 2 71.81% against 71.11%, a tie; **adopted for full-circle scans by the owner (2026-11-26)** as the geometry's own reading; exactly equivariant to a turn of the sensor where the halvings divide the beam count, and JRDB's 1,091 beams are padded to 1,096 from the other end. Sixth-Sense trains on a seamless crop, and its full-circle score wraps the same weights (`stamp_circular`) |
| **merge radius per class** -- stage 2's decode suppression, chosen on val and stamped into a copy of the stage-2 checkpoint | `merge_radius_sweep.py` | 0.5 m | person 0.5, wheelchair **1.0**, walker **1.2 m**; nothing across classes | 0.5 m | 0.5 m | val chooses per dataset and class; end to end where val moves; the default wins ties | DROW test: wheelchair 68.72 -> 77.53%, walker 41.26 -> 47.46%, persons unchanged; suppressing across classes costs DROW's persons 1.7-4.9 pp on val; JRDB's val chose 0.7 m, which tied end to end (77.77 / 77.32%) and placed detections 4.7 pp worse at 0.3 m; FROG's val keeps 0.5 m |

**Stage 2, training only.** These cost training time and nothing at inference.

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **synthetic room** -- each beam reads the nearer of its return and a random wall, behind every label | `--enclose 0.5` | off | (replaced) | **on** | **on** | test places unseen in training, as for the per-beam norm | stage 2: DROW 40.28 -> 48.05%, JRDB 65.47 -> 71.11%, FROG -0.52 pp; the corridor shape ties on DROW and is 2.5 pp under the room on JRDB |
| **background transplant** -- a real empty training scan laid over the scan by `min`, pushed behind every label | `--enclose 0 --transplant 0.5` | off | **on** | impossible | off | as the room, *and* the training set holds annotated scans with nobody in them, which are the donors | DROW stage 2 55.38% against the room's 51.95%; whole detector 73.66% against 65.76%. JRDB has no empty annotated training scan |
| range paste -- one or two training objects from within 2 m, with whatever stands within 1 m of them, turned to a free bearing, pushed out to 2-7 m and resampled onto the beam grid, laid only where the scan lies farther and hiding no label | `--paste 0.5` | off | **on** (a drop-in) | off | recommended | a class with few training labels at 2-7 m, counted in labels (owner, 2026-12-10): DROW's 1.3-12.7k gain, JRDB's 154k and FROG's 281k do not | ground-truth sampling (SECOND, Yan et al. 2018) and copy-paste (Ghiasi et al., CVPR 2021), adapted to range. Built for DROW's walker, which stage 2 fits in training past 2 m and loses held out; pasted objects take as many beams as real ones at their new range; one DROW stage 2 seed (2026-12-09): held-out walkers at 2-4 m found 53.3% / 40.9% against 35.0% / 17.0% (`official` / `balanced`), person AP 64.47% / 59.95% against 60.64% / 60.27%. Whole detector, seed 0: 77.25% against 75.48%, inside the seed spread; JRDB stage 2 70.49% against 71.81%, a tie. Five `official` seeds of DROW stage 2 (2026-12-10): every class gains -- pedestrian +5.23 pp on 5 of 5 (63.19 +- 1.36% against 57.96 +- 2.10%), walker +9.80 on 5 of 5, wheelchair +3.35 on 4 of 5. Sixth-Sense stage 2, seed 0: a tie in every view (crop 38.32 against 38.44%, wrapped circle 59.53 against 60.91%, tracker crop 53.15 against 53.91%); its crop test holds nobody stage 2 finds past 4 m, and the circle gains at 4-7 m (9.73 against 3.88%). FROG stage 2, seed 0: 82.27% against a control retrained the same day at 82.71% (stored 82.76%), -0.44 pp beyond the +-0.10 spread, +1.11 at 2-4 m and -1.84 past 7 m -- **not a default**. Sixth-Sense `geometry-balanced` stage 2, seed 0: 65.63% against 64.62%, up in every band, inside the spread. Read across all five: it gains where a class has few training labels at 2-7 m (DROW's 1.3-12.7k), not at 27-281k. **A drop-in, not a default (owner, 2026-12-10)**: on for DROW; recommended for Sixth-Sense, whose official test holds too few people at range to show a gain (162 of 3,715 at 4-7 m on the tracker crop) -- the owner reads `geometry-balanced`'s gain in every band as what a test with people at range shows. Every reported phase-4 number was trained without it; DROW's whole detector over seeds 1-4 with it is queued (`queue_drow_paste_whole.py`) |
| **beam roll** -- half the training scans yawed by up to 30 deg, the labels with them | `--roll-deg 30` | off | **on** | off | n/a | the scan is a sector, not a full circle | stage 2: DROW +3.13 pp, FROG +0.90 pp, JRDB -0.96 pp (a tie); whole detector: DROW 69.94% against 65.76%, FROG ties. On a sector each beam index keeps a fixed place against the scan's edges, which a roll breaks; a full circle has no edges |
| **densified bursts** -- the scans between two annotated ones labelled by interpolation | `--frog-mode official-densified` | n/a | **on** | n/a | n/a | the annotation is sparse and in bursts (DROW: every 5th scan) | DROW stage 2 55.61%, whole detector 67.53% against 65.76%; stage 2 trains 2.5x slower |
| batch-wise attention -- BatchFormer's training-only stream (Hou et al., CVPR 2022), as in Li2Former: one Transformer encoder layer across every bottleneck sector of every scan in the batch, the decoder and head run on the plain and the attended bottleneck with the loss on both | `--batch-attention` | off | off | off | off | not found | stage 2: DROW 59.55% against 60.64%, JRDB 70.64% against 71.11%, a tie on both (2026-11-26); nothing of it is in the checkpoint, so inference and its CPU cost are unchanged, and training runs the decoder twice |
| adaptive focusing -- Li2Former's AFM, adapted from the paper's adaptive version (Eq. 9-10) rather than reproduced: each positive beam's vote MSE weighted by `1.5 * 0.33^((l - L*)^2 / sigma^2)`, `L*` a moving average of each batch's mean (rate 0.9, ours: the paper gives none), `sigma` the batch's spread | `--afm` | off | off | off | off | not found | stage 2: DROW 60.41% against 60.64%, JRDB 68.44% against 71.11%, a tie on both (2026-11-26), where Li2Former credits it with +1.6 pp on DROW and +1.8 on JRDB; the released code's fixed-centre form is a different mechanism and is not the one read here (owner, 2026-11-26) |
| beam mirror | `--mirror` (default on) | on | on | on | on | any uniform beam grid | on since 2026-10-06 |
| label radii | `--label-radius` | 0.6 | 0.35 / 0.6 / 0.4 | 0.4 | 0.4 | the dataset's own published radii | the default reads them from the dataset |
| weight averaging | `average_checkpoints.py` | the recipe's windows | val chooses (`--val-chosen`) | the val-best checkpoint | the val-best checkpoint | val chooses wherever a run peaks later than FROG's epoch 1.25-2.75 | the recipe's windows cost DROW's per-beam stage 2 7.9 pp; val chooses the unaveraged checkpoint on all three combined DROW runs; on JRDB the choice changes nothing |

The three DROW levers stack at stage 2, +8.69 pp combined against +10.22 summed. They reach 60.64%, 2.6 pp under the
DROW3 cutout retrained here at one frame (63.20%).

**The two wall augmentations**, the synthetic room and the background transplant, answer one property of official
DROW: its test is enclosed and its training open (72.3% of test scans fall under the training split's 10th percentile
of median return, against 8.7-10.6% on the other partitions). An open scan can be enclosed by putting walls in front of
its far returns; an enclosed one cannot be opened, since nothing behind its walls was recorded.
- **The room** (`--enclose P`): with probability `P` a training scan is enclosed by a rectangle about the sensor, at a
  random orientation, with half-extents drawn from 1-4 m. Every beam reads `min(r, d(theta))`, the nearer of its own
  return and the wall along its bearing, with 1 cm of range noise on the wall.
- **The transplant** (`--enclose 0 --transplant P`): the wall is a real one, the nearer of the scan and a donor, an
  annotated training scan with nothing labelled in it and a median return in the split's lowest quarter
  (`transplant_donors`). DROW's training split holds 401 donors (1,824 on the densified partition); a split with none is
  refused.
- **Every labelled object stays in view, by construction.** Each side of the room, or the donor, is pushed out as far
  as it must be, and no further, until every labelled object and every beam within 0.6 m of one lies a margin of
  0.2-1.0 m inside it. Labels never move; the targets are built from the new scan, as after `--mirror`. Over every
  training scan of official DROW enclosed, 0 of 834,599 beams on a labelled object changed (`utils/enclose_check.py`).
- **Half the scans, not all.** Enclosing every scan collapses DROW's stage 2 (30.17%), since DROW's val recording is
  open; at half it gains 7.77 pp. The probability was fixed before any run, not tuned.
- **Not adopted**: a corridor-shaped draw (`--enclose-shape corridor`, two walls 0.7-2 m either side, ends 10-20 m
  away), which ties the room on DROW and is 2.5 pp under it on JRDB.

**Stage 3, the memory.**

| part | flag | FROG | DROW | JRDB | Sixth-Sense | on when | evidence |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| **out-of-fold candidates** -- each training recording's candidates from a stage 2 that never saw it | `--fold-stage2 <fold 0> <fold 1>` | **on**, by recording | **on**, by day | **on**, by index | **on**, by index | stage 2 fits its training recordings much harder than its test ones | FROG 87.37% against the frozen seed's 86.11%; JRDB 77.57% against 72.87% in fold; DROW ties (75.09 / 75.06%) |
| stage 2's decoder features in the memory's input -- **the default since 2026-11-25 is without them**: each candidate's score and place only | `--candidate-features` | off | off | off | off | not found | a fold network's decoder features are not the full network's, so a memory that reads them must be tested on a fold network; without them it reads the full one, which is what out-of-fold candidates need. No measurable CPU change: the features enter one linear layer |
| slot count -- **64 by default since 2026-11-25** | `--slots` | 64 | 64 | 64 | 64 | -- | 64 against 256: FROG 87.54 / 87.37%, JRDB 77.32 / 77.57%, DROW 75.48 / 75.09% and 68.18 / 65.76%; the memory phase 5.94 -> 4.23 ms on DROW |
| **training floor** | `--min-epochs 45` (default 5) | off | **on** | **on** | **on** | val is one or a few recordings, which stop stage 3 at its first epochs | JRDB in fold 70.66 -> 72.87% (best at epoch 40, stopped at 1 without it); DROW's stage 3s stopped at epochs 8-9 |
| chunk length | `--chunk-s 10` | 10 s | 10 s | 10 s | 10 s | -- | DROW at 35 s ties (65.18 against 65.76%) at 4.8x the training time |
| **inclusive memory** -- every class's candidates enter the memory, which reads each one's class beside score and place and rescores it against labels of its own class | `--inclusive` | n/a | off | n/a | n/a | a deployment that needs every class, at a cost to persons | DROW, one seed: persons 72.60% against the person-only memory's 75.48% (-2.88 pp), but wheelchairs 77.53 -> 82.75% and walkers 47.46 -> 70.64% over their candidates. Person AP is read on person candidates only, so another class can never be a person false positive |

> **64 slots and the freeze's "128 loses 0.74 pp"** (section 5.1) are different measurements. The freeze compared an
> in-fold memory with features at one seed against three. The 64-slot rows compare the featureless out-of-fold memory
> with itself, and they tie on all three datasets.

#### The condition: test places unseen in training

**When to switch on the per-beam norm, and with it the synthetic room or the transplant.** The deployment's places
should not be in the training recordings. DROW's test runs and JRDB's test sequences were recorded in places that no
training recording covers, and both gain. FROG trains and tests in one museum, and there the same
parts cost 0.5-1.8 pp.

**It is a property of the deployment, not a statistic of the scans.** A user decides it by asking: will the robot run
where its training data was recorded? Every scan statistic tried as a cheaper test failed to separate the datasets:

| candidate property | test that ruled it out |
| --- | --- |
| a train / test shift in scan geometry (median return) | on DROW `geometry-balanced` the shift is FROG's (10.1% of test under train's 10th percentile, against 8.7-10.6%), and the per-beam norm still gains 6.7 pp |
| sparse supervision | FROG trained on DROW's annotation pattern: the per-beam norm -2.80 pp |
| angular resolution | FROG at DROW's 0.5 deg: -1.48 pp |
| look-alikes, or sparse crowding | JRDB has neither (7.5 seen people a frame, one class) and gains 5.7 pp |

**There is no threshold.** Two datasets on one side and one on the other fix a direction, not a cut-off. A deployment
that is partly in the training venue has no measured answer. Sixth-Sense is the nearest measured case: its test
room is in training, but its full-circle reading is not the crop training saw. There the parts lose 2.9 pp on the
crop and win 3.2 pp outside the camera's window, one seed (section 6.5). **When in doubt, switching the parts on is the cheaper
mistake**: where they are not needed they cost 0.5-1.8 pp (FROG), and where they are needed, leaving them off costs
6-11 pp (DROW, JRDB). That asymmetry argued for making them the default. **Decided 2026-11-25 (owner): every plug-in
stays off by default.** The default model is the simplest one, and each part is switched on explicitly for the
datasets this table gives it.

---

## 5. Proposed FROG parameters

Fitted to FROG `official`. **Other datasets get their own section; do not carry these over.**

### 5.1 Values

| parameter | value | basis |
| --- | --- | --- |
| beams `N` / field of view | 720 / 180° | dataset |
| `max_range_m` | 10.0 | dataset |
| stage-2 channels | (32, 64, 128) | tie, item 19b |
| kernel / expansion / blocks | 7 / 4 / (2,2,2) | tie |
| whole-scan aggregator | **off** | tie, and 16,384 parameters saved |
| beam-target `--label-sigma-m` | **0.3 m** | **+0.69 pp at 3 seeds**, item 44a |
| label radius | 0.6 m | inherited, never swept: DR-SPAAM's radius for **wheelchairs**; its persons get 0.35 m |
| decoder / NMS radius | `nms-mean` / 0.5 m | flat optimum |
| slot capacity `K` | **64** since phase 4; **256** at the freeze | 64 against 256 ties (section 6.4); at the freeze, trained 128 lost 0.74 pp in fold with features |
| stage-3 candidates | **out of fold**, two folds by recording, score and place only -- since phase 4; in fold with decoder features at the freeze | +1.26 pp at seed 0 (87.37 against 86.11%), section 6.4 |
| slot-state `dim` | **64** | tie, **−28% CPU** |
| heads | 4 | tie |
| recurrence | **minGRU** | tie; citable |
| `sigma_m` | 0.6 m | dose-response |
| `gate_m` | 0.6 m | S4, unbinding |
| `fade_time_s` | 10 s | 95% of gain inside 10 s, E1 |
| frame | room | +1.31 pp over sensor frame |
| chunk length | 10 s, no curriculum | tie, 24% cheaper |
| exchange / learned match / coasting | all off | each lost to its control |

### 5.2 Results

> **The freeze's results; the headline since 2026-12-03 is phase 4's** (section 6.4): the same three stage-2 seeds
> under the out-of-fold, featureless, 64-slot memory read **87.56%** (sd 0.11), 15.90 ms on the CPU in a later
> session, with a stage 3 of **43,714** parameters (the 2,048 that read decoder features gone).
>
> **Measured 2026-10-30, three seeds.** The adopted combination — soft labels **and** `dim 64` — had never
> been run end to end before this, because `dim 64` was priced on the hard-label stage 2 and the target adopted
> afterwards. Seed 0 was run as a **gate**; it passed, and so did seeds 1 and 2. Per-seed numbers and the two claims
> the three-seed sample retracted are in `CHANGELOG.md`.

| metric | value | status |
| --- | --- | --- |
| wp-AUC, FROG `official` test, stride 5, 3 seeds | **86.29%** (86.11 / 86.33 / 86.43, sd 0.17 pp) | measured at the freeze |
| — at the 0.3 m radius | 85.19% (85.04 / 85.20 / 85.34) | measured at the freeze |
| recall at each seed's own threshold | 95.2% (95.0 / 95.3 / 95.2) | measured at the freeze |
| stage-2 candidates AP | 82.80% (3-seed mean; `stage2_probe.py` independently says 82.79%) | measured |
| memory gain over candidates | **+3.49 pp** (3-seed mean; +3.35 / +3.60 / +3.51) | measured at the freeze |
| CPU ms/frame, 4 threads, batch 1 | **19.32** median / 21.67 p99 (9 runs, 3 seeds, cold host) | measured on a cold host |
| — of which stage 2 / decode / memory | 10.45 / 1.70 / 7.23 | measured on a cold host |
| — the same on a warm host | 19.39 median / 21.78 p99 | measured at the freeze |
| phantoms per person-free frame | **0.596** at threshold 0.3 (0.573 / 0.567 / 0.648, sd 0.045), from candidates' 2.134 | measured — calibrated; **0.675** uncalibrated |
| — at threshold 0.9 | **0.0122** (820 / 767 / 1,061 detections in 72,533 frames) | measured — calibrated; **0.0015** uncalibrated (106 detections), see §5.5 |
| stage-2 parameters | 960,323 | measured |
| stage-3 parameters | **45,762** (independent of `K` — slots are state, not parameters) | measured |

> **Which of these rows the calibration moved, and which it cannot.** The shipped checkpoints carry a score calibration
> (§5.4). It is monotone, so every **rank-based** row above stands unchanged and is still what the shipped weights
> produce: both AP rows, the memory gain, and the recall at each seed's own threshold, that threshold being chosen by
> sweeping to a false-positive budget. The two **fixed-threshold** rows — the phantom column at 0.3 and at 0.9 — could
> not stand on a measurement taken before the key existed, and **they were re-measured on 2026-10-31**; both now
> quote the calibrated model, with the uncalibrated value beside it. They moved in **opposite directions** and §5.5 is
> where that is explained. The uncalibrated values stay reproducible from `weights_archive/frozen-frog-2026-10-30/`.

**The CPU figure is the one that decides deployment** (owner, 2026-10-19): FROG's frame period is **25 ms**, so
19.32 ms median leaves **5.7 ms of headroom (23%)** and the p99 leaves **3.3 ms**. A GPU number does not substitute.
Measured under the one CPU protocol — the three frozen seeds and the `dim 128` control interleaved inside one session on
an idle host, 2,000 consecutive scans at batch 1, one `--stage2` for every arm. On the cold host the `stage2` phase,
which is byte-identical work, spreads just **0.084 ms** across arms; that is the floor, and the frozen seeds' totals
spread 0.14 ms, *below* it, which is the check this sweep exists to pass.

**`dim 64` buys the only usable margin there is.** The `dim 128` control costs 22.34 ms median and **24.65 ms at p99**
against the frozen architecture's 21.67 — that is **0.35 ms** of headroom against 3.33, so the control technically
fits the frame period and has nothing left for a slow frame, a busy robot or a second node. The memory phase falls
10.08 → 7.23 ms (−28.3%, 34× the cold floor) and the total 22.34 → 19.32 ms (−13.5%).

> **Corrected 2026-10-30:** an earlier version of this section said the control was "over the 25 ms budget" at p99, on
> the warm sweep's 25.29 ms. The cold sweep reads **24.65 ms**, inside it. The claim was session-dependent and is
> withdrawn; what survives is that the control has no usable margin, which is the weaker and defensible statement.

> **Measured twice, and it reproduces.** The warm sweep and the cold one agree to **0.4%** on the total
> (19.39 and 19.32 ms) and **0.9%** on the `stage2` phase (10.56 and 10.45 ms), and their ratios agree too (memory
> −28.8% and −28.3%, total −14.6% and −13.5%). The cold run is quoted because its floor is four times tighter.
>
> **These rows are still not comparable with the earlier 17.73 ms**, and the discrepancy is now narrowed rather than
> explained. Two hypotheses are dead: it is **not thermal** (the cold host reproduces the level) and **not the
> stage-2 checkpoint** (`a69_no_aggregator_s0` and `a71_soft_label_s0` are both 960,323 parameters and both
> aggregator-free, so their forward arithmetic is identical — only the training target differs). The `stage2` phase
> nonetheless reads ~10.45 ms today against 9.35 ms on 2026-10-27 and 8.44 ms on 2026-10-11, the latter on the
> *aggregator-ful* network, which does strictly more work. Something in the environment changed between those sessions
> and this one, and it is unidentified. This is exactly why
> [`memory/commands.md`](../memory/commands.md) bans cross-session CPU totals and why the protocol interleaves: every
> conclusion here rests on within-session comparisons, which are unaffected.

### 5.3 Artifact

**Built 2026-10-30: `weights_archive/frozen-frog-2026-10-30/`**, 12 MB, with its own
[`MANIFEST.md`](../weights_archive/frozen-frog-2026-10-30/MANIFEST.md). It holds the stage-2 and stage-3 checkpoints
for all three seeds, their three `step3a_results.json`, all twelve latency JSONs and the sweep's own log so the
interleaving is checkable, and a manifest naming the producing commit (`98b0716`; last commit touching the model or
the training loop, `475255e`) together with the loading recipe, which needs neither a dataset nor a candidate cache.

`weights_archive/` is gitignored — weights are data — and each release now takes a dated subdirectory. The loose
`stage2/`/`memory/` files at its root are the **2026-10-11 release and a different architecture**; they differ in the
stage-2 aggregator, the beam target, the slot width and the recurrence, so files from the two releases do not pair.

**Built 2026-10-31: `weights_archive/frozen-frog-2026-10-31-calibrated/`**, the calibrated companion (§5.4), with its
own [`MANIFEST.md`](../weights_archive/frozen-frog-2026-10-31-calibrated/MANIFEST.md). Every weight tensor is
`torch.equal` to the 2026-10-30 release; the only difference is the added `calibration` key. **Cite 2026-10-30 for
the rank-based numbers and 2026-10-31 for everything read at a fixed threshold** —  which since the recalibration (§5.5) means the
phantom column is measured on the calibrated release and every other row on the 2026-10-30 one. They agree wherever the
transform is monotone, which is everywhere except a fixed threshold.

### 5.4 Score calibration

> **Measured 2026-10-31, three seeds, fitted on val.** A post-hoc temperature and bias on the memory's
> output logit, stored in each stage-3 checkpoint. It exists because the diagnosis found the rescore head shifts the
> *whole* score distribution down — a median −3.292 logits on people it keeps against −1.497 on those it loses —
> which leaves rank-based AP better while silently decalibrating any fixed threshold.

    calibrated_logit = (logit + bias) / temperature

Applied in `ObjectMemory._rescored`, to the candidate logit **only**: without a coasting head `_coasting` pins that
logit at `SILENT_COAST_LOGIT`, and a bias there would un-silence the coasting head that was removed. The constructor default is
the exact identity `(1.0, 0.0)`, so a checkpoint predating the key scores bit-identically.

| | seed 0 | seed 1 | seed 2 |
| --- | ---: | ---: | ---: |
| temperature | 0.7917 | 0.7424 | 0.7082 |
| bias | **−0.1792** | **+0.1580** | **+0.0807** |
| val AP, uncalibrated → calibrated | 81.8096 → **81.8096%** | 81.6475 → **81.6475%** | 81.7778 → **81.7778%** |
| val precision @0.3 | 65.50 → **70.20%** | 67.96 → **68.86%** | 66.46 → **69.04%** |
| val recall @0.3 | 84.75 → 81.52% | 82.56 → 81.91% | 83.91 → 82.05% |
| val FP/frame @0.3 | 1.436 → **1.114** | 1.252 → **1.192** | 1.363 → **1.184** |
| val NLL | 0.20333 → **0.19509** | 0.19018 → **0.18296** | 0.19711 → **0.18746** |

**Every temperature sharpens, but the biases do not share a sign**, so the miscalibration is a property of the
individual seed rather than of the architecture — which is why the pair is stored per checkpoint instead of published
as one recommended threshold. **The result worth quoting is not the per-seed gain**, which ranges from seed 0's
4.70 pp of precision for 3.23 pp of recall down to seed 1's 0.90 for 0.65. It is that the three seeds **converge on a
common operating point**, which is what a deployment holding a single number in a config file needs:

| spread across the three seeds | uncalibrated | calibrated |
| --- | ---: | ---: |
| precision @0.3 | 2.46 pp | **1.33 pp** |
| recall @0.3 | 2.19 pp | **0.53 pp** |
| FP/frame @0.3 | 0.184 | **0.078** |

**AP is invariant by construction** — the transform is monotone for any positive temperature — and that is what made
it safe to apply after the freeze rather than before it. Seeds 0 and 2 nonetheless report AP differing by
**±5.96e-8**, one float32 ulp near 0.82, with seed 1 at exactly 0. That was chased to a definite answer rather than
waved off: across all three seeds and 6.4 M detections there are **zero inversions** — rounding to nearest is itself
monotone, so no pair can swap — while **24,812 to 26,010 adjacent pairs per seed become tied** that were distinct
before, because sharpening pushes logits onto a coarser part of the sigmoid's float32 grid. `_prec_rec_2d` accepts
tied detections in mergesort order, so a collapsed tie can reorder within its group and move AP by a hair. It is an
artifact of float32 scoring, two orders of magnitude below the 0.01 pp this project reports to.

> **Fitted on val, never on test.** `calibrate_rescore.py` refuses `--split test` outright, so the transform is never
> chosen on the split it would be reported on. The fit's labels follow the metric's own rule — detections accepted in
> descending score order, one-to-one within the match radius — and a cross-check requires the labels' recall at 0.3 to
> agree with `score_detections`' own to within 2 pp; all three agreed to ~0.001. See `CHANGELOG.md` for the two label
> defects that a first attempt died of.

### 5.5 The phantom column, re-measured on the calibrated checkpoints

§5.4's transform is monotone, so it cannot move an AP -- but it moves every number read at a **fixed** threshold, and the
phantom column is the fixed-threshold row this project leads with. The phantom recalibration re-ran it: `utils/empty_scene.py` over all
**72,533 person-free frames** of FROG `transferred`, three seeds, each stage 3 paired with the stage 2 whose candidates it
learnt from, which is exactly how the freeze measured it. The script needed no change and no flag; `object_memory` restores the
pair from the checkpoint, which is the point of shipping it there.

| person-free frames, 3 seeds | uncalibrated | **calibrated** | change |
| --- | ---: | ---: | ---: |
| stage-2 candidates, FP/frame @0.3 | 2.1336 | **2.1336** | **identical** |
| whole detector, FP/frame @0.3 | 0.6749 (sd 0.073) | **0.5956** (sd 0.045) | **-11.8%** |
| — frames holding any @0.3 | 31.93% | **29.41%** | -2.52 pp |
| — FP/frame @0.3, beyond the 10 s fade | 0.5240 | **0.4617** | -11.9% |
| whole detector, FP/frame @0.9 | 0.0015 (sd 0.0023) | **0.0122** (sd 0.0022) | **8x worse** |
| — detections @0.9, all three seeds | 106 (298 / 0 / 20) | **883** (820 / 767 / 1,061) | +777 |
| — frames holding any @0.9 | 0.15% | **1.20%** | +1.05 pp |

**The candidates row is identical to four decimal places, and that is the control.** The key is stored in stage 3; stage 2's
candidates come from a network the calibration never touched. So every change in the rows below it belongs to the memory's score and
to nothing else -- not to a different cache, a different split or a different decode.

**The effect reverses with the threshold, and only measuring it would have said so.** Dividing by a temperature below 1
sharpens in both directions: it pushes the bulk of the distribution down, which is why 0.3 improves, and it lifts the
confident tail, which is why 0.9 gets eight times worse. Seed 1 is the clearest case -- **zero** detections above 0.9 across
all 72,533 frames uncalibrated, **767** calibrated. Against stage 2's own 0.666 at that threshold the qualitative claim
survives, **-98.2%** rather than -99.8%, but the number is not the one that was published.

**At 0.3 the seeds also come closer together**, as §5.4's val measurements said they would, though less tidily than on val:
the between-seed spread falls from 0.136 to 0.081 FP/frame and the sd from 0.073 to 0.045. **At 0.9 they do not converge at
all** -- the sd is unchanged at 0.002 -- so that threshold sees a pure shift, not a shared operating point.

**One uncalibrated figure was not computable and now is.** The recurrence share at 0.9 -- how many phantoms reappear within
0.3 m in the next frame -- had no value for seed 1, which emitted nothing to recur; the three-seed figure is now **82.3%**,
against 93.9% at 0.3. Both stay far below the 99.8% that real people score.

---

## 6. Other datasets

### 6.1 FROG `balanced` — the same values, and the one place the run departed from them

**The proposal for FROG `balanced` is section 5.1's table, unchanged.** Nothing was re-tuned for this partition and
nothing in the evidence suggests anything should be. `balanced` re-deals the same six recordings of the same venue
into different splits: the sensor, the 720-beam grid, the 180° field of view, the 10 m annotation range and the 40 Hz
rate are all identical, so every parameter that section 5.1 justifies by the *dataset* carries over by construction,
and every one it justifies by a tie was tied on data drawn from these same recordings. What `balanced` changes is the
**composition** of each split — a fifth of its frames contain nobody — and composition bears on what a number means
rather than on what width a convolution should be.

This is a recommendation by transfer, and it was exercised rather than merely asserted: the two trained detectors'
checkpoints record **identical** values for `dim` (64), `heads` (4), `recurrence` (minGRU), `slots` (256), slot
exchange, learned matching and coasting (all off), the room frame, `label_sigma_m` (0.3), `label_radius` (0.6), the
block (ConvNeXt), dropout (0.1) and the channel widths. The partition is the only deliberate difference, and the
transferred recipe reached **82.49%** on `balanced`'s own test and **84.93%** on `official`'s own frames against the
`official`-trained **86.29%** — so the values transfer at a cost of 1.36 pp attributable to the training split, not to
a mis-set parameter.

**One departure, recorded because it is in the run the numbers come from.** The `balanced` run trained stage 3 with
`--chunk-s 1 10`, a 1 s → 10 s curriculum, where section 5.1 adopts a flat **10 s and no curriculum**. The adopted
choice was adopted on a *tie* — the curriculum matches it on accuracy and costs about 24% more time — so this does
not put the `balanced` figures on a different footing, but it does mean they were not produced by the table above in
every respect. `utils/queue_balanced.py` keeps the flag as it ran, so a further seed reproduces these numbers rather
than a near-miss of them; a fresh study on this partition should use the adopted `--chunk-s 10`.

**What this section does not claim.** No parameter sweep has been run on `balanced`, so "the same values" is a
transfer supported by one seed, not a measured optimum for this partition. If a sweep is ever run here, the two
candidates worth moving first are the ones composition could plausibly touch: the beam target's `label_sigma_m` and
the memory's `fade_time_s`, since a fifth of the frames now carry no person to spread a Gaussian over and no person
for a slot to wait for.

**Phase 4, one seed (2026-12-03).** The same `balanced` stage 2 under phase 4's memory, out of fold by recording,
featureless and at 64 slots, reads **84.14%** whole against 77.89% for stage 2, where the 2026-11-04 memory read
82.49%. At the calibrated operating threshold its test's 21,149 person-free frames hold 0.193 detections each, against
stage 2's 1.297. CPU 14.98 ms median, 16.92 ms p99, in the same sweep as `official`'s 15.90.

**Three seeds (2026-12-18).** Seeds 1 and 2, each on its own stage 2, read 83.40% and 83.70%: **83.75 +- 0.37%** whole and 77.97 +- 0.20% at stage 2, the memory's gain +5.77 +- 0.53 pp, so seed 0 was the high draw.
On the person-free frames the memory leaves 8.30 +- 0.56 detections a second at a 0.5 threshold, against stage 2's 56.45 +- 7.14.

### 6.2 DROW — proposed 2026-11-25, final at five seeds 2026-12-03

> **With the range paste** (2026-12-15, `memory/performance-log.md`; DROW's drop-in since 2026-12-10, section 4.1):
> **76.67 +- 1.06%** whole (77.25 / 78.08 / 75.30 / 76.13 / 76.59) and **63.19 +- 1.36%** at stage 2, AP at 0.3 m
> 67.63%; per class at stage 2, wheelchair 80.99 and walker 55.63%. It is training-only, so the network and its speed
> are the ones below.
>
> **Phase 4**, without it (`memory/performance-log.md`): the proposal below at five seeds reads **73.48 +- 2.61%** whole
> (75.48 / 75.93 / 71.81 / 74.41 / 69.79) and **57.96 +- 2.10%** at stage 2, AP at 0.3 m 66.76%; CPU 19.37 ms median,
> 21.06 ms p99, against a 78.7 ms scan period. Seed 0's 75.48%, which the tables below quote, was the second best of five.
> Per class at stage 2: pedestrian 57.96, wheelchair 77.63, walker 45.83, any class 67.83%.
>
> **DROW `balanced`**, the fixed split (`memory/data-model.md`): no recording's segments cross a split, every split
> 23-24% enclosed, every class's share held within 3 / 3 / 2 pp. One seed, the same recipe: **75.91%** whole, 60.27% at
> stage 2, inside the five-seed range; wheelchair 69.55%, and **walker 7.64%** on 390 test walkers, against 4.72% on the
> geometry-only `geometry-balanced` and 45.83% on `official`.
> **With the range paste, three seeds** (2026-12-18): **75.77 +- 2.84%** whole (72.56 / 77.93 / 76.82) and 62.78 +- 2.60% at stage 2.
> The paste is neutral here, where it gains 3.19 pp on `official`; at stage 2 it lifts the walker to 20.51 +- 4.41% and reads wheelchairs at 70.83 +- 3.66%.
> What the walker AP measures is how near a split's walkers
> are: stage 2 finds them within 2 m on every split (84 / 93 / 67% at 0.3) and loses them past it, the wheelchair taking
> them at 2-4 m, and 36% of `official`'s test walkers lie within 2 m against 7% of either repartition's
> (`class_confusion.py`, `memory/performance-log.md`). Past 2 m the class does not carry: stage 2 finds 92% of its own
> training walkers at 2-4 m against 36% of the held-out test's, and `balanced`'s held-out walkers there take in as many
> beams as its training ones (16.9 against 16.7).

**DROW is the FROG architecture with five plug-ins on**: the per-beam norm, kernel 5, the softmax head, and three
training-only levers (transplant, beam roll, densified bursts). The out-of-fold featureless memory is on as well.
Everything else is section 5.1's value. The FROG -> DROW zero-shot and fine-tuned regimes are parked by the owner
(2026-11-06): the DROW column is native training only.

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
| range paste | **0.5** -- a drop-in since 2026-12-10; phase 4's seeds were trained without it | none | plug-in |
| beam target, decoder, aggregator | 0.3 m Gaussian, `nms-mean`, off | the same | inherited |
| merge radius | person **0.5**, wheelchair **1.0**, walker **1.2 m**, nothing across classes | 0.5 m | chosen on val (`merge_radius_sweep.py`); person candidates unchanged |
| stage-2 weights | **val chooses** -- the val-best checkpoint on every combined run | the recipe's average | DROW peaks at epochs 5.5-10.5, past every recipe window |
| stage-3 candidates | **featureless, out of fold**, two folds by calendar day | in fold, with features | plug-in; DROW ties either way |
| slots / training floor | **64 / 45 epochs** | 256 / 5 | plug-ins; val is one recording (71% of its people) |
| the rest of stage 3 | minGRU, `dim 64`, 4 heads, 10 s chunks, room frame, `sigma_m` 0.6, `gate_m` 0.6, 10 s fade, no exchange / learned match / coasting | the same | inherited; 35 s chunks tie |

**Results, DROW `official` test, every annotated frame, wp-AUC at 0.5 m, seed 0:**

| configuration | stage 2 alone | whole detector | the memory's lift |
| --- | ---: | ---: | ---: |
| the frozen FROG architecture with DROW's values (seeds 0-1) | 29.84% | 43.82% | +13.98 pp |
| per-beam norm, kernel 5, softmax head, synthetic room | 51.95% | 65.76% | +13.82 pp |
| the same with the transplant in place of the room | 55.38% | 73.66% | +18.28 pp |
| transplant + roll + densified, featureless out of fold, 256 slots | 60.64% | 75.09% | +14.45 pp |
| the same, in fold | 60.64% | 75.06% | +14.42 pp |
| **the proposal at 64 slots with the 45-epoch floor** -- adopted, a tie | 60.64% | **75.48%** | +14.84 pp |

| DROW references, same frames and scorer | wp-AUC | CPU ms/frame |
| --- | ---: | ---: |
| **TAKHeLiPeD, proposed** | **75.48%** | **8.58** (the range-pasted seeds), against a 79 ms scan period |
| DROW3 at one frame, retrained here on DR-SPAAM's recipe | 63.20% | not timed at one frame |
| DROW3, its published weights | 66.48% | 222.28 |
| DR-SPAAM, its published weights, streaming | 69.08% | 99.89 |
| DR-SPAAM retrained here on its own DROW recipe, streaming, one seed | 67.40% | the same network |
| *published:* DROW3 / DR-SPAAM / Li2Former | 71.7% / 70.3% / 76.4% | -- |

The speeds are DROW's own scans in the comparison table's one session (2026-12-21, `docs/COMPARISON.md`). At 64
slots the memory phase fell from 5.94 to 4.23 ms in phase 4's sweep, under the slower CPU build that session used.

**What was tried on DROW and not adopted**, each with its reason: the metric field (adds nothing on the adopted
stage 2), the corridor-shaped room (ties the room; the transplant replaced both), the coarse temporal convolution
(the memory takes back its stage-2 gain), 35 s chunks (a tie at 4.8x the time), and the in-fold memory (ties out of
fold here, and out of fold is the one recipe that serves all three datasets).

**What is still open**: before the levers, the per-beam stage 2 reached half the cutout's AP or less past 3 m, and
nothing tried moved that. It has not been re-measured part by part on the combined stage 2.

### 6.3 JRDB — proposed 2026-11-25, final at three seeds 2026-12-03

> **Phase 4** (`memory/performance-log.md`): the proposal below, with circular padding, at three seeds reads
> **76.03 +- 1.01%** whole (75.58 / 75.32 / 77.19) and **71.25 +- 1.09%** at stage 2, AP at 0.3 m 71.22%; CPU 22.66 ms
> median, 25.19 ms p99, against a 66.7 ms scan period. Identity with each tracker's val-chosen gallery: the memory IDF1
> 51.08 +- 1.49%, SORT 50.84 +- 0.36%, a tie (46.65 and 37.04% without it); MOTA 42.83 against 34.69%. The tables
> below are seed 0's, before circular padding was retrained in.
>
> **JRDB's split is already the fixed one**: DR-SPAAM's released code validates on its 10 test recordings, so its
> checkpoint is chosen on test; this keeps that test and holds three of the 17 training recordings out as val.

**JRDB is the FROG architecture with the per-beam norm, kernel 5 and the synthetic room on**, under the same
out-of-fold featureless memory. JRDB has one class, so the softmax head does not apply. It has no annotated empty
training scan, so the transplant has no donors. Its scans are full circles, so beam roll ties.

| parameter | JRDB | FROG (5.1) | basis |
| --- | --- | --- | --- |
| beams / field of view | **1,091 / 360 deg** -- two lasers merged by DR-SPAAM's code | 720 / 180 deg | dataset |
| rate / annotation | 15.0 Hz, every scan | 40 Hz, every scan | dataset |
| `max_range_m` | **25 m** | 10 m | dataset |
| label radius | **0.4 m**, person only | 0.6 m | DR-SPAAM's JRDB radius |
| split | DR-SPAAM's test (a held-out part of the 2019 train split, the only one with 2D laser); val is three held-out training recordings | -- | DR-SPAAM chose its checkpoint on test; this one does not |
| scoring | DR-SPAAM's visibility rule | -- | ignoring the unseen labels lifts AP 0.93 pp |
| block normalisation / kernel | **per beam / 5** | scan-wide / 7 | plug-ins (4.1) |
| geometry | **synthetic room 0.5** | none | plug-in; the corridor is 2.5 pp under it |
| circular padding | **on** | -- | plug-in, a tie at stage 2 (71.81 against 71.11%), adopted for full circles (owner, 2026-11-26); phase 4 retrains seed 0 with it |
| stage-2 weights | the val-best checkpoint | the recipe's average | val's averaging choice changes nothing on JRDB |
| DR-SPAAM's training targets (`--ignore-unseen-m`) | off | -- | they cost about ten points |
| stage-3 candidates | **featureless, out of fold**, two folds by index | in fold, with features | plug-in: +4.70 pp over in fold |
| slots / training floor | **64 / 45 epochs** | 256 / 5 | plug-ins; val is three recordings |
| the rest of stage 3 | as section 5.1 | -- | inherited |

**Results, JRDB test as DR-SPAAM reads it, every labelled frame, wp-AUC at 0.5 m, seed 0:**

| configuration | stage 2 alone | whole detector | the memory's lift |
| --- | ---: | ---: | ---: |
| the frozen FROG architecture with JRDB's values | 59.78% | 59.34% | -0.37 pp (stopped at epoch 1; seeds 1-2 add +8 to +12 once trained) |
| per-beam norm, kernel 5 | 65.47% | 64.96% | -0.48 pp |
| + synthetic room, in fold, the 45-epoch floor | 71.11% | 72.87% | +1.86 pp |
| + featureless out of fold, 256 slots | 71.11% | 77.57% | +6.56 pp |
| **proposed: the same at 64 slots** -- adopted, a tie | **71.11%** | **77.32%** | +6.31 pp |
| the proposal's stage 2 with circular padding, one-seed screen | 71.81% | -- | -- |

The whole detector runs in about 22 ms a frame on the CPU (256 slots, JRDB's own scans), against a 67 ms scan period.
**Against published JRDB figures**, DR-SPAAM 84.9% and DROW3 82.9%, it sits 5-8 pp under. Those two are no longer
README figures: they are Jia et al., ICRA 2021, Table II. They read the same input as this run (the two 2D lasers
merged to 1,091 points), the same 10 test sequences and the same visibility rule, but train on 17 sequences where this
run trains on 14. **Li2Former's 81.4% is not comparable at all.** Its paper (Section IV-A1) synthesises
JRDB's 2D input from a 10 cm knee-height slice of the 3D point cloud and ignores labels under four points; this run
reads JRDB's 2D lasers. **The like-for-like reference**, DROW3's cutout retrained here on these files under
DR-SPAAM's JRDB recipe, reads **71.71%**: level with stage 2 alone and 5.6 pp under the whole detector, the same order
as on DROW. Its CPU time on JRDB's own scans, from phase 5's speed session, is 231.16 ms. DR-SPAAM itself, retrained
here on its own JRDB recipe (2026-12-22, one seed), reads **70.91%** in its streaming form, 0.8 pp under that cutout.

**JRDB's false positives are the detector's, not the labels'** (`utils/jrdb_false_positives.py`, 2026-11-27). Its
false positives a frame are the highest of the three datasets. Read against the rosbags' stitched panorama and
Velodyne clouds, those on no one sit on structure edges and furniture, as the cutout's do. Almost none sit on a
person the 3D labels missed: only 0.9% of JRDB's 2D boxes have no 3D label, and false positives land on labelled
people's bearings at or below chance. One mode is TAKHeLiPeD's own: static structure within 1.5 m of a parked
robot, which the cutout does not fire on.

**The near range is TAKHeLiPeD's weak band on JRDB** (`jrdb_visibility.py --range-edges 1.5`, labels and detections both
cut, 2026-11-27). AP at 0.5 m, seed 0:

| JRDB test | stage 2 | whole detector | the cutout |
| --- | ---: | ---: | ---: |
| every range | 71.11% | **77.32%** | 71.71% |
| under 1.5 m: 3,838 seen people, 7.4% | 64.41% | 75.44% | **80.26%** |
| 1.5 m and beyond | 70.30% | **76.04%** | 69.70% |
| detections a frame at peak F1, under 1.5 m (0.56 people a frame) | 0.90 | 0.89 | 0.41 |

- Under 1.5 m the whole detector trails the cutout by 4.8 pp, and stage 2 by 15.9 pp. The memory recovers 11.0 pp
  of it there, against 5.7 pp beyond. Beyond 1.5 m the whole detector leads by 6.3 pp.
- Near the robot TAKHeLiPeD reports more than there are people, the cutout fewer.
- A band's AP is not a share of the whole's: the pooled 77.32% sits above both bands, so dropping the near band does
  not raise the rest.
- **Read on every dataset 2026-11-28, finer bands**: the 0-1 m band trails the best band by 10-17 pp on FROG, DROW,
  JRDB and Sixth-Sense alike, and DROW's cutout trails there too -- so the near range is hard for every detector, not
  an architecture limit of the full scan. On DROW the whole detector beats the cutout in every band, by +21.4 pp under
  1 m, where a person no longer fits one cutout; on JRDB the cutout leads in every band under 5 m, by 1.4-4.5 pp, and
  loses by 22-24 pp beyond.
- **On JRDB the near deficit is an over-report, not a miss**: at 0-1 m the whole detector misses fewer people than the
  cutout (0.050 against 0.085 a frame) and reports 0.216 false positives against 0.019, 0.095 of them beside a person.
  Wider median windows (33 deg, or 33, 66 and 132 deg) and drawing near scans more often were screened at stage 2 and
  do not move the near band or its false positives (`memory/rejected-ideas.md`). The remaining lever is the decode: a
  merge radius that widens near the robot. Circular padding, adopted for full circles, already gains +2.8 / +11.8 pp
  under 1.5 m at stage 2.
- **That merge was screened and ties** (2026-11-28): JRDB 77.65% retrained against 77.32%, DROW 75.58% against 75.48%;
  it stays a plug-in, off (`DecodeSettings.near_m`). The near false positives belong to stage 2 and do not fall with it.
- **Every band's errors by cause** (2026-11-29, `range_bands`, each detector at its own peak-F1 threshold): the same two
  causes lead under 1 m, between 1 and 3 m and beyond 3 m, on all four datasets -- **a person with a candidate inside
  0.5 m that scored below the threshold** (63-94% of the misses past 1 m) and **a confident detection on no one** (56-99%
  of the false positives). Displaced detections, duplicates and people with no candidate at all are each a few percent.
  The exceptions are where the scan gives too little: under 1 m on DROW, where both detectors miss mostly by having no
  candidate, and beyond 3 m on Sixth-Sense (29% absent). So the near and the far band fail by the detector's ranking,
  not by its grouping or its reach -- no range-specific mechanism is indicated, which is why range-specialised detectors
  are written up as future work (`PAPER.md`). **The far band's lead over the cutout has a cause too**: beyond 3 m on JRDB
  the cutout misses mostly by proposing nothing (0.89 of its 1.78 misses a frame are absent), where TAKHeLiPeD has a
  candidate and ranks it low (1.50 of 1.68).

### 6.4 FROG under the same stage-3 changes

The stage-3 plug-ins were also run on FROG's frozen seed-0 stage 2. The featureless out-of-fold memory reads
**87.37%**, and at 64 slots **87.54%**, against the frozen seed's 86.11% and the three-seed 86.29%: 1.1-1.4 pp,
outside FROG's 0.17 pp spread. **Adopted on FROG 2026-11-25 (owner).** This changes the frozen FROG recipe's stage 3,
so the multi-seed runs re-measure every FROG figure the memory touches. FROG's stage 2 is unchanged by every proposal
here.

**Phase 4, three seeds (2026-12-03)**: **87.56 +- 0.11%** whole (87.54 / 87.68 / 87.47) over stage 2's 82.79 +- 0.10%,
the memory's gain +4.77 pp against the freeze's +3.49 on the same stage-2 checkpoints; AP at 0.3 m 86.44%. At the
calibrated operating threshold, FROG `transferred`'s 72,533 person-free frames hold **0.353 +- 0.022** detections each
(stage 2 1.639) and 22.0% of them hold any. CPU 15.90 ms median and 18.71 ms p99 -- stage 2 9.76, decoding 1.78,
memory 4.44 ms -- in phase 4's one matched sweep, which is not comparable with the freeze's 19.32 ms from another
session.

### 6.5 Sixth-Sense — proposed 2026-11-27, final 2026-12-07

> **Final 2026-12-07** (`CHANGELOG.md`), after being held from 2026-12-04 until its test results were understood.
> The one change from the proposal below is the memory: fed the full circle, with its loss inside the camera's window.
> Why, and the three seeds' readings, are in `PAPER.md`, section "The same detector on Sixth-Sense"; the one-seed
> tables below are kept as they were measured.

**Sixth-Sense is JRDB's configuration, trained on a camera's crop and read round the full circle.** Arreghini et al.'s
public recording (Zenodo 10.5281/zenodo.14936069) fuses two planar lasers, at 95 and 329 mm, into one 360-ray scan at
1 deg and 10 Hz. Its training labels come from an RGB-D body tracker on the robot's head camera and exist only inside
the camera's view, which moves as the head pans; its test labels come from OptiTrack, over the full circle, on one
recording. So the network trains on the 64 rays about the camera's axis, never on an unlabelled beam, and the same
weights are read on all 360.

| parameter | Sixth-Sense | JRDB (6.3) | basis |
| --- | --- | --- | --- |
| beams / field of view | **training: the camera's 64 rays, 1 deg apart; reading: 360 / 360 deg** | 1,091 / 360 deg | dataset: labels exist only in the camera's view |
| rate / annotation | 10 Hz, every scan | 15 Hz, every scan | dataset |
| labels | training and val: the body tracker, inside the camera's view; test: OptiTrack, full circle (2.38 people a frame) | the 2D lasers' visible labels | dataset |
| `max_range_m` | **10 m** | 25 m | the fused scan's own |
| label radius | 0.4 m | 0.4 m | JRDB's |
| split | the authors' released model's: train seven `corridor` recordings, `break_area` 17:17, `lab` 01-28; val `break_area` 17:35; test `lab` 01-29, 8,335 frames | -- | their released model is then scored on a recording it never saw |
| block normalisation / kernel / geometry | per beam / 5 / synthetic room 0.5 | the same | JRDB's recipe (owner, 2026-11-26); the frozen FROG stage 2 reads 6.0 pp lower end to end (below) |
| circular padding | **off in training**, an open arc; **on at inference** on the full circle (`stamp_circular.py`) | on | a tie (+0.32 pp), adopted under the full-circle rule (owner, 2026-11-27) |
| stage 3's pose | training: odometry turned by the crop's bearing; reading: plain odometry | odometry | the crop's frame turns with the camera |
| stage 3 | featureless, out of fold by index, 64 slots, 45-epoch floor | the same | JRDB's |

**Results, the test recording, AP at 0.5 m, seed 0**, the same weights in every row:

| reading | stage 2 alone | whole detector | the authors' released model |
| --- | ---: | ---: | ---: |
| **the full circle, wrap on -- the headline** | 60.91% | **67.94%** | 63.98% |
| the full circle scored inside the camera's window, the view their crop figure is read in | 42.79% | 41.39% | 44.94% |
| the camera's crop as input, the training view | 38.44% | 25.92% | -- |

| CPU, 4 threads, batch 1, three interleaved rounds, against a 100 ms period | median | p99 |
| --- | ---: | ---: |
| TAKHeLiPeD on the full circle: stage 2 11.1, decoding 2.6, memory 3.9 ms | **17.64 ms** | 20.27 ms |
| the authors' released model: network 3.2, peak suppression 1.1 ms | **4.35 ms** | 5.82 ms |

- **On the full circle the whole detector leads the authors' released model by 4.0 pp**, at four times its CPU cost.
  Their model is a 32,360-parameter FCN over 30 past scans, and its time is a floor: the 30-scan history is read from
  the file, where a robot would build it by moving 29 past scans into the current pose.
- **Inside the camera's window both read 41-45%**, against 63-72% outside it, and theirs leads by 3.6 pp: the
  region the head looks at is hard for either detector (`memory/dataset-properties.md`).
- **The crop as input is not a deployment.** There the memory loses 12.5 pp, because people cross the window's
  edges as the head pans; fed only the window's candidates in the plain room frame it loses the same (26.35%). A
  fixed laser has no moving field of view, and on the full circle the memory adds 7.0 pp.

**The plug-ins are on here against their condition, and end to end they win by 6.0 pp.** Sixth-Sense's test room is
in training (`lab`, the day before), as FROG's is, so section 4.1's condition says the per-beam norm, kernel 5 and the
room should be off. The frozen FROG stage 2 was run end to end with everything else unchanged: its own two fold
networks, memory and calibration (`queue_sixth_sense.py`'s condition arm). One seed, AP at 0.5 m:

| reading, seed 0 | JRDB's recipe, the proposal | the frozen FROG stage 2 | difference |
| --- | ---: | ---: | ---: |
| stage 2, val (the crop) | 82.44% | 81.54% | +0.90 |
| stage 2, test crop | 38.44% | 41.37% | -2.93 |
| stage 2, full circle, unwrapped / wrapped | 60.36 / 60.91% | 57.40 / 57.90% | +2.96 / +3.01 |
| stage 2, inside the camera's window / outside it | 42.79 / 63.32% | 42.77 / 60.15% | +0.02 / +3.17 |
| **whole detector, full circle, wrapped -- the headline** | **67.94%** | 61.91% | **+6.03** |
| whole detector, inside the camera's window / outside it | 41.39 / 71.74% | 38.15 / 68.21% | +3.24 / +3.53 |
| whole detector, test crop | 25.92% | 28.49% | -2.57 |
| false positives a frame at 0.3 on the wrapped circle, stage 2 / whole | 13.48 / 4.80 | 7.97 / 2.46 | |

- **On the headline the proposal leads by 6.0 pp**, twice JRDB's stage-2 seed spread, so even on one seed it is not
  a tie. The memory adds 7.0 pp to the proposal's candidates and 4.0 pp to the frozen stage 2's.
- **Read part by part, the condition holds per view, not per recording.** On the crop, the view training saw, the
  frozen stage 2 leads by 2.9 pp, as on FROG. Inside the camera's window the two stage 2s tie to 0.02 pp. Outside
  it lie 296 deg of rays the crop-trained network never had as input, and there the parts buy 3.2 pp. That reading is
  one seed's: an observation, not a rule.
- **The pooled circle's gap, 6.0 pp, is wider than either part's.** AP on the whole circle also ranks the window's
  detections against the rest, and the frozen arm's memory mixes the two regions' scores worse. Weighted by their
  people, its parts predict 63.8% against the 61.9% read.
- The frozen stage 2 fires fewer false positives at the threshold, and its memory keeps that lead. AP ranks the other
  way.

**Proposed: JRDB's recipe for phase 4**, which `queue_phase4.py` already trains. The owner decides.

- **Not tried**: the transplant and the other plug-ins, by the owner's call to take JRDB's recipe; beam roll, whose
  condition is a sector scan, since the crop already turns with the camera; and stage 3 trained on the full circle,
  which would feed it unlabelled beams.

---

## 7. Training: the script, its defaults, and the files it writes

**One script trains both stages**: `utils/train_takheliped.py`, run from `utils/`. `train.py` and `evaluate.py` are
the cutout detectors' and do not train or score TAKHeLiPeD. Each run writes into its own `--out-dir`. By convention
that is `checkpoints_three_horizon/<name>_s<seed>/`, and the `utils/queue_*.py` scripts spell out every recipe flag
for flag.

### 7.1 The modes

| mode | what it does | needs |
| --- | --- | --- |
| `step2` | stages 1-2: single annotated frames, DROW's head loss, the checkpoint chosen on val AP, every annotated test frame scored | the dataset |
| `average_checkpoints.py <run>` | stage 2's weight averaging over the run's periodic checkpoints; `--val-chosen` lets val pick among the val-best checkpoint, the recipe's windows and windows centred on the run's peak | `step2 --checkpoint-every 0.25` |
| `step3a --stage2 <ckpt>` | stage 3: the candidates decoded once and cached, the recordings played as parallel streams in chunks, chosen on val AP over warmed-up windows, the whole detector scored on test | a stage-2 checkpoint |
| `score --stage2 <ckpt> --memory <ckpt>` | scores a finished pair on another split, stride, partition or range | both checkpoints |
| `step1`, `step3b`, `step4` | research modes: the memory on LFE-Peaks candidates, a prior fed back into stage 2, a slot-count replay | -- |

`calibrate_rescore.py` fits the post-hoc temperature and bias of section 5.4 on val and writes them into the stage-3
checkpoint. `tracking_baselines.py latency --device cpu --threads 4` is the one CPU protocol.

`merge_radius_sweep.py --stage2 <ckpt> --stamp <fold ckpts>` chooses stage 2's decode on val: a merge radius per class,
then a radius across classes. Where val moves off the default (0.5 m, nothing across classes), it writes copies of the
full and fold networks that decode that way, `step2_calibration.<source>.merge-<radii>-x<cross>.pth`. Stage 3 is then
trained on those copies. Every reader of candidates decodes a stamped copy its own way, under its own cache key.

### 7.2 Defaults and the flags that matter

**Defaults are the simplest model**: the frozen FROG stage 2 and the adopted memory (64 slots, no decoder features),
with every plug-in of section 4.1 off. One default is FROG's and must be overridden elsewhere: `--max-range-m 10`,
which shapes the network, so stage 3 reads it from the stage-2 checkpoint and refuses the flag. Queue scripts written
before 2026-11-25 pin the old stage-3 defaults (`run_queue.OLD_STAGE3_DEFAULTS`, `--slots 256 --candidate-features`)
so they still run the commands they ran. A checkpoint loads as it was trained whichever flag it stored.

| flag | default | used | meaning |
| --- | --- | --- | --- |
| `--dataset` | `frog` | `drow`, `jrdb`, `sixth-sense` (`sixth-sense-circle` scores only) | the recording source; stored in every checkpoint |
| `--frog-mode` | `official` | DROW `official-densified` | the partition (FROG `official` / `transferred` / `balanced`, DROW `official` / `geometry-balanced` / `geometry-shifted` / `official-densified`, Sixth-Sense `official` / `balanced` / `geometry-balanced`, each also `-sanitized` / `-stall-unscored` for a stalled laser, `memory/data-model.md`); `evaluate` refuses to mix two |
| `--seed` | 0 | 0-4 | -- |
| `--resume` | off | always in a queue | continue from `<mode>_resume.pth`, written after every evaluation |
| *step2:* `--max-range-m` | 10 | DROW 29.99, JRDB 25, Sixth-Sense 10 | the model's range; a missing or out-of-range return reads as this value |
| `--label-radius` | the dataset's | -- | one radius, or one per class |
| `--label-sigma-m` | 0.3 | -- | the soft Gaussian beam target |
| `--norm` / `--kernel-size` | `scan` / 7 | DROW, JRDB: `position` / 5 | plug-ins |
| `--head` / `--class-norm` | `binary` / `softmax` | DROW `multiclass` | plug-in |
| `--enclose` / `--enclose-shape` / `--transplant` / `--roll-deg` / `--paste` | 0 / `room` / 0 / 0 / 0 | JRDB `--enclose 0.5`; DROW `--transplant 0.5 --roll-deg 30 --paste 0.5`; Sixth-Sense `--paste 0.5` recommended | training-only plug-ins |
| `--field-m`, `--temporal-span-s`, `--aggregator` | off | off | screened and not adopted |
| `--circular` | off | JRDB | a full-circle scan read as a circle (stored, refused off a full circle; adopted for JRDB). Sixth-Sense's crop-trained weights are wrapped for the full circle by `stamp_circular.py` |
| `--batch-attention` / `--afm` | off | off | screened and not adopted: BatchFormer's training-only stream; Li2Former's adaptive focusing on the vote term |
| `--checkpoint-every` | 0 | 0.25 | periodic checkpoints, which averaging needs |
| `--max-epochs` / `--patience` / `--min-epochs` | 20 / 12 evaluations / 2 | -- | evaluations every 0.25 epochs |
| `--fold` / `--folds` / `--fold-by` | 0 / 0 / `index` | 0-1 / 2 / FROG `recording`, DROW `day` | trains a fold network for out-of-fold candidates |
| *step3a:* `--fold-stage2` | none | the two fold networks' checkpoints | out-of-fold candidates |
| `--candidate-features` | off | off | the memory also reads stage 2's decoder features |
| `--inclusive` | off | off (DROW's persons lose 2.88 pp) | every class's candidates, each one's class read beside score and place |
| `--slots` | 64 | 64 | slot capacity |
| `--min-epochs` / `--patience` / `--max-epochs` | 5 / 8 / 100 | DROW, JRDB `--min-epochs 45` | the training floor |
| `--chunk-s` / `--recurrence` / `--dim` / `--heads` | 10 / `mingru` / 64 / 4 | -- | the adopted memory |
| `--exchange` / `--learned-match` / `--coast` | off | the queues pass `--no-...` explicitly | rejected bookkeeping arms |
| `--room-frame` | on | -- | `--no-room-frame` where there is no odometry |

### 7.3 The weight files

**A checkpoint is a `torch.save`d dict**, loadable with `weights_only=False`. It stores **its own command line**, so it
rebuilds the network it was trained as with no flags passed:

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
- network: `channels`, `block`, `aggregator`, `kernel_size`, `expansion`, `blocks`, `bottleneck_blocks`, `local_level`,
  `norm`, `field_m`, `temporal_lags`
- head: `vote_frame`, `head`, `class_norm`, `classes`

- decode, not shape: `merge_radii_m`, `cross_class_m`, present once stamped (`decode_settings`)

A key missing from an older checkpoint falls back to the constructor's default. `object_memory(checkpoint, ...)` does
the same for stage 3: the slot count, the rescoring arms, the frame and the calibration. It also reads whether the
memory reads decoder features (`candidate_features`, or the older `no_candidate_features`), and whether it is
inclusive (`inclusive`, `memory_classes`). **A stage-3 checkpoint does
not contain its stage 2.** It names it in `args["stage2"]`, and the two are loaded as a pair.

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

**Candidate caches** live in `utils/.takheliped_cache/`, one pickle per stage-2 checkpoint, split and decode. The key
carries the checkpoint's modification time, so a retrained stage 2 never reads a stale cache. They are derived data,
rebuilt on demand, about 2.4 GB per DROW stage 2.

**A release** is no longer `.pth` files (owner, 2026-11-25), since loading a pickle runs code. `export_weights.py`
writes each stage 2 + stage 3 pair as `<name>.stage2.safetensors`, `<name>.stage3.safetensors` and `<name>.json`. The
JSON carries both checkpoints' stored `args`, so the shape keys, the stamped decode and the slot count, plus the
memory's calibration, the dataset, the epochs, the source paths (relative to the repository, so no config names the
machine), the flags its test was read with, its dataset's licence and each file's SHA-256. `load_pair(<name>.json)`
rebuilds both networks with neither pickle nor a dataset. Fold networks are not exported; the recipe regenerates
them. A release (`export_weights.py --all --zip`) collects every seed of every dataset and every sub-row's three
seeds, marks the median-val seed of each group as recommended, and goes into `weights_archive/<release>/` with an
`index.json`, a `MANIFEST.md`, as in section 5.3, and a ZIP beside it. It is not published until each dataset's
licence is checked. The first, `phase4-2026-12-10`, holds 16 pairs in 57 MB; `phase4-2026-12-15` replaces it,
DROW's group there being its five seeds trained with the range paste; `phase4-2026-12-20` replaces that, adding
every sub-row's three seeds, 26 pairs in 101 MB.
