# Rejected ideas — do not re-propose without new evidence

*keywords:* rejected, tried, did not work, negative result, reopen, settled, consensus filter, dtime, wide window, tracker, attention, GRU

Decisions to NOT do something, recorded so they are not rediscovered and re-argued from scratch.
Open questions live in [`../TODO.md`](../TODO.md); this file is for settled ones.

Each entry states what was proposed, what was measured, and what new evidence would be needed to reopen it.

**Reopen conditions reviewed 2026-11-28 against all four datasets** (FROG, DROW, JRDB, Sixth-Sense); each entry below
carries its own dated status line. In short:
- **met, and measured again -- still rejected**: the wider depth-centring channel, the field sized in metres;
- **met in the inverse direction, being screened**: the range-aware merge radius, as a radius that widens *near* the
  robot, where JRDB decodes a near person twice;
- **met on paper, measured 2026-11-29 without training** (`reopen_audit.py`, `memory_diagnosis.py --dataset`): the
  association entries, more candidates, position refinement and the range-split decoder **stay rejected** -- the measured
  margins are 1-2% of people; the parallel decoders' condition **is met on Sixth-Sense** (95.95% floor coverage, a one-run
  check proposed) and world-location persistence's **is met on JRDB** (its robot stands still 56.5% of the test, an
  experiment proposed);
- **met, measured, rejected again**: online adaptation on Sixth-Sense's camera tracker -- labels confined to the
  camera's window hurt the memory even when correct (2026-11-29); the fine temporal convolution's jitter clause is
  half met on Sixth-Sense's fused scan, its AP cost unmeasured;
- **stale premises, rewritten**: the full-scan attention / GRU entry (the memory is itself a recurrence) and the wide
  temporal window (its detector is retired).

## Li2Former retrained here under its published recipe

*keywords: item 159, Li2Former, OfficialLi2FormerDetector, batch 16, 40 epochs, li2former_probe, recompute_activations, free commit, honest skip, 76.4, 48.1*

**Idea.** Train the authors' network (`OfficialLi2FormerDetector`) on DROW, FROG, JRDB and Sixth-Sense under the paper's recipe -- Adam at batch 16 for 40 epochs, `T=5` -- since the one run here (batch 1, 12 epochs, a recipe not theirs) read 48.1% on DROW against their 76.4%.

**What was measured (2026-12-18 and 2026-12-20, `CHANGELOG.md`).**
- Batch 16 with stored activations ran out of one process's ~10.75 GiB of this GPU at its first step.
- With its activations recomputed (`--recompute-activations`), the GPU peak fell to 8.57 GB, under the bar; but two steps took ~55 minutes and the host's free commit fell to 0.01 GB, the GPU driver backing the card's memory with host memory, and the probe stopped itself.
- Again on 2026-12-21, on a host freed of every other job (free commit 16.2 of 22.3 GB at the start, the page file trimmed to 5 GB): two steps in ~55 minutes once more (the first ~14, ROCm's kernel compilation among it, the second ~41), the GPU 0-17% busy throughout, a card peak of 10.16 of 10.75 GB, the page file regrown to 14.3 of its 15 GB, and the probe stopped itself at 0.54 GB of free commit (`results/li2former_probe_drow_b16_freed.json`).
  Freeing the host changed nothing: the cost is the recipe on this card, not what ran beside it.

**Why not (owner, 2026-12-20).** "I would skip, because either way training would take up to 150 hours even if it could be possible on the current host."
Confirmed after the re-probe (owner, 2026-12-21): "training Li2Former on the current setup will take weeks; which is a commitment I'm not ready to take."
Every Li2Former cell is an honest skip, its reason footnoted; DROW's cell carries the authors' 76.4%, JRDB's knee-height sub-row their 81.4%.

**Reopen if** a host with a GPU whose one process holds batch 16 without spilling into host memory, and a calendar with ~150 h of it, or the authors releasing trained weights to score.

## PeTra and ST-Block run here

*keywords: item 195, PeTra, PeTra with cross-entropy, ST-Block, arXiv 2607.21309, third-party re-implementation, leg segmentation, authors' figures*

**Idea.** Fill PeTra's and ST-Block's columns of the comparison by running both here on every dataset, as DROW3, DR-SPAAM, LFE and Li2Former were.

**Why not (owner, 2026-12-19, recalling the earlier decision).** "We try not to re-implement any 3rd-party code (for ST-Block) and also we measure people AP not leg (for PeTra)."
- ST-Block (Arreghini et al., arXiv 2607.21309) released neither code nor weights, so a run here would be this project's implementation from the paper -- the same reason Li2Former's row is filled by its authors' own network or not at all.
  The paper leaves the temporal part's normalisation, the residual's channels and the suppression window unstated.
- PeTra (Guerrero-Higueras et al., 2019) is trained to segment the laser returns on legs, gives no score, and sees only 5.12 m ahead; its person AP exists only through the FROG authors' own unreleased adaptation (contour scores, leg pairing, a 512 x 256 grid).
- Both columns keep their authors' figures; the releases as read on 2026-12-19 are in `CHANGELOG.md`.

**Reopen if** ST-Block's authors release its code, or a PeTra trained and released on people rather than legs appears.
The proposal was made a second time on 2026-12-19 and withdrawn within the hour, which is why this entry exists.

## Online adaptation to a place from the robot's own labels

*keywords: item 165, place_adaptation.py, queue_adaptation.py, static structure, one-sided negatives, oracle labels, static-clean, L2-SP anchor, LoPF*

**Idea.** While deployed, fine-tune stage 2's head, the memory's rescoring head or both, one small step a frame, on
labels the detector gives itself in the current place. Negatives are returns held at one room-frame place for about
10 s while the robot moves at least 0.5 m. Positives are the memory's long, confident tracks. The source is LoPF
(Chen et al., TIM 2022), which retrains its re-identifier every 30 s on self-labelled clusters.

**What was measured (2026-11-26/27, seed 0, JRDB, DROW and FROG; `CHANGELOG.md`).**
- Every self-labelled arm loses: 5.9-12.4 pp on JRDB against the frozen 78.27%; DROW's stage 2 falls from 77.02% to
  34.73% whole; FROG, the control, from 86.60% to 80.24%.
- **The loop itself is correct.** On the test's own annotation the memory gains 3.9 pp and stage 2 2.0 pp under SGD.
- **Adam is not the cause.** Plain SGD loses more on the same labels (-7.5 to -12.7 pp); an L2-SP anchor recovers
  0.7 of 5.9 pp; Adam at 1e-6 holds the frozen figure only because the head moves by 0.01.
- **The labels are.** The static map calls 10.2% of people's beams background, since people stand still; removing
  the annotated people cuts the loss to 1.35 pp, which remains because every label is a negative.
- The track rule finds 2 positives in JRDB's whole test.

**Why rejected (owner, 2026-11-27).** The owner's rule: if the implementation is right and nothing slower holds the
frozen figure, drop it. Both held. The 13 unrun screen arms are not run.

**What would reopen it.** A source of positive labels that needs no detector: a second sensor that sees people, or a
user confirming the followed person. With only negatives every step lowers scores.

**Status 2026-11-28: met on Sixth-Sense, and an experiment is proposed (`TODO.md`).** Sixth-Sense's training labels
come from an RGB-D body tracker on the robot's head camera -- a second sensor that sees people -- and its test
recording carries that tracker's output (`humans_presence_sensor`, `humans_distance_sensor`, 8,335 rows) beside
OptiTrack's. Two cautions: the positives exist only inside the camera's 65 degrees, the region where both detectors read
41-45%, and they come from another detector, so its misses become negatives -- which is why the proposal measures the
tracker against OptiTrack first. Queued 2026-11-28 (`queue_sixth_sense_camera.py`).

**Measured 2026-11-29 -- rejected again, on the window** (`results/sixth_sense_camera_agreement.json`, `results/adaptation/adapt_sixth_sense_*.json`, seed 0, the full circle against OptiTrack). Inside the camera's window the tracker finds 85.4% of OptiTrack's people, and 66.0% of its own are OptiTrack's (OptiTrack marks three people, so some of the rest may be real). Adapting from the frozen 68.32% (61.24% at stage 2), through this script's own live path:

| arm | whole | stage 2 |
| --- | ---: | ---: |
| frozen | 68.32% | 61.24% |
| memory, Adam 1e-4, the camera's labels | 62.87% (-5.45) | -- |
| memory, the annotation cut to the window | 65.30% (-3.02) | -- |
| memory, the annotation over the full circle | 69.19% (+0.87) | -- |
| stage 2, SGD 1e-2, the camera's labels | 68.77% (+0.45) | 56.76% (-4.48) |
| stage 2, the annotation cut to the window | 69.80% (+1.48) | 55.88% (-5.36) |

**The window is the limit, not the tracker.** Correct labels confined to the camera's 65 deg cost the memory 3.0 pp and give stage 2's path at most +1.5 whole while stage 2 alone falls 5.4; the camera's own labels give +0.45, a tie, at -4.5 at stage 2. Even the full-circle annotation lifts the memory by 0.9 pp (JRDB's: 3.9). **Reopen only with labels over the whole scan** -- a 360-degree camera, or a person-tracking second laser -- and then on a dataset where the full oracle gains more than a point.

## An appearance embedding choosing the identity gallery's heir

*keywords: item 166, appearance_embedding.py, AppearanceHead, supervised_contrastive, batch-hard triplet collapse, Gallery appearance_m, min_similarity, IDF1 49.98*

**Idea.** The place-only identity gallery hands a lost identity to the nearest newcomer, and its wrong hand-overs
(swaps) became 43% of the ID switches. A learned look should choose the right heir. The look is a 32-d unit vector
from stage 2's decoder features at each detection, trained on JRDB's training identities.

**What was measured (2026-11-27, seed 0, JRDB; `CHANGELOG.md`).**
- Batch-hard triplet loss collapsed in both its hinge and soft-margin forms: every detection mapped to nearly one
  point. Khosla et al.'s supervised contrastive loss trains: verification AUC 0.823 on val and 0.795 on test, against
  the raw features' 0.732 and 0.707.
- The gallery by place and look, chosen on val, **ties on test**: IDF1 49.98% against the place-only 50.13%. Swaps
  fall from 207 to 155, but the similarity floor refuses some rightful heirs, so churn in view rises from 130 to 152.
  Time on target 29.0% against 28.4%.

**Why rejected (owner, 2026-11-27).** A tie at one seed is not adopted. The gallery stays place-only, and the
embedding's further seeds are not queued.

**What would reopen it.** A measured IDF1 spread over seeds that turns the tie into a gain, or a dataset where swaps,
not churn, dominate the switches. Sixth-Sense's three marked people are too few to show either.

## A receptive field sized in metres in stage 2

*keywords: item 111, --field-m, range-gated kernels, metric field, Bewley et al. CoRL 2020, range-conditioned dilated convolutions, test_metric_field.py*

**Idea.** A field counted in beams is right at one range only: under the per-beam norm DROW's best field shrank in
beams as range grew (104 beams under 2 m, 58 beyond), and even 58 beams span 3.6 m at 7 m against the cutout's 1 m. A
field fixed in metres, `W`, would take each range band's best width at once, and mean the same on FROG's 0.25 deg,
DROW's 0.5 and JRDB's 0.33.

**The published mechanism cannot realise it in this U-Net (2026-11-18).** Bewley et al.'s range-conditioned
convolutions (CoRL 2020) place each tap `j * s` metres from the centre and read it off-grid. Measured by gradient,
with the tests written first:
- with linear interpolation a 1 m field reaches 1.8 / 2.5 / 5.9 m at 1 / 3 / 7 m, as a 0.001 m one does: a coarse
  position is eight beams wide, so any tap off centre takes part of its neighbour, and every layer reaches a whole
  position;
- with the nearest position, past about 1.4 `W` m every tap reads its own position.

**What was built instead: range-gated kernels** (`--field-m W`, the owner's choice). Each layer keeps its beam kernel
and, at each position, runs it whole only while the field already spent, in metres at that range, plus its own reach
stays within `W`; otherwise its centre tap alone. A 1 m field measures 0.98 / 1.06 / 1.47 m at 1 / 3 / 7 m.

**What was measured (one seed each, stage 2; `CHANGELOG.md`).**
- On the per-beam stage 2 of the time: DROW +4.23 pp at 1 m, +1.86 at 2 m, all of it recall; FROG -2.71 / -2.50 pp.
- On the adopted stage 2s it ties: DROW -2.06 pp with the room, +0.47 over the corridor; JRDB -0.44 pp, recall bought
  with 5.6 more false positives a frame.
- CPU: stage 2 13.6 -> 16.6 ms (+22%), since a gated layer runs both its kernel and its centre tap.

**Why rejected (2026-11-20, phase 3).** It ties on both adopted stage 2s and costs 3 ms a frame; the flag stays, off,
with every plug-in (`docs/ARCHITECTURE.md` section 4.1).

**What would reopen it.** A stage 2 whose far-range recall, not its false positives, is the limit, or a gather that
computes only the kept taps and so removes the CPU cost.

**Status 2026-11-28: the first clause is met on JRDB and DROW, and the stored arms do not answer it.** At 5-10 m, at
stage 2's peak-F1 threshold, misses outnumber false positives on both (JRDB's circular stage 2: 1.24 missed against 0.45
false positives a frame; DROW's: 0.125 against 0.077). Read band by band, the stored 1 m arms against their controls:
DROW 15.11 against 15.06% at 5-10 m and 14.08 against 10.64% beyond 10 m (159 people); JRDB 54.19 against 57.61% and
38.13 against 38.16%. No far gain where the far band is short of recall, so it stays rejected. Only the CPU clause is
left open.

## A learned association width

*keywords: item 20, D5, association width, gate_m, SlotRules, S4, 99.2%, flat curve*

**Idea.** Make the Gaussian width that matches a candidate to a slot learned and input-dependent, rather than the fixed
`gate_m` in `SlotRules`. It was the last of the "what could become trainable" list to stay open.

**Why rejected without a run (owner's call, 2026-10-22).** An earlier sweep had already covered the parameter it would learn:
**99.1 / 99.2 / 99.2%** of annotated people have a live slot within 0.5 m at gates of 0.3 / 0.6 / 1.0 m. The association
is not the limit -- it reaches essentially everybody, and the curve is flat across a 3x range -- so a learned width has
**0.8% of people to recover** and no gradient in the measurement to suggest where it would find them. S4 was closed as
"not worth a training run" on this same reading, which this question inherits.

**What would reopen it.** A dataset where association demonstrably fails: more crowding than FROG's 3.06 people per
frame, or a frame rate low enough that a person moves further than the gate between scans (DROW at 12.5 Hz is 3.2x
FROG's period, so DROW and JRDB are where to look).

**Status 2026-11-28: both premises are met, the failure itself is unmeasured.** JRDB's test holds 7.53 people a frame
(52,049 over 6,915 frames), 2.5 times FROG's, and DROW runs at 12.7 Hz. The measurement this entry rests on -- the share
of annotated people with a live slot within 0.5 m at gates of 0.3, 0.6 and 1.0 m -- has been taken on FROG alone. It
needs no training: take it on JRDB and DROW, and reopen only where it falls clearly below FROG's 99%. The same reading
decides Slot Attention's update and the learned association rule below.

**Measured 2026-11-29 -- stays rejected** (`memory_diagnosis.py --slot-rules --slots 64`, `results/slot_rules_*.json`). A live slot within 0.5 m at the adopted gate (0.6 m, 10 s fade): FROG 99.5%, DROW 99.2%, **JRDB 98.1%**; matched, 98.8 / 97.1 / 96.4%. Flat across 0.3-1.0 m gates on all three (JRDB 98.1-98.4% covered), so the gate is not what loses JRDB's last 2%, and a learned width has at most 1.9% of JRDB's people to reach.

## The full voteless LFE head: a Gaussian heatmap with a peak decoder

*keywords: item 44b, LFE head, peaks decoder, heatmap, no vote regression, dropped without an arm, fixed-weight decomposition*

**Idea.** Replace DROW's per-beam vote head with LFE's published parameterisation: a Gaussian heatmap over beams, a
peak decoder in place of `nms-mean`, and no vote regression at all. The vote head is the one piece this project took
deliberately unchanged, so "did you try the published alternative?" is a fair reviewer question.

**Why it was dropped without its own arm (owner, 2026-10-27), and why that is a measurement rather than a shrug.**
Two independent results bound it:

1. **The decoder half was already measured on fixed weights** (`static-detector-diagnosis.md`): our own network read
   through LFE-Peaks' own decoder scores **71.26% against `nms-mean`'s 79.88%**, and **50.3% against 81.6%** at 8-10 m
   at a tight operating point. Of that 8.62 pp gap, **2.84 pp is centre regression a voteless head cannot recover at
   all**.
2. **The objective half was then measured by the soft target's probe**, which is the part a fixed-weight decomposition
   *cannot* bound -- that page says so itself: "the network's +6.15 is a lower bound, since our probability map was
   trained for votes, not for peaks". Trained *for* a Gaussian target, `peaks` improves **+2.81 pp** (72.54% ->
   75.35%) -- and still trails `nms-mean`'s **82.78%** by **7.4 pp**.

So the published head loses by 7.4 pp **on the objective that favours it**, with its single largest deficit
structurally unavailable to it. An arm would spend a stage-2 run plus a stage-3 arm to confirm a conclusion two
existing measurements already reach from opposite directions.

**What would reopen it.** A dataset where candidate *positions* are not the limiting factor, or a deployment that
cannot afford the vote head's decode. Neither describes FROG, where stage 2 already places 98.1-98.5% of people inside
the 0.5 m match radius.

**Status 2026-11-28: not met, and moving the other way.** Positions weigh more on the newer datasets: the candidates
lose 4.2 pp (DROW) and 4.8 pp (JRDB) of AP from a 0.5 m to a 0.3 m match radius, against FROG's 1.1 and Sixth-Sense's
1.6. A head that gives up centre regression would lose most where the data now is.

**What survives.** The soft Gaussian target's half -- `beam_heatmap` and `compute_loss(soft_labels=)` -- is independent of this and
remains a live candidate on its own evidence.

## A learned grid over the room: spatial binding in place of object binding

*keywords: item 22, grid slots, cell_m, spatial binding, occupancy grid, 2x2, room frame, measured not assumed*

**Idea.** Replace object-bound slots with cells of the room. The obvious reviewer question about this architecture --
"why slots rather than an occupancy grid?" -- and the classical robotics answer, never tested here. The global-state ablation had shown
*addressability* matters but never **which kind**, so the paper's central claim was assumed rather than supported.

**Run as sparse "grid slots" (the owner's design), because a dense grid is not the question.** FROG's venue is
120-250 m across, so person-scale cells need ~46,000 of them -- 180x the recall attention's cost -- and 256 room cells
would be ~11 x 17 m against a 0.5 m match radius. Instead: keep the 256 slots, quantise each one's position to a room
cell, never instantiate an empty cell. Capacity, frame, recurrence, recall, head and eviction unchanged, so **one
variable moves** -- an adopted slot's position follows its object, a grid slot's never moves.

**What was measured** (2026-10-27/28, single seeds, all arms on identical candidates at 82.76%):

| arm | memory AP | gain | share |
| --- | ---: | ---: | ---: |
| adopted | 86.12% | +3.88 | 100% |
| cell, room frame | 84.46% | +1.70 | **44%** |
| cell, sensor frame | 83.62% | +0.86 | 22% |
| cell 2 m, room frame *(screen)* | 83.47% | +0.74 | 19% |

**Why rejected: it recovers 44% of the memory's value at the same capacity**, -1.66 pp and outside the 1.32 pp bar.
Coarser cells are worse, so the loss is not a resolution artefact.

**What it bought even though it lost**, and the reason it was worth a day of GPU: the contribution is now a
measurement. The write-up can state that object binding was compared against the spatial alternative at matched
capacity in the same room frame and recovers 2.3x the value -- rather than asserting it.

**Where it lives.** `SlotRules.cell_m` and `--cell-m` on `step3a`; `tests/test_grid_slots.py`; `utils/queue_object_binding.py`.
Off by default and bit-identical when off.

**What would reopen it.** A deployment with no usable odometry, where object binding's dependence on the association's
geometric consistency is a liability -- the sensor-frame row suggests cell binding degrades more gracefully, losing
0.84 pp to the frame where object binding loses 1.31.

## Slot Attention's own update, abandoned on a numerical guard

*keywords: item 42, Slot Attention, Locatello, --iterations, NaN gradients, training guard, abandoned unmeasured*

**Idea.** `docs/RESEARCH.md` credited Slot Attention for the *abstraction* and not the mechanism. The global-state ablation proved the
abstraction load-bearing, and a citable cell was preferred to a re-implemented one, so the published *update* --
iterated competitive attention, softmax over slots, with a GRU state step -- was the conclusion of that logic.

**What happened** (2026-10-25). Implemented as `--iterations N` with 24 tests and a clean two-recording smoke. The arm
trained **19 epochs** and hit the non-finite guard at epoch 20, iteration 79: **finite outputs, finite parameters, NaN
gradients in all 30 parameters**, 11 consecutive times, losses finite throughout. Not divergence.

**Three refuted hypotheses, tested on the failing run's own weights** -- worth keeping so nobody re-derives them: a
degenerate frame (8 probes: no live slot, no valid candidate, zero state, an 80 m bias) has a finite backward; the
`clamp(min=1e-6)` normalisation does **not** amplify gradients (2.1e1 -> 1.7e0 -> 8.4e-1 -> exactly 0 as live slots go
256 -> 3 -> 1 -> 0); and the MLP residual compounded over a full 399-frame chunk leaves the state bounded at 70-80 with
**0 of 30** gradients non-finite, because minGRU's gate is a convex combination.

**Why rejected: a grounded guess from partial results -- not "it crashed, so we dropped it".** The distinction
matters for how the write-up should read. The crash is what *stopped* the arm; what *ended* it was where its curve
sat. At epoch 18 its validation gain was **+2.22 pp** against the simplified baseline's **~+2.70 pp** at the
comparable point, and that baseline finished at +5.09 -- so the arm was running **second to its own control, measured
the same way**, with no sign of the sudden gain the run-everything-once rule exists to catch. Against that, resuming
meant finding a NaN whose cause three hypotheses had failed to explain, then a fresh ~10.5 h arm.

**The evidence is real but weak in a specific way, and the write-up should say so.** A validation curve at epoch 18 of
~50 predicts poorly in absolute terms -- `dim 64` went +4.15 at epoch 20 to +4.96 at 52 -- so the decision rests on
*relative position against a control*, which is the strongest claim a partial curve supports. This is the one arm
where a reviewer could fairly ask for the full run, and the answer is that it was deprioritised on interim evidence,
not that it was unmeasurable.

**Where it lives.** `--iterations N` on `step3a`; `_SlotAttention` in
`library/takheliped/detectors/takheliped.py`; `tests/test_slot_attention.py`. Off by default and bit-identical when
off. The failing state is kept at `checkpoints_three_horizon/a70_slot_attention_s0/step3a_nan.pth`.

**What would reopen it.** A dataset where the hand-coded association actually fails -- S4 put its headroom at ~0.8% of
people on FROG, which is part of why the arm was not worth a second night. DROW at 12.5 Hz, where a person moves 3.2x
further between scans, is the place to look.

**Status 2026-11-28**: waits on the same slot-coverage reading on JRDB and DROW as the learned association width above.

**Measured 2026-11-29 -- stays rejected**: the association reaches 98.1-99.5% of people on every dataset at every gate (the learned association width, above), so the hand-coded rule does not fail where Slot Attention was to repair it.

## Position refinement: slots regressing a correction to the candidate's position

*keywords: item 46, O3, position refinement, --refine, candidate_xy, matched_person_xy, recall at matched FP, coverage*

**Idea.** The only mechanism on the architecture list that moves a detection rather than rescoring it. The coverage audit gave it
the reason it had lacked for a year: at its own operating point the memory recovers 203 person-observations and loses
2,990, so its entire +3.9 pp of AP is ranking, and a position correction was the one way carried state might become
coverage.

**What was measured** (2026-10-25, one seed, against `a66_mingru_s0`): AP **86.24% against 86.40%**, -0.16 pp inside
the 1.32 pp bar. Raw recall rose to **86.38%** from 84.33% -- but only by moving the operating point, FP 1.065 against
0.911. **At matched false positives recall is 95.45% against 95.84%**, i.e. slightly worse. The coverage question the
audit posed is answered negatively.

**Why rejected: it changes the operating point, not the coverage.** And it cost nothing to find out -- ~605 s per 10 s
epoch against the control's ~700, because its Hungarian runs once per frame over a `[P, G]` of about 64x3.

**Where it lives.** `--refine` and `--refine-weight` on `step3a`; `MemoryOutput.candidate_xy` (equal to the input
positions when the head is absent, so the evaluation path never branches on a flag); `matched_person_xy` and
`refinement_loss` in `utils/train_takheliped.py`. Off by default and bit-identical when off.

**What would reopen it.** A dataset where candidate *positions* are the limiting error rather than candidate *scores*.
FROG's stage 2 already places 98.1-98.5% of people inside the 0.5 m match radius, so there is almost no
position error for a correction to remove; DROW at 12.5 Hz, where a person moves 3.2x further between scans, is where
to look.

**Status 2026-11-28: partly met on DROW and JRDB.** Their candidates lose 4.2 and 4.8 pp of AP from a 0.5 m to a 0.3 m
match radius, against FROG's 1.1, so position error weighs about four times as much there. That is a cost at 0.3 m; what
would reopen a correction scored at 0.5 m is a share of people whose nearest candidate sits just outside 0.5 m (0.5-0.8
m) with none inside. That share is unmeasured and needs no training.

**Measured 2026-11-29 -- stays rejected** (`reopen_audit.py`): people with no candidate within 0.5 m but one within 0.8 m are 0.10% on FROG, 0.51% on DROW, 0.47% on JRDB and 0.91% on Sixth-Sense. DROW's and JRDB's position cost lives between 0.3 and 0.5 m, where a 0.5 m score does not see it.

## Hungarian association, and four stage-2 shape knobs

*keywords: item 43, item 45, hungarian, linear_sum_assignment, mutual nearest-neighbour, kernel_size, expansion, blocks, bottleneck_blocks, batch 1*

**Hungarian association.** The standard primitive against the adopted mutual-nearest-neighbour rule, over the
gated sub-problem per stream. **86.08% against the control's 86.40%**, -0.32 pp inside the 1.32 pp bar, and **+0.08 ms**
on a 19.46 ms CPU total, inside the noise its identical `stage2` control phase measures. It differs only in operating
point: recall **88.94%** against 84.33%, at FP 1.330 against 0.911, because a globally optimal assignment keeps more
slots matched.

**Why it is dropped:** it changes nothing, not because it is expensive. **This project predicted it would cost on the
CPU and was wrong** -- 4.3x per training epoch on 1 s chunks does not transfer to batch-1 inference
(`interpreting-evaluation.md`). Training total was 1.4x (13.99 h against 10.06, 58 epochs against 64), and the arm
survived two OOMs on `--resume`.

**four shape knobs** -- all already `CalibrationNetwork` arguments, chosen once and never varied. Averaged
weights through `nms-mean`, control mean 82.19 (range 82.08-82.28): `expansion2` **82.27**, `kernel11` **82.15**,
`kernel5` **82.11**, `deeper` **81.87**. All inside or at the range. **Depth is flat just as the sweep found width flat**,
and halving ConvNeXt's inverted bottleneck changes nothing.

**Not run from the same item, deliberately:** `--neighbours` changes `N_BEAM_FEATURES` and the stem's input width, and
`--top-p` is a candidate-cache key whose rebuild costs more than the arm.

**Where they live.** `--association hungarian` in `SlotRules` with `_assign` in the detector; `--kernel-size`,
`--expansion`, `--blocks`, `--bottleneck-blocks` on `step2`, all four in `network_shape`. Off by default.

**Reopen Hungarian if** the slot-coverage reading on JRDB's crowds (the learned association width, above) shows the
mutual-nearest rule leaving people unmatched: a global assignment differs from it most where people stand close.

*Measured 2026-11-29*: JRDB matches 96.4% of people at the adopted gate, flat across gates, and only 4.6% of its people have a neighbour within 0.6 m (`reopen_audit.py`) -- too few close pairs for a global assignment to differ from mutual-nearest.

## Ablating stage 2's whole-scan aggregator, and dropping stage 3's curriculum

*keywords: item 40, item 41, --no-aggregator, whole-scan max, --chunk-s 10, curriculum, averaged weights, best checkpoint, 1.40 pp*

Both were **flat**, and both are kept in the tree because each would simplify the architecture at no measured cost if
the owner wants it.

**the whole-scan max aggregator.** `--no-aggregator` drops `x.amax(dim=-1).expand_as(x)` from the bottleneck's
concatenation, halving `aggregate`'s input width and saving 16,384 parameters. On the averaged weights through
`nms-mean`: **82.24% against the control's 82.19% mean and 82.08-82.28 range**, with the highest recall of the four
(94.7%). Nothing lost.

**And the trap it set.** Its best *single* checkpoint scored 80.84%, which is -1.12 pp and reads as a real effect.
Weight averaging gained this arm **+1.40 pp** where the controls gain +0.1 to +0.4, so the two readings disagree by more
than a point and only the averaged one describes what stage 3 loads. **Score stage-2 arms on averaged weights**; the
best-checkpoint column in `step2_results.json` is not a substitute and can invert the verdict.

**What it leaves open.** The attribution ladder put about half the lead over LFE-Peaks in the output head; items 19a, 19b and 40 have now
found the block interchangeable, the widths flat and the aggregator free. The other half of stage 2's lead has **no
identified owner**, and the aggregator was then described as a defining feature in the write-up; it was later removed on a tie (`../docs/RESEARCH.md` section 5.3).

**the 1 s curriculum stage.** `--chunk-s 10` alone: **85.97% against the control's 86.40%**, -0.43 pp inside
the 1.32 pp bar, reached in **7.66 h against 10.06** and 38 epochs against 64. The operating point moved (FP 0.678
against 0.911, recall 79.3% against 84.3%) for the same integrated AP, so the two are not interchangeable at a fixed
threshold.

**Where they live.** `--no-aggregator` on `step2` with an `aggregator` key in `network_shape`; `--chunk-s 10` needs no
code at all. Both off by default and bit-identical when off.

## Sensor-frame vote targets in stage 2's head

*keywords: item 18, --vote-frame sensor, swap_vote_frame, make_targets frame, a67_sensor, beam-relative offsets, across along*

**Idea.** DROW's head, which this project inherited, regresses the offset to a person's centre in **each beam's own
rotated frame** -- `(across, along)`, measured from that beam's endpoint. One person is therefore a different target for
every bearing that sees it. The arm gives every beam the sensor's **one shared Cartesian frame** instead, so a person is
one target. The ladder put about half this project's lead over LFE-Peaks in the output head, which is what made the head worth
probing.

**What was measured** (2026-10-21, three seeds, averaged weights, adopted `nms-mean` decoder): **81.42% mean against the
control's 82.19%, -0.77 pp, with every arm seed below every control seed** -- 81.32-81.48 against 82.08-82.28, the two
ranges not touching. The only separated result of the three arms run that day.

**Why rejected: the beam frame is the better target, and readably so.** The head's input is a per-beam feature stack, so a
beam-relative target asks each output for a quantity its receptive field is already centred on; a shared Cartesian target
asks every beam for the same global coordinate and turns the bearing into something the network must carry internally.

**Where it lives, to restore it.** Kept in the tree, off by default and bit-identical when off: `--vote-frame sensor` on
`step2`, `swap_vote_frame` in `library/takheliped/utils/drow_utils.py` (a pure rotation, its own inverse),
`make_targets(frame=...)` in `utils/train.py`, and `beam_frame_votes` in `utils/train_takheliped.py`, which rotates the
head's output back at the decoders' door so no decoder knows which arm produced it.

## A plain residual block, and doubling stage 2's widths

*keywords: item 19, --block residual, ResidualBlock, ConvNeXtBlock, --channels 64 128 256, a67_residual, a67_wide, capacity plateau*

**Idea.** Two untested parts of stage 2: whether the **ConvNeXt block** is the reason it works (depthwise large kernel,
inverted bottleneck) or whether a plain residual block of two full convolutions would do (He et al., CVPR 2016); and
whether **more capacity** helps, since the width arm had only ever priced shrinking.

**What was measured** (2026-10-21, three seeds each, averaged weights, `nms-mean`): the residual block **82.02% against
82.19%**, -0.17 pp with overlapping ranges; the doubled widths **82.25%**, +0.06 pp for roughly **three times the
parameters**.

**Why rejected: the plateau is flat in both directions.** Shrinking to LFE's widths cost 1.4 pp and widening
gains nothing, so the adopted 32/64/128 sits at the top of a flat region and **capacity is not where this detector's score
lives**. The block is interchangeable, so ConvNeXt is kept for being no worse and already trained, not for being
necessary -- which is what a write-up should say about it.

**Where it lives, to restore it.** `--block residual` (`ResidualBlock`, `BLOCKS` in
`library/takheliped/detectors/takheliped.py`) and `--channels 64 128 256`, which needed no new code. Both are recorded in
`network_shape`, so a checkpoint rebuilds into the network it was trained as.

## Stage 2's coarse temporal convolution

*keywords: A60, coarse convolution, CausalTemporalConv, coarse_lags, --coarse-lags, align_sectors, TemporalCache, CalibrationState, calibration horizon, e76aa94, restore*

**Idea.** From the design proposal (`docs/RESEARCH.md` section 5.3): a causal space-time convolution at stage 2's bottleneck, five taps eight frames apart (~0.8 s at FROG's 40 Hz), each past frame's sectors re-aligned by odometry, so the detector sees a walking person's motion before the object memory has met them.

**What was measured.** At stage 2 alone it tied or lost: 77.92% (old controls) or 76.65% (fresh) against the no-temporal 77.23%, and on the adopted recipe 81.09% against 81.93%. **End to end** (2026-10-08, E13's stage 3 on each, three seeds, FROG test): **85.01% against 85.87%** AP, -0.86 at AP@0.3, and on people in their first second in view -- the only place a memory cannot help -- **+0.59 pp** against a +2 pp bar written before the runs (`utils/coarse_e2e.py`, `checkpoints_three_horizon/a60/a60.json`). The memory added less on top of a coarse stage 2 (+2.4 to +3.0) than on top of a no-temporal one (+3.3 to +4.1). It cost +201,216 parameters (+20.6%), ~3.3x the training time per epoch, a ~1.8 MB streaming cache, and odometry inside stage 2.

**Why rejected (owner's call, 2026-10-08): the object memory gets more out of the same sub-second span** -- emptied every 0.5 s it already adds +1.75 pp -- and the convolution earns nothing anywhere it was measured.

**Where it lives, to restore it.** Commit **e76aa94**, `library/takheliped/detectors/takheliped.py`: `align_sectors`, `TemporalCache`, `CausalTemporalConv`, `CalibrationState`, `POSE_CHANNELS`, and `CalibrationNetwork`'s `coarse_lags`, `poses` and `step`; `utils/train_takheliped.py`: `clip_length`, `clip_frames`, `clip_batch`, `mirror_clips` (which also mirrored poses), `network_candidates`' poses, `JointState.calibration`, `detach_joint`'s cache copy, and `step2 --coarse-lags/--clip-frames`. One line restores either file: `git show e76aa94:<path> > <path>`. Checkpoints that need it: `default_s*`, `confirm_nofine_s*`, `step2_no_fine`, `step2_control`, `exclude_limit_s*`, `a60_default_c1_s*`.

**Reopen if** a dataset or sensor makes the memory's first second matter more -- a lower frame rate, where 0.8 s is a few scans, or a scene where people mostly appear briefly -- and measure it end to end again, not at stage 2.

**Status 2026-11-14: the frame-rate half of that clause is met on DROW, and the diagnosis since then argues the
other way.** DROW runs at 12.7 Hz, so the same five taps eight frames apart span **2.52 s** rather than 0.8 s,
which lands where 63-71% of DROW people have moved a body width; DROW people are 8-10 pp more mobile than FROG's
at every horizon; and the convolution puts motion inside stage 2, where the memory can only rescore
candidates it is handed -- and on DROW the candidates are the binding term. **One argument made for it on
2026-11-14 and withdrawn the same day**: that the memory is cold at each annotation burst, which it is not. Stage
3's test pass runs whole recordings with zero warm-up frames, stepping the memory over every raw frame from frame
0, and stage 2 emits candidates on unannotated frames too, so the memory is warm at essentially every scored frame
and a 1.6-2.5 s convolution window sits strictly inside what it already integrates -- which is the reason this
entry gives for rejecting it in the first place, holding *more* cleanly on DROW than on FROG. The 24 s gap stops
gradients crossing it, a limit on learning long-horizon behaviour, not a cold start at inference. Against that,
DROW's stage-2
deficit was traced to *generalisation* rather than to capacity or to missing temporal context: train / test 2.16
against the cutout's 1.05, from a whole-scan normalisation and a field reaching training-scene context. This
convolution adds 20.6% more parameters and more odometry-aligned views of the same training rooms, which pushes
the same way, and its FROG effect end to end was -0.86 pp against DROW's 2-3 pp seed spread. So it is **queued
behind DROW label densification rather than reopened**, and if it runs it runs on the per-beam norm at kernel 5
and end to end, never at stage 2 alone.

**Run on DROW 2026-11-24, and rejected there too** (`CHANGELOG.md`). It was restored as an option
(`CalibrationNetwork(temporal_lags=...)`, `step2 --temporal-span-s`, off by default) and screened on DROW's
combined stage 2 (the transplant, beam roll and the densified bursts) at 2.5 s, in fold. Stage 2 rose from 60.64%
to 63.34%, but the memory's lift fell from +14.4 to +9.9 pp, and the whole detector read 74.44% against 75.06%
without time. That is FROG's pattern, at the frame rate this entry's reopen clause named. The memory already
integrates the window the convolution reads, so the withdrawn cold-memory argument was right to be withdrawn.
Cost was not the reason: streamed through its cache, the convolution adds ~0.6 ms of stage 2 on the CPU.
**Reopen only for a detector without a memory**, where stage 2's candidates are the output and the +2.7 pp
would count.

## A second, wider depth-centring channel in stage 2

*keywords: A59, F3, median_windows_deg, --median-windows-deg, MEDIAN_WINDOW_DEG, range minus median, blind spot, 33 deg*

**Idea.** `beam_features`' `r - median` channel uses an 11 deg window, sized for a person at 4 m; nearer people fill it, so a person's own beams read ~0 for 98% of people at 0-1 m and 41% at 1-2 m. Add a second channel over 33 deg, where the signal survives.

**What was measured** (2026-10-05, three seeds on the no-temporal stage 2, FROG test every 5th annotated frame): AP 80.23% through `nms-mean` against the control's 79.75% (+0.48), 77.43 against 77.10 through the vote grid; 1-4 m recall +0.6 pp, against a predicted +1 to +3.

**Why rejected (owner's call, 2026-10-06): the blind spot is real in the input and costs almost nothing in the output.** The 1-4 m deficit it was meant to fix turned out to be the vote-grid decoder's, and once the decoder is right the network finds near people from the neighbour offsets and the 3-tap context alone.

**Reopen if** a dataset puts most people within 2 m of the sensor (a service robot in a corridor), where the blind spot covers the bulk of the data rather than 14% of it.

**Reopened 2026-11-27 (owner).** DROW meets the condition: 51-53% of its people are under 2 m.
On JRDB TAKHeLiPeD trails the cutout by 4.8 pp under 1.5 m.
Rebuilt as `--extra-median-deg`, with 33 deg and the ladder 33, 66 and 132 deg as one-seed stage-2 arms on DROW and JRDB, read band by band of range.

**Rejected again 2026-11-28, on the condition it was waiting for.** Stage 2 alone, AP at 0.5 m, whole and 0-1 m:
DROW 60.64 / 65.90 control, 59.39 / 53.73 at 33 deg, 60.97 / 63.57 with the ladder; JRDB 71.81 / 58.81 control,
72.02 / 57.91 at 33 deg, 68.88 / 52.31 with the ladder (an early-stopped run). The near band does not improve on either
dataset, DROW's falls, and JRDB's near false positives -- the band's actual deficit -- do not fall.
**Reopen only if** a decode-side fix for the near over-report lands and a near deficit of misses, not false positives,
is left behind it: that is the failure an input channel can reach.

## Drawing near-range scans more often in stage-2 training

*keywords: --near-oversample, --near-m, near_weights, epoch_order, near4, data starvation*

**Idea.** JRDB's train split holds 2.1% of its people under 1.5 m, so the near band may be starved of examples; draw
scans with a near person four times as often (`--near-oversample 4 --near-m 1.5`).

**What was measured** (2026-11-28, one seed, JRDB circular stage 2): AP 71.02% against 71.81% whole; +0.5 / +1.2 pp at
0-1 / 1-1.5 m, -1.2 to -2.5 pp from 1.5 to 10 m, -5.9 pp beyond 10 m; near false positives unchanged.

**Why rejected**: a marginal near gain bought with a whole-scan loss, and the near deficit is an over-report that more
examples do not remove. **Reopen if** a dataset's near band is short of examples *and* its near deficit is misses.

## A merge radius on the object memory's output

*keywords: A58, merge radius, NMS, double report, duplicate detection, coasting slot beside a candidate, merge_detections, oracle bound*

**Idea.** The memory puts a second detection within 0.5 m of 12-15% of people at matched false positives (E13; the candidates
1.7%), and stage 3 has no merge step, while the merge radius is the best-priced precision lever measured here. Merge its output
as the LFE detectors merge theirs.

**What was measured** (2026-10-05, `tracking_baselines.py merge`, the saved baseline frames; radius chosen per output on val from
none / 0.10-0.60 m, test every 5th annotated frame scored once):

| output | val chooses | test AP, none -> chosen | at 0.30 m | at 0.50 m | oracle: every redundant detection removed |
| --- | --- | --- | --- | --- | --- |
| candidates | 0.50 | 77.66 -> 77.60 | 77.66 | 77.60 | 78.04 (+0.38) |
| E14 ByteTrack + CBMOT | none | 80.96 | 80.51 | 79.31 | 81.48 (+0.52) |
| E13, 3 seeds | 0.10-0.15 | -0.04 to -0.05 | -0.56 to -0.63 | -2.3 | +0.43 to +0.55 |
| B0 (3) / E10 (2) | none | unchanged | -0.5 to -0.6 | -1.7 to -2.2 | -- |

**Why rejected: the double reports are a second person's distance away, and they sit low in the ranking.** The two detections
are a median **0.32 m** apart, about two people side by side, so any radius that removes them removes close neighbours too: past
0.15-0.20 m AP falls monotonically for E14 and every memory arm. 85-87% of E13's double reports are a candidate with a coasting
slot beside it (77% for E14's coasted tracks), and they appear at E13's matched-FP threshold (0.14-0.17), low in the ranking. Even an oracle that
removes every detection matching nobody within 0.5 m of a person, knowing the labels, buys only +0.4-0.55 pp, and E14 almost as
much, so E13's margin over it does not move (+2.90 / +3.16 / +2.51 with both merged at their val radii, against +2.95 / +3.20 /
+2.56 unmerged).

**What would reopen it.** An operating point well above the matched-FP threshold (a deployment threshold of 0.5+ where the
doubles may rank higher), or a training change that makes the coasting slot beside a matched person a confident one. The bound
for a fix inside the model, which would stop a slot coasting beside its own person, is the oracle's +0.26-0.41 pp on slots
alone (`checkpoints_three_horizon/a56/merge_oracle.json`).

**Status 2026-11-28: a near-range variant is the follow-up in waiting.** On JRDB the whole detector reports 0.095 false
positives a frame beside a person at 0-1 m, at its peak-F1 threshold. The merge being screened now acts in stage 2's
decode; if the whole detector's near duplicates survive it, they are the memory's own, and a merge on its output inside
the near band alone -- where a second person is rarely 0.32 m away -- is the next arm.

## A hand-coded rescoring rule in place of the memory's learned head

*keywords: A56, E14, E15, CBMOT, ByteTrack, rule scorer, track confidence, score update, value as score, saturation, decay*

**Idea.** Rescoring before the threshold is the memory's mechanism; a tracker's own confidence rule might do it with no learning.

**What was measured** (FROG test, the same candidates, every setting tuned on val; `experiments/2026-09-tracking-claims.md`):

| rule | test AP | vs candidates (77.66) |
| --- | --- | --- |
| the memory's value rule used directly as the score (E15) | 69.51 | -8.14 |
| ByteTrack + CBMOT confidence, untuned (no decay), on LFE | collapses: LFE-Peaks 65 -> ~51, LFE-PPN 70 -> ~37 | -- |
| ByteTrack + CBMOT, tuned, with a 0.1/s confidence decay (E14) | 80.96 | +3.30 |
| the learned memory (E13) | 83.86 | +6.20 |

**Why it is not the design.** A rule does recover half the gain -- but only with a decay, because without one a persistent phantom
accumulates confidence exactly as a person does and the ranking collapses; and the value rule, below `gain = 1`, demotes a
confident detection to a young slot's value. The learned state's remaining +2.90 pp sits where a rule has nothing to go on:
occluded people and new trajectories.

**What would reopen it.** A platform where a deployed rule must replace a learned head (no GPU, no training data); then E14's tuned
configuration is the starting point, not the value rule.

## Four slot-memory ideas closed by measurement

*keywords: A51, slots, stage 3, S3, S4, T3, D2, more candidates, learned association, slot statistics, accumulated value, capacity*

All four were in the plan, all four were closed without a training run each, and the measurements are in
[`slot-design-evidence.md`](slot-design-evidence.md).

**More candidates per frame, to fill the unused slot capacity (S3).** *Closed 2026-09-22.* The memory uses a median of **24 slots
of 256**, and a live slot already sits on **95.5%** of the people stage 3 fails to report, with a median value of 0.986. Spare
capacity is not what is missing, so feeding more candidates fills a shortage that does not exist. **Reopen if** a dataset appears
where the memory never learns about a meaningful share of people -- on FROG that is 4.5% of the misses and 0.7% of all people.
*Status 2026-11-28*: unmeasured on DROW, JRDB and Sixth-Sense; the slot-coverage reading the association entries need
answers it too.

*Measured 2026-11-29*: of the people the memory misses, a live slot holds 95.4% on FROG, 95.7% on DROW and **84.6% on JRDB** -- 1.9% of JRDB's people never reach a slot. JRDB's replay fills all 64 slots (median and 99th percentile 64), but 256 slots read 77.57% against 77.32% at 64 (2026-11-24), so capacity is not the limit. Stays closed.

**A learned association rule (S4).** *Closed 2026-09-21.* A rule-only sweep over 3 association gates (0.3-1.0 m) x 3 fade times
(2-30 s) moved coverage by 0.2 pp: **96.9-97.0%** of annotated people have a slot that matched a candidate, at every setting. There
is nothing left for a learned association to recover, and the discrete spawn and eviction decisions have no gradient anyway.
**Reopen if** a dataset or a denser scene pushes the matched share meaningfully below 97%.
*Status 2026-11-28*: JRDB is that denser scene, at 7.53 people a frame; the matched share there is unmeasured.

*Measured 2026-11-29*: JRDB matches 95.3-96.9% across the nine gate and fade settings (96.4% adopted), DROW 95.5-97.2%: just under 97%, but flat -- no setting the rule could learn moves it. Stays closed.

**Normalising the slot statistics fed to the learned update (T3).** *Demoted 2026-09-20.* The input that most needed clamping was
slot speed, which read a median of 3.97 m/s while people walked at 0.56. That was the time step, not the scaling: with the running
`dt` the same statistic reads 0.58 m/s. **Reopen if** an arm shows the remaining statistics (age, time since match) saturating.

**Accumulated value as the rule that holds a slot (D2).** *Not rejected -- unsupported.* The ablation that replaces it with the
latest candidate score **scored 83.94% against B0's 83.34% mean**, so it does not lose. The design argues accumulated value keeps a
briefly hidden person's slot; on FROG the learned slot state appears to cover that already. One seed, so this is "claim it and you
will be asked for evidence you do not have", not "it is wrong".

## A per-beam fine temporal convolution (the "calibration" denoiser) in the three-horizon detector

*keywords: A50, fine convolution, fine_lags, --fine-lags, align_beams, calibration horizon, denoising, jitter, 3 taps, 5 taps, 7 taps, tested hypothesis, not required*

**Status: a tested hypothesis that turned out not to be needed. Removed from the architecture 2026-09-17, owner's call.**

**What was proposed.** In the design proposal (`docs/RESEARCH.md` section 5.3): a causal convolution over the last few frames of each beam, re-aligned by odometry, so that repeated scans of one surface average into a clean local shape before the U-Net sees them.

**What was measured.**

- On FROG `official` test (wp-AUC), no fine convolution scored 78.03 / 77.89 / 76.60 at three seeds (mean 77.51) and five taps 78.56 / 77.32 / 76.63 (mean 77.50): a tie. It costs 9.27 against 6.54 ms per frame.
- The 3-tap control (76.62), 7 taps (77.14) and the `0 2 4` skip (77.61) are single runs, all inside the ~0.9 pp per-run spread, so they rank nothing.
- A median denoiser in its place erased legs (next entry).
- The mechanism had nothing to work on. The anomaly checker (`memory/noise-structure.md`) puts consecutive-frame jitter at 9-20 mm under 10 m on FROG and at the 1 cm rounding on DROW, within the sensors' rated accuracy and far below the 0.5 m match radius. Single-frame spikes are rare on FROG and are leg motion on DROW.

**What replaced it.** One normalisation rule (`sanitize_ranges`): a reading that is non-finite, non-positive or at or beyond `--max-range-m` reads as that limit.

**What would reopen it.** A dataset whose checker report shows jitter comparable to the match radius, or spikes that are not motion, with a model trained on it that loses AP to that noise.

**Status 2026-11-28: not met where checked.** JRDB's raw scans read clean (2026-11-27) and DROW's jitter is its 1 cm rounding; Sixth-Sense's fused two-laser scan is the one dataset the checker had not read; it reads it now (`--dataset sixth-sense`), queued 2026-11-28.

**Run 2026-11-29 -- the AP cost is real on Sixth-Sense, and the one-sided rule repairs it.** The adopted detector scored on its fused scan through the one-sided median of the file's newest three (already in the current pose) reads **71.13% against 67.94%** whole (+3.19 pp), stage 2 62.96 against 60.91% (+2.05); by band, 1-3 m +3.9, 3-10 m flat, 0-1 m -1.0 (`results/{raw,one_sided}_sixth_sense_*.json`). No knob was set on test -- the rule has none -- but using it was. Proposed as a drop-in keyed to the measured condition, a fused scan that flickers and ships its own pose-aligned history: read on val, then trained with in phase 4's Sixth-Sense run (`TODO.md`). The temporal convolution itself stays rejected: a parameter-free rule took the gain first.

**Read on val 2026-11-29 -- val disagrees**: on Sixth-Sense's crop the one-sided scan reads 85.95% whole against 86.97% raw (stage 2 81.88 / 82.75). The crop is the camera's view, under the front laser; the circle's gain may sit where the scan flickers, which is unmeasured. Not adopted as it stands; keying it to a reading's own measured flicker is the one form the owner's rule would accept.

**The circumstance tested 2026-11-29 -- not found** (`sixth_sense_flicker.py`, `results/sixth_sense_flicker.json`). Sixth-Sense's flicker is uniform round the circle, 11.5-13.3% of consecutive readings past 0.5 m on every 30-degree sector, so it is not the rear laser's and a gate at 6% passes all 360 rays. The one-sided gain by sector runs from -1.7 to +3.9 pp and does not follow the sector's flicker (rank correlation 0.25, p 0.43). With val against it and no measured property predicting where it helps, there is no "in these circumstances" to key it to; the rule stays in the code, off.

**Measured 2026-11-29 -- half met on Sixth-Sense** (`results/scan_anomalies_*.json`). The share of consecutive-frame readings that move by more than the 0.5 m match radius, 2-5 / 5-10 m: FROG 2.0 / 3.6%, DROW 4.4 / 5.3%, JRDB 3.4 / 5.9%, **Sixth-Sense 11.7 / 14.5%** (p90 668 mm and the 1 m cap); spikes 0.0105 per valid triple against 0.0023-0.0063. The fused scan -- two lasers' nearest returns binned per degree at 10 Hz -- flickers, and medians stay at 4-31 mm. Whether that costs AP is the clause still unmeasured; a test-time check of the one-sided rule the median denoiser's entry left untested is proposed (`TODO.md`).

## Excluding beams at the range limit from stage 2's training loss: a tie, not needed

*keywords: A50, --limit-beams-in-loss, training_beams, calibration_loss, limit beams, missing returns, loss mask, open space negatives*

**What was proposed.** At decoding, beams at the range limit cast no vote, which gained +0.34 pp on all six checkpoints. So leave them out of training too.

**What was measured.** Three seeds, default architecture, FROG `official` test, default decoding: 77.68 / 76.72 / 76.58 (mean 76.99). Against old controls (78.40 / 78.28 / 77.09) it first looked like −0.93 pp. Controls retrained on the same code scored 78.19 / 76.64 / 75.13 (mean 76.65): **a tie, +0.34, inside the ~1 pp per-run spread.**

**Reading.** No benefit, so not worth an option: the flag was removed 2026-09-17. Since seeds do not reproduce runs here, the first "lower on every seed" reading was noise.

**What would reopen it.** A dataset where limit beams are rare enough that the class balance is not affected, or a variant that keeps them as negatives for classification and drops only their vote loss.

**Status 2026-11-29: not met anywhere** (`results/scan_anomalies_*.json`): readings at the range limit are 9.5% of FROG's and of Sixth-Sense's, 12.0% of DROW's and 35.7% of JRDB's -- nowhere rare, and JRDB the opposite of rare.

## Median-based temporal denoising of range scans, replacing the fine convolution

*keywords: A50, denoise_ranges, --fine-denoise, project_ranges, most recent non-outlier, median outlier rejection, fine convolution, temporal denoising, thin moving objects, legs*

**Idea.**
The fine temporal convolution's job is denoising ("repeated scans of one surface average into a clean shape"), and the phase-2 ablations showed it failing at that. So replace it with a parameter-free rule: per beam, over the last five frames aligned to the current pose, reject readings far from the window median and keep the most recent one that is not an outlier. No parameters, and no shortcut for the optimiser to fit.

**What was tried.** `--fine-lags 0 --fine-denoise 0.3`: window `0 1 2 3 4`, tolerance 0.3 m, one step-2 run on `official`, seed 0. It was measured against no-fine, which is the identical network without the denoiser.

| arm | wp-AUC | shuffled history |
| --- | --- | --- |
| no-fine | 78.03% | 77.38% |
| **median denoiser** | **68.87%** | **43.84%** |

**Why rejected.**
It erases people. On real test frames the rule replaces **10.32% of readings near annotated people against 3.45% elsewhere, 3.0x**. A leg crossing a beam is present in only a few of the five frames, so the window median is background, and the leg reads as an outlier and is discarded.

Loosening the tolerance makes it *worse*: the ratio is 3.5x at 1.0 m. The erasures are large near-to-far jumps at object edges, so no tolerance separates them from noise.

It is the rule, not the implementation. Projection was checked on the same frames and leaves consecutive-frame disagreement unchanged (1.30 cm raw, 1.35 cm projected, with 1.24 cm of robot motion per frame).

**What would reopen it.**
A rule that cannot erase a near return: **never replace a reading nearer than the window median**. Real objects read near, while spikes and dropouts read far, so a one-sided rule should keep legs and still repair dropouts. That variant is untested. The denoiser code was removed 2026-09-17, so reopening means rebuilding it. One point to keep: the past scans must be *re-measured* from the current pose, not carried unchanged, which `align_beams` does and is why a dedicated `project_ranges` was needed.

**Tested 2026-11-29 on Sixth-Sense, at test time, and it gains.** Sixth-Sense's files store each row's newest scans already moved into the current pose, so the one-sided rule needed no re-projection (`sixth_sense_dataset.one_sided`, the `sixth-sense-circle-one-sided` view): +3.19 pp end to end, 71.13 against 67.94%, on the one dataset whose scan flickers (the fine temporal convolution's entry has the numbers). On FROG, DROW and JRDB it would need `project_ranges` rebuilt, and their scans do not flicker; the proposal is Sixth-Sense's alone (`TODO.md`).

**What this does not reject.** Temporal denoising as such, or the reading that the fine horizon's job is denoising. What is rejected is *symmetric* median outlier rejection on a detector whose targets are thin and moving.

## World-location persistence as the false-positive filter (role C)

*keywords: A41, A44, A45, role C, persistence map, background subtraction, occupancy grid, world-indexed, observation span, mobile robot*

**Idea.**
Phantoms are furniture: static, long-lived, and fixed in the world while the robot drives past. People are not. So accumulate evidence per **world location** over tens of seconds and suppress detections standing where something has persisted. The oracle appeared to price this very highly -- **89.7%** of LFE-Peaks' phantom detections and 93.9% of LFE-PPN's are removable at a 30 s horizon.

**What was tried.** Three mechanisms, all built, all measured on populated frames with the recall cost visible:

| mechanism | best FP per FN |
| --- | --- |
| detection-frequency per cell, exponentially forgetting | 0.57 |
| background model from raw scan returns, keyed on hit rate | 1.90 (LFE-PPN 3.32) |
| trail-length filter, *acausal oracle* | 2.37 |
| displacement filter, *acausal oracle* | 2.58 |
| *SORT, for reference* | *4.06* |
| *merge radius, for reference* | *21.9* |

**Why rejected.**
No mechanism beats SORT, not even the acausal oracles, which are unreachable by construction; and a merge-radius tweak is 8.5x better than the best of them.
The table is the 2026-10-10 restatement: before it, the trail oracle read 2.54 at the old frame rate and the displacement oracle 4.20, which beat SORT's 3.8; that 4.20 is not reproducible (`CHANGELOG.md` 2026-11-27).

The 89.7% was measured on **person-free** frames, where a filter cannot destroy a true positive. It bounds *removal*, never *discrimination*, and the cost column turns out to be most of the story.

The deeper reason is structural and shows directly in the background map's table: at a 30 s minimum observation span only **11.3%** of phantoms qualify, and at 100 s none do. **On a mobile robot, how long something has been at a location is dominated by how long the robot looked at it.** A museum robot drives past a chair rather than watching it, so world-location persistence is largely a statement about the robot's own transit -- and short-lived is exactly what a person is too.

**What would reopen it.**
A **stationary or slowly-patrolling** platform, where per-location observation span is set by the scene rather than by the robot's path -- the premise fails on mobility, not on the physics.

**Status 2026-11-28: possibly met, unmeasured.** DROW's train split holds a third of its annotated frames from a stationary robot, but every one of its test recordings drives (52-69 m of odometry extent). How much of JRDB's and Sixth-Sense's test time the base stands still is not measured, and both read their odometry -- a per-recording extent and stationary share is a no-training check. JRDB's false positives are structures (2026-11-27), the kind of phantom this filter is for, which makes JRDB the one to read first.

**Measured 2026-11-29 -- condition met on JRDB, an experiment proposed (`TODO.md`).** Share of test time the robot moves under 0.05 m/s and turns under 2 deg/s over a second: FROG 1.5%, Sixth-Sense 7.1%, DROW 24.4%, **JRDB 56.5%**. On JRDB the scene, not the robot's path, sets how long a location is observed -- the platform this entry said the mechanism needs.

**Run 2026-11-29 -- rejected again on JRDB** (`persistence_jrdb.py`, `results/persistence_jrdb.json`; settings swept on test, as FROG's were). On the adopted memory's output at its peak-F1 threshold (0.489), the detection-frequency map never removes more than 1.02 false positives per person lost, stationary or moving. The background from raw returns does best at a 0.9 hit rate: **2.18 FP per FN over 10 s and 2.74 over 30 s on stationary frames** (2,857 false positives removed for 1,041 people), F1 67.74 -> 68.57% there, and 6.47 on moving frames, over 34 people, F1 75.34 -> 75.72%. Standing still did not make the filter markedly better: the moving frames' rate is higher, and every rate stays near FROG's 1.90 and under SORT's 4.06 there. A memory that already integrates time leaves a location filter little to add.
The published case where place-keyed memory does pay is exactly that one: Luber, Tipaldi & Arras, *Place-dependent people tracking*, IJRR 2011, learns per-place priors over long deployments (`../docs/RESEARCH.md` section 9.3). Or an **object-keyed** displacement feature rather than a location-keyed persistence one: that is the only variant measured above SORT, and it belongs to the object memory (`docs/RESEARCH.md` section 5.2).

**What this does not reject.** The horizon argument itself. 786 frames is still the span over which the separating evidence exists; what is rejected is reaching it through location.

## Two candidate decoders in parallel, fused by stage 3

*keywords: item 34, union_decode, parallel decoders, complementarity, pool coverage, candidate floor, 98.41%, oracle at the wrong operating point, two score scales*

**Idea** (the owner's, 2026-10-15). `nms-mean` and DROW's vote grid are each better where the other is worse, so decode every
scan with both, hand the union to the object memory, and let the learned rescoring head decide which to trust. The pool has
room -- never more than ~17 of its 64 slots are used -- and stage 3 already rescores candidates, so no new machinery.

**It had a measured ceiling, and that is why it was built.** At LFE-Peaks' 1.784 false positives per frame, over three seeds,
each decoder covered about **900 people of 30,283 that the other missed**: union 27,875 / 28,009 / 27,813 against the better
alone at 26,997 / 27,168 / 26,907, a headroom of **+2.90 / 2.78 / 2.99 pp**.

**What was measured, and why it is rejected.**

**1. As a detector, the union realises 3% of its own ceiling.** Put both decoders through *one* threshold at matched false
positives and the union gains **+35 / +30 / +18 people** against the oracle's +878 / +841 / +906; 8-10 m moves 81.6 -> 81.8%
and close pairs 89.7 -> 89.8%. Same cause as the range split above: the two decoders put their scores on **different
scales**, and one global threshold cuts a mixed set unevenly.

**2. At the candidate floor -- the lens the pipeline actually uses -- there is nothing left to gain.** Candidates are not
detections. They enter stage 3 at `CANDIDATE_FLOOR = 0.01`, the pool is capacity- rather than score-limited, and the memory's
job is to rescore what it is handed. Measured there:

| people with any candidate, of 30,283 | s0 | s1 | s2 | non-person candidates / frame |
| --- | ---: | ---: | ---: | ---: |
| vote-grid | 28,662 (94.65%) | 28,695 (94.76%) | 28,485 (94.06%) | 4.89-5.21 |
| **`nms-mean` (adopted)** | 29,800 (**98.41%**) | 29,829 (**98.50%**) | 29,714 (**98.12%**) | 8.67-9.30 |
| union | 29,802 (98.41%) | 29,820 (98.47%) | 29,705 (98.09%) | 8.63-9.26 |

**+2 / -9 / -9 people, at the same cost.** `nms-mean` alone already puts **98.1-98.5%** of people in front of the memory, and
the vote grid -- which reaches 4 pp *fewer* people at this floor -- holds none of the remaining 1.6%. The two seeds that go
*backwards* are the displacement risk this was built knowing about: the 0.30 m dedup keeps the higher-scoring of a coincident
pair, and where that is the grid's, its slightly worse position can fall outside the 0.5 m match radius.

**The lesson is worth more than the experiment, and it generalises.** The +2.9 pp ceiling was real and was measured
correctly -- at **1.784 false positives per frame**. The candidate stage does not operate there; it operates at a floor of
0.01, where one decoder already has almost everyone. **A complementarity ceiling measured at one operating point does not
transfer to a pipeline that runs at another**, and the two decoders' "disjoint misses" were an artefact of thresholding
rather than a difference in reach. Measure the ceiling *at the operating point the consumer actually uses* -- the same family
of error as `AGENTS.md` rule 3's cross-regime comparisons.

**Reopen if** stage 2's pool coverage at the floor falls well below 98% on another dataset, which is the only condition under
which a second decoder would have people left to contribute. `union_decode` and `pool_coverage` stay in the tree, tested, so
checking that costs one run.

**Status 2026-11-28: unmeasured on DROW, JRDB and Sixth-Sense, and worth the run on DROW.** DROW's candidates recall
80.7% at the operating threshold against JRDB's 92.7% and Sixth-Sense's 94.5%, so DROW is the dataset whose floor
coverage could sit below 98%.

**Measured 2026-11-29 -- condition met on Sixth-Sense, a one-run check proposed (`TODO.md`).** People with any candidate within 0.5 m at the floor: FROG 99.33%, DROW 98.99%, JRDB 98.85%, **Sixth-Sense 95.95%** -- the full circle read through a stage 2 trained on the camera's 64 rays. Whether the vote grid reaches the 4% `nms-mean` misses there is `pool_coverage`'s one run.

**Run 2026-11-29 -- the union stays rejected, and the vote grid alone is a finding** (`results/stage2_probe_sixth_sense.json`). At the floor the union reaches 19,009 of 19,861 people against `nms-mean`'s 19,008: one person. But on Sixth-Sense's full circle the vote grid **alone** reads **66.82% against `nms-mean`'s 60.91%** at stage 2 (64.53 against 59.27% at 0.3 m), though it reaches fewer people at the floor (94.87%) -- it ranks better rather than reaching further. `nms-mean` was chosen on FROG's six checkpoints in October and never on DROW's, JRDB's or Sixth-Sense's own val; choosing the decoder per dataset on val is proposed (`TODO.md`). Test-read, so not a choice.

**Read on val 2026-11-29 -- `nms-mean` wins on all four** (FROG 77.33 against 74.43%, DROW 48.52 / 44.66, JRDB 65.03 / 57.54, Sixth-Sense's crop 82.75 / 79.72), at every beam spacing from 0.25 to 1 deg. The vote grid led only on Sixth-Sense's wrapped circle, a stage 2 read outside its training view -- one point, with no val. No opt-in proposed.

## A range-split candidate decoder, and the NMS radius with it

*keywords: item 13, item 17, range_split_decode, split-6m, split-8m, nms-mean-0.4, nms-mean-0.6, decoder geometry, score scale, matched false positives*

**Idea.** Each candidate decoder is better exactly where the other is worse. At LFE-Peaks' false-positive rate the vote grid
finds **85.3-85.6%** of people at 8-10 m where the adopted `nms-mean` finds **80.9-81.6%**, because aggregating many weak
votes helps where few beams are on target; `nms-mean` finds **86.6-89.7%** of close pairs where the grid finds **66.8-70.5%**.
Close pairs are a near-range problem and sparse returns a far-range one, so run `nms-mean` within R metres of the sensor and
the vote grid beyond it, and keep both wins. The NMS radius was swept beside it as the control, which the range-aware radius had already taught.

**What was measured** (2026-10-15, `stage2_probe.py`, the adopted recipe's three seeds, `official` test every 5th annotated
frame, every decoder scored at LFE-Peaks' own 1.784 false positives per frame):

| recall at matched FP | overall | 8-10 m (13%) | close pairs 0-0.6 m (9%) |
| --- | ---: | ---: | ---: |
| vote-grid | 89.1 / 89.4 / 88.5 | **85.6 / 85.4 / 85.3** | 70.5 / 69.4 / 66.8 |
| **`nms-mean` (adopted, 0.5 m)** | 89.1 / 89.7 / 88.9 | 81.6 / 80.9 / 81.6 | 89.7 / 89.6 / 86.6 |
| `nms-mean` at 0.4 m | 86.8 / 87.4 / 87.0 | 76.9 / 76.5 / 78.0 | **91.8 / 92.6 / 91.9** |
| `nms-mean` at 0.6 m | 89.0 / 89.1 / 88.0 | 83.5 / 82.1 / 82.4 | 76.8 / 74.1 / 71.5 |
| split at 6 m | 89.2 / 89.5 / 89.0 | 79.9 / 78.7 / 80.1 | 86.2 / 86.1 / 82.8 |
| split at 8 m | 89.2 / 89.7 / 88.9 | 78.6 / 77.5 / 78.9 | 88.9 / 88.5 / 85.8 |

**Why rejected, and there are two separate reasons.**

**1. The split is dominated: it is worse at far range than either parent.** Every seed puts split-6m at 78.7-80.1% at
8-10 m, *below* plain `nms-mean`, in the stratum where it is running the vote grid that scores 85.3-85.6% there.
**The table shows why.** At 6-8 m on seed 0, split-6m uses the vote grid exactly, and scores **83.8%** where the vote grid
alone scores **88.1%** -- same decoder, same people, different answer. The only thing that differs is the threshold the
false-positive match picks: **0.670 for the split against 0.476 for the grid**. The two decoders put their scores on
different scales, so one global threshold cuts a mixed set unevenly, and the far-range detections pay for it. A split would
need the two score distributions calibrated onto each other first -- machinery for a prize that reason 2 says is not there.

**2. Overall recall at matched false positives does not move.** vote-grid, `nms-mean`, 0.6 m, split-6m and split-8m all land
within **88.0-89.7%**, inside the seed spread. Decoder geometry **redistributes** recall between range and crowding without
changing the total: 0.4 m buys 2-5 pp on close pairs and loses 4-5 pp at 8-10 m, 0.6 m does the reverse. There is no setting
that is better, only settings that are differently wrong, and the adopted 0.5 m sits in the middle of the trade.

**This also closes the pool-size question**, which merged here once its own precondition showed the 64-candidate pool is never full
(`CHANGELOG.md` 2026-10-15): the remaining lever was the decoder's suppression, and the suppression has no free prize in it.

**Reopen if** a dataset is crowd-dominated rather than range-dominated. `nms-mean` at 0.4 m is the best close-pair decoder
measured here, by 2-5 pp on all three seeds, and on data where most people have a neighbour under 0.6 m that trade reverses.
FROG has 9%.

**Status 2026-11-28: JRDB is the candidate, its close-pair share unmeasured.** It holds 7.53 people a frame. The
per-class merge-radius sweep already read the radius on JRDB's val, and val chose 0.7 m, not 0.4 (a tie end to end,
2026-11-25) -- evidence that JRDB is not close-pair-dominated at stage 2's operating point. The share of people with a
neighbour under 0.6 m is a label-only count.

**Measured 2026-11-29 -- stays rejected** (`reopen_audit.py`): people with a neighbour within 0.6 m are 12.0% on FROG, 5.0% on DROW, **4.6% on JRDB** and 0.15% on Sixth-Sense. JRDB is dense, not close: 7.53 people a frame, rarely side by side. (FROG's 12.0% counts every label in a frame; the 9% above was measured differently.)

## Range-aware merge/NMS radius, `r(d) = a + b*d`

*keywords: A38, merge_radius_slope, nms_radius_slope, range-aware radius, close-pair, over-merging, tuning on test*

**Idea.**
Tier 0 (`static-detector-diagnosis.md`) measured one scalar radius failing in both directions at 0.30 m: ~5 pp of LFE-Peaks' recall spent merging adjacent people into one detection, while LFE-PPN emits 1.609 duplicates per frame. Since a detector's localisation error grows with range (9 beams on a person at 9 m against 42 at 2 m) and the separation between two people does not, make the radius range-dependent -- tight where the scan is dense, loose where it is sparse.

**What was tried.**
Implemented (`_merge_nearby(..., slope=)`, `slope = 0.0` bit-identical to the old behaviour, guarded by `tests/test_merge_radius.py`) and swept over a 5x5 `(a, b)` grid on `official` test, every 5th frame, scored at **both** association distances. `utils/nms_sweep.py --skip fullscan_tcn lfe_ppn`.

**Why rejected: it does not beat a constant radius of the same average size.**

| LFE-Peaks | AP@0.5 | AP@0.3 |
| --- | --- | --- |
| `r = 0.30` (the default) | 65.1% | 63.4% |
| **best range-aware**, `a=0.30, b=0.030` -> r(2m)=0.36, r(8m)=0.54 | 67.0% | 65.0% |
| `r = 0.40` constant | 67.7% | 65.7% |
| **`r = 0.45` constant** | **68.1%** | **66.0%** |
| `r = 0.60` constant | 66.1% | 63.8% |

The range-aware optimum averages ~0.45 m over FROG's range distribution, so it is *approximating a constant 0.45 m* -- and scoring 1.1 pp below it at both association distances. The extra parameter buys nothing.

**The grid that produced the +1.9 pp headline was confounded**, and the control is what found it: the intercept grid stopped at 0.30, so "slope helps" could not be separated from "a bigger radius helps". It was the second.

**LFE-PPN, controlled the same way, agrees:**

| LFE-PPN | AP@0.5 | AP@0.3 |
| --- | --- | --- |
| `r = 0.30` (the default) | 69.6% | 64.3% |
| best range-aware, `a=0.30, b=0.030` | 71.9% | 65.2% |
| `r = 0.40` constant | 72.1% | **65.6%** |
| **`r = 0.45` constant** | **72.3%** | 65.3% |
| `r = 0.60` constant | 70.8% | 63.1% |

A constant radius beats the best range-aware cell on both detectors and at both association distances. **And both detectors put the AP optimum at the same 0.40-0.45 m**, despite feeding wildly different inputs into the same merge -- 201.5 raw centroids per frame for LFE-PPN against 5.6 for LFE-Peaks. Two separately post-processed models agreeing on one radius is the same class of evidence that fixed the 0.30 m default in the first place, which makes the next paragraph harder to dismiss as noise.

**What the sweep found instead, which matters more.** AP rises monotonically from 0.30 m to 0.45 m -- well past the value that reproduces the published number, and the repository pinned 0.30 precisely because 0.40 overshoots the paper by +2.1 pp. **Optimising this parameter against AP on the test recording is tuning on test, and it pushes monotonically away from the paper's own configuration.**

More sharply: **AP and the Tier 0 measurement disagree about the direction.** AP wants *more* merging; Tier 0 measured over-merging costing ~5 pp of recall at a fixed operating point. Both are right about their own quantity. AP charges fully for a duplicate and barely at all for a close-pair miss, because the surviving merged detection still matches *one* of the two people -- so the second person's loss shows up only as a single missed GT, against a duplicate's full false positive. This is the same structural blindness `docs/RESEARCH.md` section 1.2 argues about false positives, on a different axis.

**Confirmed on the operating-point metric too (same day).** The re-run scored against recall, duplicates, phantoms and close-pair misses at threshold 0.3 rather than AP. At matched recall the constant still wins: LFE-Peaks at 76.9% recall costs 1.380 FP/frame constant against 1.445 range-aware, LFE-PPN at ~85.8% costs 3.001 against 3.079. The single comparison it does not lose is LFE-PPN at `d = 0.3 m`, where the two are within noise. **It loses or ties on both metrics, both detectors and both association distances, and never wins.**

**And the motivation itself did not survive.** The ~5 pp of recall this was built to recover is not there: recall moves only **1.8 pp** across radii from 0.20 m to 0.50 m, while duplicates fall 18-fold. Tier 0's close-pair figure counted detections *before* thresholding; at the operating point the class is 1.1% of people. The radius is a precision lever.

**What would reopen it.**
A detector whose localisation error scales differently with range -- the premise is about localisation, and both detectors tested here share a backbone family. The code stays in place, defaulting to `slope = 0.0`, so that costs nothing to set up.

**Status 2026-11-28: met in the inverse direction, screened, and a tie -- off.** TAKHeLiPeD on JRDB decodes a near person twice:
at 0-1 m, 0.095 false positives a frame beside a person against the cutout's 0.012. The radius this entry grew with
range is the wrong shape for that, so the screen is a step that widens it *near* the robot, on the person alone:
`DecodeSettings.near_m` / `near_radius_m`, chosen on val by `merge_radius_sweep.py --near-m` on JRDB and DROW, then
read end to end (`queue_near_merge.py`, `queue_near_merge_e2e.py`). The LFE wrappers' `slope` is untouched. JRDB's val chose near 2 m at 0.6 m (+0.17 pp); end to end its memory read 77.41% unretrained and **77.65% retrained, against 77.32%**, a tie with nothing lost at 0.3 m (72.53 against 72.57%), and the near false positives did not fall -- they are stage 2's own, not one person decoded twice. Under the tie rule it stays a plug-in, off (`DecodeSettings.near_m`).

**The constant 0.45 m is not adopted either (owner, 2026-11-27).** The LFE baselines are reported at their authors' published figures, FROG paper Table 4 at 0.5 m: LFE-Peaks 65.6%, LFE-PPN 69.2%.
Their wrappers keep the 0.30 m that reproduces those figures, which the paper describes without a number.
0.45 m is the AP optimum *on the test recording*, so adopting it would be tuning a baseline on test.

## Naive late-fusion temporal consensus (averaging confidence/position across recent frames)

*keywords: consensus filter, late fusion, temporal averaging, SimpleTracker*

**Idea.**
Smooth a detector's raw per-frame output by averaging confidence, and matching by nearest-neighbour to recent historical positions, to suppress the false positives that dominate every model's error (`interpreting-evaluation.md`).

**What was tried.**
Nothing was built — the design was rejected on inspection before implementation.

**Why rejected.**
Rejected on design grounds.
Averaging *positions* assumes the target is static, which is false for a moving person; the mechanism can only suppress false positives, never recover a false negative, so it addresses one side of a two-sided error at best.

**What would reopen it.**
It would not reopen as stated — `SimpleTracker` (a SORT-style tracker with a predicted, not raw-averaged, position and a miss-tolerant confirmed-track state) was built instead and is the current mechanism; see `detector-architectures.md`.

## Wide real-time temporal window (`dtime=20`, FullScanTCN, FROG)

*keywords: dtime, temporal stride, FullScanTCN, ego-motion, wide window*

**Idea.**
Widen the temporal window from `T=5` consecutive frames (~125 ms of real time) to `T=10` frames spaced `dtime=20` apart (~4.5 s), on the reasoning that a person's own displacement becomes more visible to the network over a longer real-time span.

**What was tried.**
A full retrain of `FullScanTCNDetector` on FROG with `--time-frame 10 --dtime 20`, otherwise identical hyperparameters to the existing `fullscan_tcn.best.pth` baseline.
**`FullScanTCNDetector` was retired on 2026-10-31**; to re-run this, the class lives at commit `98b0716`.
Early-stopped at epoch 8 (best at epoch 3), final val-set wp-AUC 54.8% — a ~15-point regression from the `dtime=1` baseline's 69.5-69.7%.

**Why rejected.**
It did not hold up: FROG ships no real odometry at the time this was tried, so every temporal window was raw, unaligned frame-stacking, and widening the window gave the robot's own uncompensated motion 36x longer to accumulate — a cost that outweighed the intended benefit.
A second, independent test (the `SimpleTracker` invocation-rate sweep, next entry) found the same pattern at a wider real-time gap, reinforcing that this is a structural mismatch, not a single bad hyperparameter.

**What would reopen it.**
FROG's real, official per-session odometry is now wired into the loading pipeline (`data-model.md`) — a `dtime=5`/`10`/`20` sweep retrained on real (not estimated) odometry, with ego-motion actually compensated, is the natural re-test and has not been run yet (`TODO.md`).

**Status 2026-11-28: closed for want of a detector.** `FullScanTCNDetector` is retired, and the question it asked --
does a longer odometry-compensated history help -- is what TAKHeLiPeD's object memory answers, in room coordinates and
over tens of seconds; the coarse temporal convolution's entry is that question asked of stage 2, and it lost twice.

## `SimpleTracker` at wide invocation strides (FROG, stride=40, ~1s gap)

*keywords: SimpleTracker, match_radius, min_hits, invocation rate, stride=40*

**Idea.**
Since the fine-stride tracker (`stride=5`, ~125 ms between invocations) gave a real +1.0pp win, run it at a much wider invocation gap (`stride=40`, ~1s) on the reasoning that motion is more visible, and the tracker more useful, the further apart its invocations are.

**What was tried.**
A four-point `match_radius`/`min_hits` grid at stride=40 (`{1.6m, 0.5m} x {2, 3}`), against a no-tracker baseline of 80.4% wp-AUC.
Every configuration tested was worse than the baseline: the best (`radius=1.6m, min_hits=2`) reached 77.9%, and the tight radius carried over from the fine-stride setting collapsed to 34.8-47.5%.

**Why rejected.**
It did not hold up outside the fine-stride case it was tuned on: a single fixed match radius cannot simultaneously be tight enough to avoid confusing two nearby people in FROG's dense crowds (~3.9 people/frame) and loose enough to follow one person's own displacement over ~1s, because per-person speed and inter-person spacing both vary independently.

**What would reopen it.**
A per-track adaptive gate — scaled by that track's own estimated speed, or a proper covariance/Mahalanobis gate as in a full Kalman filter — rather than one global constant.
Not attempted; a meaningfully larger piece of work than a parameter tweak (`TODO.md`).

## Global self-attention / GRU temporal fusion for the full-scan architectures (`FullScanTransformerDetector`, `FullScanCNNDetector`)

*keywords: FullScanTransformerDetector, FullScanCNNDetector, BeamSelfAttention, GRU, attention, recurrence*

**Idea.**
Two of this project's four original full-scan detector designs used components stronger than a plain CNN/TCN: `FullScanTransformerDetector` used global multi-head self-attention across all beams, and `FullScanCNNDetector` used a GRU for temporal aggregation after a dilated 1D backbone.
Both are, on paper, more expressive than the non-recursive designs that replaced them.

**What was tried.**
Both were built and benchmarked once, on the same footing as the other candidates.
`FullScanTransformerDetector` was both the slowest of the four (~1.5s/scan on CPU) and the lowest-scoring.

**Why rejected.**
Rejected on design grounds, confirmed by measurement: a GRU or global self-attention layer violates this research's own non-recursive-only constraint (`docs/RESEARCH.md` section 5.1), which exists to keep every architecture feed-forward, fully parallel, and DirectML-safe — and in the one head-to-head benchmark available, the more expressive design was worse on both accuracy and speed, not merely disqualified on principle.

**What would reopen it.**
It would not reopen under the current research question; a project whose scope explicitly permitted recurrent or attention-based full-scan designs would need to restate the comparison from scratch, not resurrect these two classes as-is — both were deleted from `full_scan.py`.

**Status 2026-11-28: the design ground has gone, the measured ground stands.** The non-recursive constraint was dropped
when TAKHeLiPeD's object memory became a minGRU recurrence, so "violates the constraint" no longer rejects anything.
What still does is the one benchmark: slowest and lowest-scoring of the four. Attention across a batch was screened on
the current stage 2 and stays a plug-in, off (`docs/ARCHITECTURE.md` section 4.1). A recurrence or attention inside
stage 2 would now be argued on measurement alone.

## Timing the authors' own Li2Former network under this project's CPU protocol

*keywords: item 65, CPU latency, ms/frame, OfficialLi2FormerDetector, cpu_latency.py, speed table, 1675.24, parameter count*

**Idea.** Time `OfficialLi2FormerDetector` the way every other detector is timed -- 2,000 consecutive scans, batch 1, four
threads, against FROG's 25 ms period -- so the speed table's `Li2Former` row describes the published architecture instead of
this project's smaller class. Filed 2026-11-03 as the last unmeasured cell for this detector, and dropped the same day unrun.

**Why rejected (owner's call, 2026-11-03).** Not for the obvious reason, which does not hold on its own: latency is a
property of the graph and the input shape, not of the weights, so the 28.3 pp accuracy gap does not by itself make a timing
meaningless -- the reproduction items put that gap in the training, and measured the decode-and-score path at +0.1 pp. What
does hold is that **there is no single "their time" to measure.** Their code builds **16.85 M parameters in the `PARALLEL`
mode trained here and 29.47 M as their `__init__` builds it**, and reaching the paper's model at all took three stated
departures from their `ros_li2former.yaml` (`MODE`, `add_bf=False`, `NUM_CTS: 720`), one of which switches off a stream they
hardcode on. A CPU number would be the cost of *that* configuration, and the paper publishes no CPU figure to compare it
against -- their 14.95 / 17.54 ms are GPU.

**And the question it was filed to answer is already answered in prose.** `performance-log.md`'s speed table states that the
`Li2FormerDetector` row is this project's class and that the published model is **slower than that row, not equal to it**,
with training putting the authors' network at **~3.5x** our class's CPU cost per frame. The ordering is fixed; an hour of CPU
would refine a number no decision depends on, for a detector that is not a deployment candidate.

**What would reopen it.** A published CPU figure from the authors to compare against, or a decision that puts Li2Former on a
robot. Either way, time it with **`cpu_latency.py --detectors`**, which is what times a detector; `tracking_baselines.py
latency` takes a `--memory` checkpoint and times TAKHeLiPeD's three stages, and the dropped item named it by mistake.
