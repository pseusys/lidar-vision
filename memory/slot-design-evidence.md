# Slot design: every decision, and what measured it

*keywords:* slots, object memory, stage 3, design decisions, ablation, D1, D2, D3, D4, room coordinates, value rule, decay, association gate, fade time, rescoring, coasting, defensible, novelty

Stage 3 (`ObjectMemory`) is the part of this project with no direct precedent, so each of its choices has to be stated with the
measurement that supports it -- or stated as unsupported. This is that list. Build status and open work are in `TODO.md`;
history and full numbers in `CHANGELOG.md`; the design as built in `docs/ARCHITECTURE.md` section 3.4, and how it was reached in `docs/RESEARCH.md` section 5.3.

## How to read the numbers here

- Every stage-3 figure below is FROG `official` test, whole split, every 5th annotated frame, on the **no-temporal** stage 2
  (seed 0, 77.66% AP candidates). Coarse convolutions were deliberately excluded while the slots were being studied.
- **Every metric's spread, from B0's three seeds** (2026-09-25). An arm is judged against the last column, three standard
  deviations, which is where the ~1.5 pp AP threshold came from:

  | metric | seeds | mean | sd | 3 sd |
  | --- | --- | --- | --- | --- |
  | test AP | 82.96 / 83.17 / 83.88 | 83.34 | 0.48 | **1.45 pp** |
  | AP at 0.3 m | 81.36 / 81.52 / 82.17 | 81.68 | 0.43 | 1.29 pp |
  | recall at matched FP | 92.16 / 92.53 / 92.72 | 92.47 | 0.29 | **0.86 pp** |
  | coasting precision | 27.37 / 22.31 / 26.61 | 25.43 | 2.73 | **8.19 pp** |

  **A three-sample standard deviation is itself uncertain** -- its 95% interval spans roughly half to six times the estimate --
  so read these as order-of-magnitude bars, not decision rules. Coasting precision is the noisiest metric by far, which is why
  the coasting gains reported for T1 and T2 do not survive it.

- **The bars moved when the backbone did, and one of them disappeared** (2026-10-09, from the three E13 runs on the adopted
  recipe, `a60_e13_static_s{0,1,2}`). Judge anything trained on the current stage 2 against these, not against B0's:

  | metric | seeds | mean | sd | 3 sd | B0's bar |
  | --- | --- | --- | --- | --- | --- |
  | test AP | 86.35 / 85.77 / 85.49 | 85.87 | 0.44 | **1.32 pp** | 1.45 |
  | AP at 0.3 m | 85.24 / 84.65 / 84.16 | 84.68 | 0.54 | 1.62 pp | 1.29 |
  | recall at matched FP | 96.00 / 95.86 / 94.56 | 95.47 | 0.79 | **2.37 pp** | 0.86 |
  | coasting precision | 33.3 / none emitted / 10.0 | -- | -- | **no bar** | 8.19 |

  **Coasting has gone inert on this recipe**: 0.0012 / 0.0000 / 0.0020 reports per scored frame against B0's 0.176, with seed 1
  emitting none at all. Nothing is broken -- recall at the memory's own operating point is 95.47% and its threshold has fallen to
  0.071-0.097, so there is almost nobody left for a slot to report alone. **Screening is three bars now**, the tightest AP's 1.32,
  and the arms that aimed at coasting (O2's weighting, S2's free-space evidence) improve a quantity worth ~0.001 reports per
  frame. **Every coasting number in this file was measured on the no-temporal backbone** and must be quoted with that said.
- One seed unless a row says otherwise. An ablation "supports" a decision when it *loses*.

## What the memory is worth at all

| claim | evidence |
| --- | --- |
| The memory earns its place | **+5.68 pp of AP over its own candidates** (83.34% mean against 77.66%), and **+3.7 pp of recall at the candidates' own false-positive rate** (92.5% against 88.8%), 3 seeds |
| It is not just temporal filtering | **On the adopted recipe (2026-10-09)** SORT ties the candidates (+0.13) and ByteTrack as published loses (-1.02); ByteTrack with CBMOT's track confidence, tuned on val, reaches 83.51% (+1.32); the memory (E13) is **+2.36 above it**, every seed's interval above zero, though at one matched false-positive rate the two find the same people. On the old recipe: SORT lost at every setting (77.40 / 76.67% against 77.66%), the tuned tracker reached 80.96% (+3.30) and E13 was +2.90 above it's 95% block-bootstrap interval above zero (`experiments/2026-09-tracking-claims.md`) |
| Memory belongs inside the model, not behind it | every place-keyed variant failed first: persistence map 0.57 false positives removed per false negative added, background subtraction 1.90, acausal trail oracles 2.37 and 2.58, against the merge radius's 21.9 (`rejected-ideas.md`) |
| It costs little | **2.57 ms per frame** on the CPU (median on FROG, 4 threads, 64 slots), beside stage 2's 6.52 ms and decoding's 1.48 ms: 10.55 ms in all against FROG's 25 ms period |
| Its cost does not grow with the horizon | the memory is carried as state, so per-frame work is **constant in elapsed time**; window methods (DR-SPAAM, Li2Former) re-encode `T` scans every frame, so their cost scales with the horizon they want. This is the efficiency claim the design is built on (decided 2026-09-25): linear-time memory for an embedded platform |

## The decisions inside it

| decision | what measured it | verdict |
| --- | --- | --- |
| **Room coordinates** for slots, so a static object keeps zero velocity | D1 at **three seeds**, sensor frame instead: 82.02 / 82.57 / 82.01 (mean **82.20**, sd 0.32) against B0's 83.34, **-1.14 pp, Welch t = 3.40, p = 0.034** | **supported**, the only internal choice that is. Two caveats stay attached: the ablation also disturbs association (the robot's own motion pushes a static object out of the 0.6 m gate, so -1.14 pp is a lower bound on the frame's own contribution), and recall at matched false positives barely moves (-0.17 pp, p = 0.41), so the gain is in ranking rather than at the operating point |
| **64 slots** | 64 / 128 / 256 score 80.12 / 80.20 / 80.10% on the early replay, and the memory never fills; trained at 64 against 256 the memory ties on FROG, JRDB and DROW (2026-11-24) | **settled**: capacity is not a limit at 64, and no slot is evicted for it |
| **Mutual-nearest association within a 0.6 m gate**, and a **10 s fade** | S1, a rule-only replay over 3 gates x 3 fades: people with a live slot within 0.5 m move 99.0-99.3%, and with a *matched* slot 96.9-97.0%, across the whole grid | **settled, and the rules are not the limit**: every remaining loss is downstream, in the learned head. This is why a learned association (S4) was dropped without a training run |
| **Accumulated value** holds a slot, not the latest score | D2, latest score instead: **83.94%, +0.60 pp**; recall 92.7%, B0's best | **not supported**. The ablation does not lose. Either the learned slot state already covers a briefly hidden person, or FROG does not test the case. Do not claim this rule without more seeds. **And it is not ours:** the update is CBMOT's score update `1 - (1-c)(1-s)` with a gain (Benbarka et al., IROS 2021), and D2 is its count-based ablation, which lost there by up to 1.83 AMOTA on nuScenes (`../docs/RESEARCH.md` section 9.3) |
| **Learned, input-dependent decay** per slot (1-60 s) | D3, one fixed 8 s decay: **82.44%, -0.90 pp**; recall 92.1%, below every B0 seed; 17,536 parameters cheaper | **weakly supported**: right direction, inside the threshold, one seed |
| **A slot is created by any candidate above 0.01** | replay: 0.11-0.25 spawns per frame at any setting, and capacity is never reached | **settled as safe**, though confirmation-before-creation has not been tried |
| **Rescoring starts silent** | T1, zero-initialised head instead of a scalar gate: AP +1.05 (inside the threshold), recall at matched FP **93.4%** and coasting precision **32.2%**, both above every B0 seed | **the mechanism is confirmed, the parameterisation is not**: with a scalar gate at zero the head's own gradient is scaled by zero, which a test pins directly |
| **Slots report people no candidate covers** (coasting) | trained: 0.08-0.29 reports per frame at **22-32% precision**; at one epoch it is 0.002 at 0% | **works, and is undertuned**: it needs training time before it does anything, and its precision is the open item |
| **The bookkeeping is a fixed rule, not learned** | S1 (the rules do not bind) and D2 (the value rule earns nothing) both say there is little to learn; the spawn and eviction decisions are `argmin`/`argsort` and have no gradient without a relaxation | **defensible, and D4 tests the cheap part** -- learning the value rule's `gain` and `fade_time_s` -- but D2's null makes a null there likely |

## Every design arm on the adopted recipe, at one seed each (step 1, 2026-10-18)

The six design arms plus the gather and coasting ablations, each E13's configuration plus one flag, against the adopted control's three seeds.

**Read these with one sentence attached, and it is not a backbone disclaimer** (settled 2026-11-03: report them as they stand). The screening ran on the adopted recipe's own stage 2, so the control is the right
one -- but stage 3 still carried the **`selective`** recurrence, which was the adopted one until **minGRU replaced it
on 2026-10-23**. The three recurrences were then measured to tie within **0.52 pp**, inside this control's own 0.86 pp
spread, so the arm table is one recurrence behind the proposed model and that difference is smaller than the bar every
row is read against. **D3 cannot be re-run on the current model at all**: `fixed_decay_s` is a decay rate only
`selective` reads, minGRU has no decay term, and the command now raises. Its 84.45% is therefore the last word on a
fixed decay time rather than an open question.

| arm | what it changes | AP | FP/frame | recall | reading |
| --- | --- | ---: | ---: | ---: | --- |
| **adopted control**, 3 seeds | -- | **85.49-86.35%** | 0.849-1.239 | 81.17-87.76% | the range everything is read against |
| `t1_no_rescore_gate` (T1) | zero-initialised head instead of a scalar gate | 86.20% | 0.690 | 80.20% | inside |
| `no_coast` | the coasting head removed | 86.08% | 0.885 | 82.63% | inside |
| `o2_coast_weight` (O2) | coasting loss weighted 3x | 85.84% | 1.161 | 86.72% | inside |
| `d2_latest_value` (D2) | latest score holds a slot, not accumulated value | 85.76% | 1.052 | 85.57% | inside |
| `t2_plateau` (T2) | plateau schedule instead of cosine | 85.72% | 1.118 | 86.01% | inside |
| `item15_gather` | first layer reads 1.66 m of arc, not 7 beams | 85.28% | 1.068 | 85.23% | **0.21 pp below the floor** |
| `d3_fixed_decay` (D3) | one decay time for every slot | 84.45% | 0.774 | 80.40% | **1.04 pp below the floor** |
| `o1_rescore_limit` (O1) | rescoring bounded to +-4 logits | 82.22% | 3.045 | 93.37% | **4.13 pp below; the head is silent** |

**Two choices are load-bearing and the rest are not.** The decay must be **learned** (D3 costs 1.04 pp) and the rescoring
must be **unbounded** (O1's +-4 logit bound silences the head: its AP is exactly its candidates'). Everything else -- what
holds a slot, how the rescoring is gated, the schedule, coasting's weight, coasting's existence -- moves AP less than the
control's own seed spread. **Single seed against three, so "inside the range" is "no evidence of a difference", not
equivalence.**

## The recurrence family: minGRU buys nothing and costs twice the training time (2026-10-19)

**The question is a reviewer's, not an optimisation's**: "why a bespoke selective diagonal recurrence and not a GRU?" D3
makes it sharper rather than softer -- fixing the decay rate costs 1.04 pp, so the learned, input-dependent rate is
load-bearing -- so the defence has to be against the obvious alternatives.

| arm | what it changes | AP | FP/frame | recall | epochs | wall | best val at |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **adopted control**, 3 seeds | -- | **85.49-86.35%** | 0.849-1.239 | 81.17-87.76% | -- | -- | -- |
| `selective` (matched seed) | the adopted rule | 86.08% | 0.885 | 82.63% | 65 | **5.06 h** | epoch 16 |
| `mingru` | Feng et al. 2024: no reset gate, no hidden-state dependence, **no `dt`** | 86.40% | 0.911 | 84.33% | 64 | **10.06 h** | epoch 45 |

**No accuracy difference** -- every column inside the control's own three-seed range, against E13's 1.32 pp three-sigma AP
bar, one seed against three. **But minGRU exists because it is cheaper, and here it is not**: the same epoch budget took
twice the wall time, 10.06 h against 5.06 h, and converged far more slowly. Quote the total rather than a per-epoch time:
`--chunk-s 1 10` trains two curriculum stages whose epochs cost differently, so per-epoch figures are not comparable
between arms that stopped at different points in the curriculum.

**Neither `gru` nor `mingru` sees `dt`, and that is the comparison**: they take a step, while the adopted rule decays in
`exp(-dt * rate)` over real seconds because a robot's frames are not uniformly spaced. What the arms do *not* differ in is
whether the model can see time at all -- the slot statistics fed to every recurrence include age, time since match and the
hit rate, which move with `dt` whatever the rule does with them.

**On the CPU the two cost the same** (measured 2026-10-20 under the one CPU protocol: `--device cpu --threads 4`, 2,000
consecutive scans, batch 1; three readings per arm, interleaved, same session):

| phase | `selective` | `mingru` | difference |
| --- | ---: | ---: | ---: |
| stage 2 *(identical weights -- the control)* | 8.79 | 8.83 | **+0.04** |
| decode | 1.56 | 1.55 | -0.01 |
| memory | 9.36 | 9.29 | **-0.06** |
| **total** | **19.76** | **19.73** | **-0.02** |

minGRU's 0.06 ms edge on the memory is barely above the 0.04 ms the control calls noise, so **there is no CPU difference
either**. Getting this right needed the control: a first attempt compared tonight's minGRU row against last night's
adopted row and read a 0.18 ms cost that does not exist (`interpreting-evaluation.md`). Against FROG's 25 ms period both
arms sit at 79% of budget, and the memory is the *larger* half of the CPU total while being the smaller half of the GPU's
-- which is why `memory_ms_per_frame` must never stand in for it.

**The `gru` arm closes the item** (2026-10-21). It trained in **4.46 h**, the cheapest of the three, to AP 86.12% / FP
0.740 / recall 80.68%:

| arm | AP | FP/frame | recall | train wall | CPU memory | CPU total | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `selective` (frozen, 3 seeds) | 85.88-86.08, mean **86.01** | 0.885-1.086 | 82.63-86.28 | 5.06 h | 9.21 | **19.50** | 21.80 |
| `mingru` | **86.40%** | 0.911 | 84.33% | 10.06 h | 9.10 | **19.39** | 21.69 |
| `gru` | 86.12% | **0.740** | 80.68% | **4.46 h** | **10.33** | **20.57** | 23.01 |

**The recurrence rule does not move the score** -- 0.52 pp across five runs against a 1.32 pp bar -- **and the GRU does
move the cost**: +1.12 ms on the memory phase (+12%), +1.07 ms on the total, against a stage-2 control spread of 0.04 ms
across the three rows. That is the one resolvable difference in the whole item.

**So the adopted rule is defended against the GRU on cost and against minGRU on training time, not on accuracy.** And the
property that distinguishes it -- reading real elapsed time, `exp(-dt * rate)` -- **does not show up in AP at all**, which
is the finding to carry into the write-up rather than bury. D3 stands but varies the rate *within* the dt-aware family, so
it cannot support the claim either. FROG runs at a near-constant 40.01 Hz, so this dataset may never exercise the
mechanism; the flaky-stream sweep tests it under induced frame drops, which is the only way to find out from the data we have.

## Per-object addressing is the mechanism: one global state captures 5% of it (2026-10-22)

**The strongest attack on this project's contribution, and it holds.** The 2x2 had one cell unmeasured: slots with
recurrence is the adopted model, slots without is `--no-recurrent` (E10, costs a lot), and **recurrence without slots**
had never been run. If one scene-level state matched 256 addressable per-object slots, the slots would be decoration.

Run with the **strongest** global variant deliberately -- attention pooling through a learned query rather than a masked
mean -- and with `--recurrence mingru`, the published cell, so addressability is the only variable. No `manage_slots`:
no association, no spawn, no eviction, no per-slot decay, **no geometry at all**. 157,058 parameters against 207,362.

| arm | test AP | gain over own candidates | CPU total | CPU memory |
| --- | ---: | ---: | ---: | ---: |
| `mingru`, 256 slots | **86.40%** | **+4.18** | 19.39 | 9.10 |
| `gru`, 256 slots | 86.12% | +3.90 | 20.57 | 10.33 |
| `selective`, 256 slots, 3 seeds | 85.88-86.08 | +3.65 to +3.97 | 19.50 | 9.21 |
| **global + mingru, no slots** | **82.44%** | **+0.22** | **12.57** | **2.32** |

**A 3.44 pp miss below the frozen range, 2.6x the 1.32 pp bar.** The global state captures 0.22 of the 3.65-4.18 pp the
slots deliver -- about **5%** -- so the memory without addressing is not degraded but very nearly absent. The scalar
rescore gate corroborates it: the slot arms drove theirs to +0.047 and +0.052, this one sat at **-0.04** and never moved,
because there was no useful correction available from one scene-level summary.

**This is the sentence the write-up has been missing.** Everything else about stage 3 has turned out interchangeable --
the recurrence rule, the slot-to-slot exchange and the learned matching (E13), the coasting head,
the association width, the block and the widths in stage 2. What is *not* interchangeable is that the
scene is held as a set of **addressable per-object states**. That is the contribution, and it is now measured rather
than assumed.

**The price, which belongs beside the claim.** The slots cost about **6.8 ms per frame** on the CPU (the memory phase
goes 9.10 -> 2.32 ms without them) and buy 3.9 pp. Both fit FROG's 25 ms budget.

**Caveats.** One seed, val-chosen weights, uninterrupted run (not a resumed draw).

## Addressability has a dose-response curve, not just an on/off contrast (2026-10-23)

The global-state ablation showed that replacing 256 addressable slots with one global state captures 5% of the memory's gain. The width sweep
fills in between the two, by replaying the adopted memory at other values of `sigma_m` -- the width of the **recall
attention's** distance bias, i.e. how sharply a candidate attends to nearby slots. Weights untouched, ten minutes.

| addressing | gain over candidates |
| --- | ---: |
| sharp, `sigma_m` 0.45 m | **+4.26** |
| adopted, 0.60 m | +4.18 |
| 0.90 m | +3.91 |
| 1.50 m | +3.32 |
| blurred, 3.00 m | **+2.24** |
| **none at all** (one global state) | **+0.22** |

**Monotone across a 6.7x range of the width and then down to nothing.** For a write-up this is materially better than
The binary ablation: the mechanism does not merely stop working when removed, it degrades smoothly as the
addressing is widened towards "every slot is equally near", which is what the global-state arm is in the limit.

**The adopted 0.60 m needs no tuning**: 0.45 m is +0.08 pp, far inside the 1.32 pp bar, so there is no hidden gem in the
parameter itself. And `sigma_m` had never been varied before this -- S4's sweep was of `gate_m`, the association gate
inside `manage_slots`, a different parameter in a different component, which is why the learned-width question was closed and the width sweep
replaced it.

**Read the flat region weakly.** This is a replay, so the weights adapted to 0.6 m; local insensitivity around the
trained value is expected and the falling tail is the real signal. Training at another width would only sharpen it.

## Dropped frames: the dt-aware rule is the most fragile arm, not the most robust (2026-10-22)

**The premise, and it should be quoted whenever the mechanism is described.** `frame_periods` feeds stage 3 an
exponential running average of the stamped intervals (rate `1/32`, clipped to `[1 ms, 1 s]`), which is correct -- FROG's
stamps arrive in bunches and dividing by one of them once sent slot velocities to several m/s. Measured
over the whole test split: the **stamped** intervals have median 38.13 ms and a 5-95% range of 0.03-40.06 ms with
**20.2% under 1 ms**, while what the model is **actually fed** has median 24.98 ms and a 5-95% range of
**24.50-25.53 ms**. A 1% spread, so `exp(-dt * rate)` has been a fixed per-slot decay factor for this model's whole
life. The recurrence comparison's three-way tie is arithmetic, not mystery.

**Evaluation only, no retraining**, on a stream with frames deliberately dropped. Metric: each arm's gain over **its own
candidates on the same decimated stream**, because dropping frames moves the population's difficulty for everyone and
stage 2 is history-free, so its AP *is* that difficulty. Two harness checks passed: no-drop reproduces the published
86.08% exactly, and candidate AP holds inside 81.90-82.29% on every row.

| arm | gain, no drops | gain, 0.5 s outages every second (50% dropped) | degradation |
| --- | ---: | ---: | ---: |
| `selective` (adopted, dt-aware) | 3.87 | 2.71 | **-1.16** |
| `mingru` | **4.18** | **3.78** | -0.40 |
| `gru` | 3.90 | 3.45 | -0.45 |
| `d3` (one fixed decay time) | 2.23 | 2.16 | -0.07 |

**Three readings.** The dt-aware arm degrades nearly three times as much as either dt-blind one. minGRU is the highest
at every severity. And `d3` separates two things that were confused: it is almost flat but sits 1.6 pp below everyone,
so **the learned decay supplies the level, not the robustness**.

**Feeding the adopted rule true elapsed time makes it worse** -- by 0.31 and 0.42 pp on the two 0.5 s burst settings,
against simply letting the averaging hide the gap. Most likely distribution shift, not a broken mechanism: trained at
25 ms, handed 0.525 s, `exp(-dt * rate)` collapses the state by a factor never seen in training. **Zero-shot, so this is
not evidence that dt-awareness is harmful** -- only that it is miscalibrated outside the regime it was trained in.

**A confound that bounds what the two `dt` modes can show.** `mingru` and `gru` read no `dt` at all, yet their scores
move between the modes (3.78 against 3.41 at the harshest), because `dt` also drives the **shared** bookkeeping: the
rule-based confidence decay, the `position + velocity * dt` prediction, and the age / time-since-match / hit-rate
statistics every recurrence is fed. So within-arm `exact` vs `averaged` prices the *bookkeeping's* `dt` sensitivity;
only between-arm at one fixed mode isolates the recurrence. Quote the between-arm column.

**Declined: drop-augmented retraining.** `decimate` would serve training unchanged, but the adopted rule needs +1.07 pp
just to match minGRU at the harshest setting while the dt-blind arms were equally untrained and degraded less than half
as much. The mechanism's remaining defence is **cross-rate transfer** (DROW's 12.5 Hz against FROG's 40.01 Hz), which
needs no new training and is now the DROW step.

## The coasting head, ablated: nothing measurable is lost (2026-10-15)
`--no-coast` removes the head's parameters and its reports; on the adopted recipe
it scores **AP 86.08%** against the matched seed's 86.35% and the three-seed control range 85.49-86.35, with FP/frame 0.885
inside the control's own 0.849-1.239 and recall 82.63% inside 81.17-87.76. **Nothing measurable is lost.** The head is 137
parameters of 173,579, so the argument for removing it is not size but description: it fires 0.0012-0.0020 times per
populated frame and 2 / 0 / 0 times across 72,533 person-free frames, and a write-up should not describe a mechanism that
never acts. Proposed for removal; a decision to make by hand, since it is a described component.

## Two findings that change how stage 3 is read

**The memory was never "buying precision for recall".** Its rescoring shifts the *whole* score distribution down (people by
-2.8 to -3.5 logits), so a threshold calibrated for stage 2 understates it. Scored at its own operating point the memory
**strictly dominates its input**: at 0.22 it covered 135,520 people against 134,196 at **1.767 false positives per frame against
1.910**. Every stage-3 number is now reported at its own threshold as well as at 0.3.

**The time step is part of the design, not a detail.** FROG stamps its 40 Hz scans in bunches (38 ms, 38 ms, under 0.1 ms), and
dividing a slot's displacement by one stamped interval gave matched slots a median speed of **3.97 m/s against a measured 0.56
m/s**, with unmatched slots coasting away at ~11 m/s. Stage 3 now uses a running average of the intervals (`frame_periods`).
Any dataset with irregular stamps needs the same treatment -- see `gotchas.md`.

## Where the remaining misses are, on the current model (2026-09-21)

Measured on B0's best seed with `memory_diagnosis.py` and `takheliped_oracle.py`. Both had last been run on the old chain,
whose stage 2 no longer loads, so the figures they replace are retired.

**At the shared 0.3 threshold**, stage 3 covers 128,895 of 153,655 people against stage 2's 136,417 -- but at **1.092 false
positives per frame against 2.628**. Of the 10,197 people it "loses", **99.1% were pushed under the threshold by rescoring**, and
**a live slot sat within the gate for 100% of them**, median value 0.966, matched 0.0 s earlier. Nothing was forgotten: the memory
knew about every one of them. This is the same decalibration as before, now measured on the current model, and it is why stage 3
is reported at its own operating point.

**The rescoring head is not selective.** Candidates covering a person are pushed down by a median **-3.526 logits** (97.3% of
them), candidates covering nobody by **-0.729** (69.6%). It suppresses the right things more weakly than the wrong ones, which is
what the bounded-rescore arm targets.

**The headroom above stage 3 is large and mostly untaken.** Counting only stage-2 misses whose own trajectory was detected before
and after the gap:

| bridge | recoverable people | ceiling | stage 3 takes | share |
| --- | --- | --- | --- | --- |
| 0.5 s | 6,371 | 91.7% | 1,806 | 28.3% |
| 2.0 s | 10,171 | 94.2% | 2,209 | 21.7% |
| 10.0 s | 13,067 | 96.1% | 2,301 | 17.6% |

Per trajectory, stage 2 mostly tracks 71.1% of people, partially tracks 21.4% and mostly loses 7.4%; only **0.7%** of people sit
on trajectories it never detects at all, so almost nothing is irreducible for interpolation.

## Capacity is not the limit; reporting is (2026-09-22)

`memory_diagnosis.py --recovery` on B0's best seed, asking the question that decides where the remaining work goes.

**The memory already holds almost everyone it fails to report.** Of the 26,996 people stage 3 does not cover at 0.3, a live slot
sits on **25,778 (95.5%)**, carrying a median value of **0.986**, and that slot is coasting for 12,843 of them. Meanwhile the
memory uses a median of **24 slots of 256** (p99 84, max 107). **So spare capacity and more candidates per frame are not the
lever** -- the slots exist, hold the right positions, and are confident.

**What reporting more of them would cost**, sweeping the coasting threshold:

| coast threshold | people recovered | false positives added per frame | FP per person |
| --- | --- | --- | --- |
| 0.30 (current) | 1,926 | 0.114 | 3.0 |
| 0.20 | 4,602 | 0.426 | 4.6 |
| 0.10 | 8,347 | 1.848 | 11.1 |

**The learned head is better than the rule it sits on**, so it is not ignoring the memory: ranking the same reports by the slot's
accumulated value instead recovers 2,946 people at 0.299 false positives per frame (5.1 each) where the head reaches ~3,000 at
about 0.2 (roughly 3 each). Both are expensive, so **coasting cannot be fixed by moving its threshold** -- the head needs to
separate a remembered person from a remembered phantom better than either signal does today.

**Order this implies:** the 26,996 figure is measured at the shared 0.3 threshold, which stage 3 is known to be miscalibrated
against, so calibration (O1) comes first and the recovery pool is re-measured on its result before any coasting work (O2).

## How to state the efficiency claim (2026-09-25)

The framing is **linear-time memory, not quadratic-time attention over a window**. Three things have to be said precisely
or a reader will object:

- **A recurrent update is not the quadratic one.** It is O(1) per step and O(T) over a sequence -- sequential, not quadratic. What
  is quadratic is self-attention over a `T`-frame window, or attention across beams as in Li2Former. Stage 3's selective diagonal
  recurrence is therefore **the mechanism that delivers the claim**, not an exception to it, and calling the design
  "memory without recurrence" would be wrong.
- **What the design avoids** is re-encoding a window every frame. Per-frame work is constant in elapsed time: attention runs over
  `K` slots and `P` candidates, never over history.
- **The one super-linear term is the slot-to-slot exchange**, O(K^2) per frame -- about 65k pairs at 256 slots. It is constant in
  time but quadratic in slot count. E4 measures the cost curve against slot count and E6 ablates the exchange; if E6 is a null,
  the design loses its only quadratic term and the claim becomes cost **linear in slot count and constant per frame**.

## Phase 5: the mechanism, not the choices inside it (2026-09-27)

Four evaluation-only experiments and the first ablation of a learned mechanism. `utils/slot_experiments.py` runs the four;
`utils/score_memory.py` scores a checkpoint from a run that was interrupted.

**How long a memory the model uses (E1).** The memory is emptied every N seconds at evaluation; candidates alone score 77.66%.

| emptied every | 0.5 s | 1 s | 2 s | 5 s | 10 s | 30 s | never |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AP | 79.41 | 80.46 | 81.51 | 82.65 | 83.53 | 83.73 | 83.88 |
| gain over candidates | +1.75 | +2.80 | +3.85 | +4.99 | **+5.87** | +6.07 | +6.22 |

**About 95% of the memory's value is realised by 10 seconds**, and the curve climbs steeply through 2-10 s. This is the
measurement the project's thesis needed: the useful horizon is tens of seconds, far past a 5-frame window (0.15 s) or the coarse
convolution (0.8 s). It also validates `fade_time_s = 10 s`, which is where the curve flattens.

> **Superseded 2026-11-28: there is no crossover.** This section and the jittered-odometry one below were read under a
> perturbation whose rate grew with elapsed time (`CHANGELOG.md`). Re-read rate-true on the same checkpoints, the room
> frame (`a51_b0_short_s2`) reads **83.99 / 83.79 / 83.88 / 84.01 / 84.01%** at 0 / 0.005 / 0.02 / 0.05 / 0.1 m/s with
> 0.5 deg/s of heading, above the sensor frame's flat 82.57% at every rate, and its jittered twin (`a51_s3_drift_s0`)
> **83.16 / 83.01 / 83.03 / 83.13 / 83.16%**: flat, and 0.83 pp below the control everywhere
> (`results/a51_*_odometry_rate.json`). D1's advantage is not conditional on good odometry in the range measured, and
> domain randomisation over drift has nothing to repair. The numbers below are kept as the record of the old reading.

**What the room frame costs when odometry drifts (E2).** Drift is applied to the poses at evaluation; the sensor-frame arm (D1)
never reads them, so it is flat by construction.

| drift | 0 | 0.005 m/s | 0.02 m/s | 0.05 m/s | 0.1 m/s |
| --- | --- | --- | --- | --- | --- |
| room frame AP | 83.88 | 82.96 | 81.25 | 78.27 | 73.10 |
| sensor frame AP | 82.57 | 82.57 | 82.57 | 82.57 | 82.57 |

**The room frame's advantage survives only below roughly 0.01-0.02 m/s of drift**, and inverts above it. FROG's robot moves about
0.5 m/s and wheel odometry typically drifts 1-5% of distance travelled, i.e. 0.005-0.025 m/s, so the crossover sits inside the
realistic range. D1's +1.14 pp is therefore conditional on good odometry. Caveats: the drift here is a smooth wander rather than a
random walk, the two curves are different trained models, and the room-frame model never saw drift in training -- training with
jittered poses is the obvious repair and is untried.

**Where the gain sits by crowd size (E3).**

| people per frame | 0-1 | 2-3 | 4-5 | 6+ |
| --- | --- | --- | --- | --- |
| frames | 1,823 | 4,748 | 2,370 | 1,093 |
| candidates AP | 65.21 | 80.83 | 80.12 | 80.71 |
| memory AP | 71.44 | 86.70 | 86.25 | 87.34 |
| gain | +6.22 | +5.87 | +6.13 | **+6.62** |

The gain is largest in the most crowded frames and nearly as large when almost nobody is present. **Memory helps roughly
everywhere**, which is a weaker claim than "memory pays in crowds" and the one the data supports.

**Cost against slot count (E4).** 4.37 / 4.37 / 4.32 / 4.37 / 4.46 ms per frame at 64 / 128 / 256 / 512 / 720 slots: **11x the
slots for 2% of the time**. The O(K^2) exchange is invisible at these sizes on this GPU; on a weaker embedded part it may not be.

**The slot-to-slot exchange earns nothing (E6).** Removing it: AP 83.58 against B0's 83.34, recall at matched false positives 92.63
against 92.47 -- both inside the bars -- while **coasting precision rises to 37.35% (+11.9, its bar is 8.19)**, 66,560 parameters
disappear, per-frame time falls 9% (3.93 ms) and GPU memory 40% (3.2 against 5.3 GiB). One seed, and the checkpoint comes from the
epoch where the run was interrupted, so the arm is slightly under-trained -- which makes the null more convincing, not less.
**Dropping the exchange removes the design's only super-linear term at no measurable accuracy cost.**

**The learned slot state is the mechanism, and it is the only ablation that has ever cost anything (E10, two seeds,
2026-09-29/10-01).** Removing the state entirely -- no recurrence, no `spawn`/`update`/`recall`, the rescoring head reading a
candidate and the bookkeeping statistics of the slot matched to it -- costs on every metric, and clears its bar on three of four.

| | B0 mean (3 seeds) | E10 (2 seeds) | per seed | delta | 3 sigma bar | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| test AP | 83.34 | 81.94 | 81.84 / 82.04 | **-1.40** | 1.45 | **inside the bar** |
| AP at 0.3 m | 81.68 | 80.38 | 80.26 / 80.51 | -1.30 | 1.29 | clears, just |
| recall at matched FP | 92.47 | **90.87** | 90.80 / 90.94 | **-1.60** | 0.86 | clears, 1.9x |
| coasting precision | 25.43 | **11.63** | 11.35 / 11.90 | **-13.80** | 8.19 | clears, 1.7x |
| parameters | 306,443 | **55,691** | -- | -82% | -- | |
| ms per frame | ~4.5 | **2.69** | 2.70 / 2.67 | -40% | -- | |

**The second seed moved the headline metric inside its bar, and that is recorded rather than worked around.** At one seed AP read
-1.50 against a 1.45 bar; the second seed's 82.04 pulled the mean to -1.40. AGENTS.md makes wp-AUC at 0.5 m lead any accuracy
answer, so the honest headline is now **three of four metrics clear, and AP does not**.

**Where the uncertainty actually sits.** E10's two seeds agree to 0.20 pp on AP, far tighter than B0's own three (sd 0.48). The
bar is three times *the control's* standard deviation, so what limits this comparison is the control's spread, not the arm's.
**The pre-registered screening rule does not say what to do with a multi-seed arm** -- it was written for one-seed screening
against a three-seed control -- and choosing a two-sample statistic now, after seeing the result, would be picking the test that
gives the answer we want. So the recorded verdict stays the pre-registered one. If a two-sample reading is wanted, it should be
pre-registered before any further seed is run.

**What it settles.** `docs/RESEARCH.md` section 9.2 lists three things separating this design from a tracker with a learned scorer, and
"the slot state is learned, not hand-coded" was the weak one, resting only on D3's 0.90 pp, which sits inside its bar. It is now
much the strongest: without the state the arm loses more than any other arm has ever lost, on all four metrics at once, and past
its bar on three. Recall at matched false positives, at 1.9x its bar, and coasting precision, at 1.7x, carry the claim -- not AP.

**Where the state earns it.** Coasting precision collapsing by 14 pp -- to less than half the control -- says where. Coasting is
exactly the case with no current measurement, so nothing but the carried state can distinguish a person who is genuinely occluded
from a slot that is merely stale. Bookkeeping alone cannot, and the AP and recall losses follow from that.

**What it costs to keep.** 250,752 parameters and about 1.8 ms per frame, for +1.50 pp AP, +1.67 pp recall at matched false
positives and +14.08 pp coasting precision. Contrast E6 and E7, which remove attention for nothing: the state is not where this
architecture is over-built. **E13 should therefore propose E6+E7, not E10.**

One seed, run uninterrupted, against a three-seed control. The effect is large enough relative to the bars that a second seed
would sharpen rather than decide it.

**Both attention mechanisms are free to remove, at three seeds (E13 / E6+E7, 2026-09-30).** `--no-exchange --no-learned-match`
leaves a rule-based association, a learned per-slot recurrence and the rescoring head: 173,579 parameters against 306,443.

| metric | B0 mean (sd) | E6+E7 mean (sd) | delta | 3 sigma bar | verdict |
| --- | --- | --- | --- | --- | --- |
| test AP | 83.34 (0.48) | 83.86 (0.32) | +0.53 | 1.45 | ties |
| AP at 0.3 m | 81.68 (0.43) | 82.14 (0.35) | +0.46 | 1.29 | ties |
| recall at matched FP | 92.47 (0.29) | 93.16 (0.70) | +0.68 | 0.86 | ties |
| coasting precision | 25.43 (2.73) | 29.81 (0.56) | +4.38 | 8.19 | ties |
| parameters | 306,443 | **173,579** | **-43%** | -- | |
| ms per frame | 4.53 | **3.72** | **-18%** | -- | |

Per-seed AP 83.91 / 84.15 / 83.52. **Nothing clears in either direction**, which is the result E13 wanted: the simplification
costs nothing measurable and every point estimate is slightly *above* the control. Note that the third seed matters -- at two
seeds recall at matched false positives read +1.08 and cleared its 0.86 bar; seed 2's 92.36 pulled the mean to +0.68 and inside
it. A two-seed reading of the tightest-barred metric was wrong, exactly the failure the three-seed protocol exists to prevent.

**Read E10 and E13 together.** They are the same experiment run in opposite directions, and they separate the architecture
cleanly: the memory's **state** is load-bearing (removing it clears every bar downward), its **attention** is not (removing both
mechanisms clears nothing in either direction). The architecture to propose is E6+E7 -- 43% fewer parameters, 18% faster, no
measurable cost -- with the full model as the ablation rather than the reverse.

**How much headroom feedback into stage 2 has at all (2026-09-30, no training).** `memory_diagnosis.py --recovery` now splits
the memory's misses by whether stage 2 produced **any** candidate near the person, at any score. Where one exists, rescoring can
raise it and feedback is not needed; where none exists, no rescoring invents one, and only feedback -- or a coasting report --
can reach that person. On B0 seed 0, FROG test, threshold 0.3:

| | people | share |
| --- | --- | --- |
| annotated people | 153,655 | |
| covered by stage 3 | 129,755 | 84.4% |
| missed **with** a candidate rescoring could raise | 19,832 | 83.0% of misses |
| missed with **no candidate at all** | 4,068 | 17.0% of misses |
| ... of those, a live slot holds the person | **2,930** | **1.91% of all people** |
| ... of those, the slot is already coasting | 2,930 | all of them |

**So the ceiling on what feedback can do that nothing else can is +1.91 pp of recall**, and it is reached only by converting
every one of those 2,930 into a detection with no false positives. Every one of them is already held by a coasting slot, so
feedback finds nobody the memory does not already have -- its unique value would be turning a coasted slot position into a
scan-localised detection, and possibly at better precision than the coasting head manages.

**Beyond that pool, feedback can only duplicate rescoring.** It could improve the 19,832 by giving stage 2 better features, but
that is the job rescoring already does, one operation before the loss instead of five. Which is also why the E12 runs found
nothing to learn: for 83% of the misses the gradient has a shorter path to the same improvement.

**Read with E12's capacity measurement**, this says the feedback path was both under-built (0.02-0.045% of the bottleneck) *and*
aimed at a small target (1.91 pp). Fixing the first is cheap; the second bounds the reward.

**Free-space evidence does not fix coasting precision (S2, one seed, 2026-10-01).** Each slot was told how much further the laser
reached than the slot claims to be -- negative where something is in front of it, positive where the beam passed through its own
position and found nothing, which is direct evidence against it. The feature is real and verified; the result is a null.

| | B0 mean (3 seeds) | E6+E7 (3 seeds) | S2, visibility (1 seed) | vs B0 | 3 sigma bar | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| test AP | 83.34 | 83.86 | 83.58 | +0.24 | 1.45 | ns |
| AP at 0.3 m | 81.68 | 82.14 | 81.92 | +0.24 | 1.29 | ns |
| recall at matched FP | 92.47 | 93.16 | 92.58 | +0.10 | 0.86 | ns |
| **coasting precision** | 25.43 | 29.81 | **27.38** | **+1.95** | 8.19 | **ns** |
| coasting reports per frame | 0.176 | 0.237 | **0.074** | **-58%** | -- | |

**At the shared threshold the head looks merely more conservative** -- the matched-rate sweep below shows it is also more
discriminating, so read both. It reports 58% fewer coasting
detections for 1.95 pp more precision. A genuinely better ranking would buy far more precision than that at less than half the
volume -- keeping only the best half of a well-ordered list raises precision sharply. Instead the whole model shifted down:
precision at the shared 0.3 threshold rose to 70.3% with false positives at 1.087 against B0's ~1.6, and false negatives rose to
0.495. That is a calibration shift, not a discrimination gain, and `recall at matched FP` -- which removes calibration from the
comparison -- is flat at +0.10.

**The matched-rate comparison, done 2026-10-02, corrects the paragraph above: the head *is* more discriminating.** Comparing at
a fixed 0.3 threshold was the wrong comparison. Sweeping the coasting threshold and reading people recovered against the false
positives that recovery costs:

| false positives added per frame | 0.05 | 0.26 | 1.10 | 3.35 | 25.1 |
| --- | --- | --- | --- | --- | --- |
| S2 recovers | 978 | 3,288 | 6,904 | 9,250 | 12,379 |
| B0 recovers, interpolated to the same cost | 1,040 | 2,975 | 6,113 | 8,525 | 11,658 |
| S2 / B0 | 0.94 | **1.11** | **1.13** | **1.08** | **1.06** |

**At matched cost the free-space feature recovers 6-13% more people**, everywhere except the cheapest point. So "conservative,
not discriminating" was half right and half wrong: it is both. The ranking improved.

**It still buys nothing end to end, and that is the result that governs.** S2's candidates-plus-rescoring stage covers **2,240
fewer** people than B0 before coasting begins, so total coverage at every matched cost is 1,400-2,300 people *worse*. Part of
that is the shared 0.3 threshold being miscalibrated for both models, which is exactly why the operating-point metric exists --
and recall at each model's own matched-false-positive point is **92.58 against 92.47, flat**. **A better coasting ranking does
not reach the end of the pipeline, because coasting contributes a small share of total coverage.**

**Timing cleared, and the first measurement was wrong.** 7.76 ms per frame was measured while the host was loaded enough to
stretch training epochs from 677 s to 970 s. Re-timed on a quiet machine: **4.74 ms at 256 slots** (4.86 / 4.81 / 4.74 / 4.92 /
5.21 at 64 / 128 / 256 / 512 / 720), against B0's 4.37. **The feature costs about 0.4 ms, not 3.2**, and the curve stays flat in
slot count. Never quote a timing taken beside other work.

**Why it may have failed, for whatever comes next.** The information may already be reachable without it -- a slot's learned
state sees the pattern of candidate matches over time, from which "currently occluded" is partly inferable, which would make the
explicit feature redundant exactly as the feedback prior was. Or the question coasting actually fails is not "is this position
occluded" but "was this remembered object ever a person", which free space cannot answer.

> **Superseded 2026-11-28** (the drift section above): rate-true, the control has no collapse to flatten, and this twin reads 0.83 pp below it at every drift.

**Training with jittered odometry flattens the room frame's collapse, but does not remove D1's caveat (S3 / E11, one seed,
2026-10-02).** Drift was applied during training at a rate drawn **per stream and redrawn each chunk**, uniform over
`[0, 0.05] m/s` plus `2 deg/s` of heading -- domain randomisation rather than one fixed rate. Then E2's sweep was re-run on it.

| room-frame AP at drift | 0 | 0.005 | 0.020 | 0.050 | 0.100 |
| --- | --- | --- | --- | --- | --- |
| B0, trained on clean odometry (E2) | 83.88 | 82.96 | 81.25 | 78.27 | 73.10 |
| **S3, trained with jitter** | 83.50 | 82.77 | 81.59 | **80.02** | **77.44** |
| delta | -0.38 | -0.19 | +0.34 | **+1.75** | **+4.34** |

**It works where it was worst and costs nothing where it was best.** The penalty at 0.1 m/s falls from 10.78 pp to 6.06 pp, and
zero-drift AP gives up 0.38 pp, well inside its 1.45 bar. On clean test odometry S3 is indistinguishable from the control on
every barred metric: AP 83.50 (+0.16), AP at 0.3 m 81.76 (+0.07), recall at matched FP 93.09 (+0.61), coasting precision 29.04
(+3.61). **So the robustness is free.**

**What it does not do is move the crossover.** Within this sweep the sensor frame is flat at 82.03, so S3's room frame wins
below roughly **0.015 m/s** and loses above it -- essentially where B0's crossover already sat. Domain randomisation reduced the
*size* of the penalty beyond the crossover, not the existence of one. **D1's conditional claim therefore stands**, and the
write-up must keep it: room coordinates win on good odometry, and a deployment with drift past ~0.02 m/s should prefer the
sensor frame.

**Two provenance notes, because they limit what may be compared.** The sensor-frame baseline differs between the two sweeps
(82.03 here against E2's 82.57), so the sensor arm must have used a different D1 checkpoint; **compare room against room, and
take any crossover from within a single sweep**. And `slot_experiments.py odometry` writes a fixed path, so this run
**overwrote E2's `a51_odometry.json`** -- E2's numbers survive only in `results/a51_odometry.log`, and the script should take an
output path.

## The ladder against the tracking literature (2026-10-03)

The question every tracking reviewer asks -- is the memory more than a tracker with a confidence rule? -- answered on identical
candidates, every classical setting tuned on val and scored on test once. Full tables, intervals and the scored predictions are in
[`experiments/2026-09-tracking-claims.md`](experiments/2026-09-tracking-claims.md).

| what reads the candidates | test AP | recall at matched FP |
| --- | --- | --- |
| nothing | 77.66 | 88.80 |
| SORT / ByteTrack as published | 77.40 / 76.49 | 88.52 / 88.83 |
| the memory's own bookkeeping, its value used as the score (E15) | 69.51 | 89.77 |
| ByteTrack + CBMOT, tuned (E14) | 80.96 | 92.17 |
| a learned scorer on the bookkeeping, no state (E10, 2 seeds) | 81.94 | 90.88 |
| learned state, no attention (E13, 3 seeds) | **83.86** | **93.16** |

**On the adopted recipe (2026-10-09; `experiments/2026-09-tracking-claims.md` has the table):** candidates 82.19%, E14 83.51%, E13 85.87%, recall at matched FP 94.13 / 95.56 / 95.47%. The rule now recovers about a third of the memory's gain (+1.32 of +3.68), the learned state the rest (+2.36, every seed above zero); the edge over the rule is still occluded people (+3.4), a trajectory's first 0.5 s (+3.4) and people beyond 8 m (+3.2), but it is paid for with visible and standing ones, so at one false-positive rate the two tie. The paragraphs below are the old recipe's.

**What it settles.** A rule that raises a detection's score from its track's confidence recovers about half the memory's gain
(+3.30 of +6.20 pp) -- but only with a confidence decay, without which persistent phantoms saturate exactly as people do. The
learned state supplies the other +2.90, and its edge over the rule concentrates where a rule has nothing to go on: mostly occluded
people (+2.9 pp recall at matched FP over the rule, against +0.8 for visible ones) and a trajectory's first half second (+3.0,
where the rule's confirmation costs it 0.9 pp against the bare candidates). A learned scorer without state sits only ~1 pp above
the tuned rule, so the state, not learning per se, is what the memory adds.

**What it costs the story.** The value rule, used directly as a score, is worse than nothing (69.51%): below `gain = 1` it can
demote a confident detection to a young slot's value. It is fine as bookkeeping and wrong as a score, which is one more reason the
learned head reads it as an input rather than reporting it.

**What it found on the way (2026-10-05): the memory double-reports.** At matched false positives E13 puts a second detection within
0.5 m of 12-15% of people, B0 8-12%, E10 5%, against the candidates' 1.7%. FROG's 2,254 duplicate test labels reward exactly that
(`data-model.md`), which is why the memory "found" 39% of them; without the copies E13's margin over E14 is +2.71 rather than +2.90,
still above zero at every seed. Everywhere else a double report is a false positive, and stage 3 has no merge step. **It needs
none** (same day): the two detections sit a median 0.32 m apart, mostly a candidate with a coasting slot beside it, so a merge
radius large enough to catch them removes close neighbours too, and val picks no radius or a negligible one. They rank low enough
that even an oracle removing every redundant detection buys only +0.4-0.55 pp, about what it buys the tuned tracker
(`rejected-ideas.md`).

**The value rule's two hand-set constants are close to what the loss chooses (D4, one seed, 2026-10-11).** `manage_slots` runs
under `@no_grad`, so its constants were never trained: a matched slot's value climbs at `gain` = 0.1 and an unmatched slot's
fades to the floor over `fade_time_s` = 10 s, after which it retires. `step3a --learn-value` makes exactly those two numbers
parameters -- the discrete decisions stay under `no_grad` and only the value the network *reads* is recomputed with gradient --
and trains them from the hand-set values. Measured on the adopted recipe, against E13's three-seed control:

| | control (3 seeds) | D4 (1 seed) | delta | bar | reading |
| --- | --- | --- | --- | --- | --- |
| test AP | 85.87 | **86.73** | +0.86 | 1.32 | inside |
| AP at 0.3 m | 84.68 | **85.65** | +0.97 | 1.62 | inside |
| recall at matched false positives | 95.47 | **95.99** | +0.52 | 2.37 | inside |

**What the loss did with them:** `gain` **0.100 -> 0.085** and `fade_time_s` **10.0 -> 8.94 s**, a move of 15% and 11% from where
they were set by hand. **That is the answer the write-up needs.** Asked "why 0.1 and 10 seconds?", it can now say that training
those constants from those values moves them by about a tenth and buys nothing outside the noise bar -- the hand-setting is
defended by measurement rather than by assertion. Two parameters, 3.97 ms per frame, unchanged.

**It is also the only arm whose deltas are positive on all three bars at once**, so if the +0.86 is ever to be claimed it
needs a second and third seed; one seed inside the bar is not a result, and this one is reported as a null with a direction.

**Three independent measurements now agree on the memory's horizon.** The learned fade time lands at **8.94 s**; D3's fixed
decay was tried at **8 s** and cost only 0.90 pp; and E1's reset sweep puts 94% of the memory's gain inside **10 s**. The 10 s
in `SlotRules` is not a tuned number and never was, which is why their agreement is worth stating.

**E1's reset sweep, re-run on the adopted recipe (2026-10-11).** The "strictly benefits from ordered time"
criterion had borrowed its evidence from B0's superseded backbone, where the memory was worth +6.22 pp. On the adopted recipe:

| memory emptied every | 0.5 s | 1 s | 2 s | 5 s | 10 s | 30 s | never |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test AP | 83.16 | 83.79 | 84.63 | 85.64 | 86.11 | 86.25 | **86.35** |
| recall at matched false positives | 94.02 | 94.48 | 94.93 | 95.35 | 95.71 | 95.93 | **96.00** |

Candidates score 82.22, so the memory is worth +4.13 pp and **+3.19 of that needs history older than half a second** -- 77% of
the gain. 83% of it is reached by 5 s and 94% by 10 s, the same shape B0 showed. **The criterion passes by about six times**
`SpaceTimeCNN`'s 0.5 pp shuffle penalty, where B0's backbone gave nine; the margin narrowed with the better stage 2, as
everything about the memory has, and the claim stands on the model being proposed rather than on a superseded one.

## What only the memory can do, and where the shrinking gain has to stop

**Measured 2026-10-11 from runs already on disk (`utils/memory_headroom.py`). This is the design's biggest exposure
and it needed a number rather than a hope.**

**The gain falls as stage 2 improves, and a straight line puts zero at 90.6%.**

| stage 3 trained on | candidates | memory | gain |
| --- | --- | --- | --- |
| B0, the no-temporal backbone (3 seeds) | 77.66 | 83.34 | **+5.68** |
| the adopted recipe (3 seeds) | 82.19 | 85.87 | **+3.69** |
| the adopted recipe *plus* stage 2's coarse convolution (3 seeds) | 82.25 | 85.01 | **+2.76** |

Two readings, and the second is the one that matters. The first: 2 pp of gain per 4.5 pp of stage-2 improvement, reaching zero
at candidates of **90.6% AP** -- which is not far away. The second: the third row has the *same* candidate quality as the second
and a gain **0.93 pp lower**, because that stage 2 reads time itself. **The memory is partly redundant with any temporal
mechanism, not only with a better spatial one**, which is the coarse convolution's conclusion arrived at from a different direction.

**A flawless single-frame detector would reach 99.04% recall.** A person whose own returns are blocked is not in the scan, so
no static detector can find them however good it gets; everyone else is in principle available. The occlusion strata measure
the split, pooled over three seeds, at each model's own matched false-positive rate:

| stratum | people | share | candidates | memory | gain | contributes to the total |
| --- | --- | --- | --- | --- | --- | --- |
| visible | 134,585 | 87.6% | 95.7% | 96.4% | +0.7 | **+0.63 pp** |
| partly occluded | 17,589 | 11.4% | 84.3% | 89.5% | +5.1 | **+0.59 pp** |
| mostly occluded | 1,481 | **1.0%** | 66.9% | 78.3% | **+11.5** | **+0.11 pp** |

**So 92% of the memory's recall gain is on people a better static detector could also have found**, and the irreplaceable 8%
is worth **+0.11 pp**. The whole occlusion-only prize -- recovering *every* mostly-occluded person the candidates miss -- is
**0.32 pp of recall**, of which the memory already takes a third and 0.21 pp is left for a perfect one.

**What this does and does not say.**

- **It does not say the memory is worth little.** Its AP gain is **+3.69 pp** against a recall gain of 1.33, so most of what it
  buys is *ranking*, which this table does not measure: it moves the whole precision-recall curve, as GOSPA agrees (0.454
  against the candidates' 0.492). The phantom cut on person-free frames, 2.62 to 0.74 per frame, is the same story at a fixed
  operating point.
- **It does say the recall argument is nearly spent.** A paper that claims the memory *finds people a detector cannot* has
  about a third of a percentage point to claim, and should say so.
- **What no single-frame detector provides at any quality is identity.** It cannot say that this detection is the same person as
  the last frame's, which is what the tracking metrics score and what a follow-me behaviour consumes. That is a capability
  rather than an accuracy delta, and it is the claim that does not erode as stage 2 improves.
- **The comparison that matters is against achievable detectors, not perfect ones.** Nobody has a 99%-recall single-frame
  detector on this data; the best published is 69.6% and ours is 82.2%. The honest framing is that the memory delivers its gain
  on top of the best stage 2 we can train, and that the margin has shrunk twice already as that stage 2 improved.

## What is not established

- **D2, D3, O1, O2, T1 and T2 each rest on one seed**, and none crosses the screening threshold; D1 has three. The memory as a
  whole is well supported, and so now are the two decisions that matter most -- the learned state (E10) and the removal of both
  attention mechanisms (E13, three seeds) -- but the smaller internal choices are single-seed screening and must be reported as
  that, not as results. **D3 matters most of the six**: a fixed 8 s decay costs 0.90 pp, inside its bar, so "the per-slot decay
  is learned" is currently unsupported even though E10 proves the state as a whole is load-bearing.
- **The occlusion gain is measured, but no input that knows about occlusion has helped yet**: E20 puts the memory's largest
  gain, and its largest edge over a tuned tracker, on occluded people, while the free-space input improved coasting's ranking
  and nothing end to end.
- ~~**The calibration metrics have no noise estimate**~~ -- **superseded by E9, 2026-09-25**: recall at matched false positives
  has sd 0.29 (bar 0.86) and coasting precision sd 2.73 (bar 8.19) over B0's three seeds. Re-judged against those, T1's recall
  gain (+0.88) clears and its coasting gain (+6.72) does not.
- **Coarse convolutions were excluded throughout**, so nothing here says how the slots interact with a temporal stage 2; that is
  The coarse convolution's question, answered 2026-10-08: on the new recipe the memory adds +3.3 to +4.1 pp over a no-temporal stage 2 and +2.4 to +3.0 over a coarse one, ending 85.87% against 85.01%, so the convolution is dropped.
- **Only FROG.** DROW and JRDB are still to come.
- **The oracle bound is an interpolation bound, not an achievable target**: it assumes a perfect decision about when to bridge a gap, which is exactly what stage 3 has to learn.
