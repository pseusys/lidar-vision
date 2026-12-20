# TODO — work queue, tiered by when it can happen

**Open work only.**
Settled decisions live in [`CHANGELOG.md`](CHANGELOG.md) for what was done, and in [`memory/rejected-ideas.md`](memory/rejected-ideas.md) for what was deliberately not done, both with the evidence.

Every item states **What / How / Why** so a future agent can act on it cold, without reconstructing the reasoning.

## The tiers

| Tier | Meaning |
| --- | --- |
| ⚠️ NOT DEPLOYED | State, not work. What is in the repo but inert on the robot. |
| §A NOW | Actionable this session or in the next few days. |
| §B UPON A FULL RETRAIN SWEEP | Held deliberately — batched behind the next multi-checkpoint retrain, since each one costs real GPU time. |
| §C BLOCKED | Cannot progress by effort. Waiting on elapsed time, or on data nobody has yet. |
| §D LATER | Unblocked and understood, just not worth the cycles now. |
| §E PROJECT EVOLUTION | Direction changes, not tasks. Needs a decision before it becomes work. |

Started 2026-09-08, alongside the documentation-layout migration.

---

## ⚠️ In the repo but NOT deployed

No merged change currently has a different effect on the robot than what's already running: the DR-SPAAM cutout-normalization fix (`CHANGELOG.md`) doesn't touch `DrowDetector`'s own preprocessing (it's a no-op at DROW's own `window_depth=1.0`), and none of the odometry, tracker, or full-scan-architecture work is wired into any ROS node at all — `deploy/takheliped/nodes/drow_detector.py` only ever runs the original `DrowDetector`.
That's a structural gap, not a pending deploy — see §E below.

| Change | File | Production effect when deployed |
| --- | --- | --- |
| *(none currently queued)* | — | — |

---

## §A NOW

### The open register

**This is the whole of the open work.** Every row below is something nobody has done yet, and everything further
down §A is an open row's own What / How / Why block. **Revised 2026-11-27, before phase 4** (owner: "make a revision
pass over TODOs and temporary docs to check if everything is done before stage 4"): every row of phases 0-3 is
closed and was deleted once `CHANGELOG.md` carried it, and the four temporary docs were folded into
`docs/ARCHITECTURE.md` and `memory/` and deleted. The revision's entry in `CHANGELOG.md` lists what went where.

**Two numbering series, and they are not interchangeable.** `A<n>` numbers the items opened before 2026-10-10;
a bare `item <n>` numbers the FROG pre-print list of 2026-10-10 and everything added since. **`A37` and `item
37` are different items** and both are cited in `CHANGELOG.md`. Numbers are never reused and never renumbered, so
the gaps a deleted row leaves are deliberate.

**How to read the columns.** *Gate* is what has to land first, `--` for nothing. *Excludes* is what the row is
**not**. *Condition* is the rule that decides the outcome or the trigger that starts it, written down before the
run so a result cannot be read generously afterwards.

#### 0. The pipeline, in phases (owner, 2026-11-17) -- the order of everything below

**This section is the running order.** A row keeps its What / How / Why; this section says when it runs. **A new
experiment goes into the phase it belongs to, after that phase's existing items.**

**The rules (owner, 2026-11-17).**

- **Test at one seed.** Every lever, arm and design in phases 1-2 runs once.
- **No automatic bars.** Nothing in phases 1-2 is gated on another test's result or declared a winner; every test
  runs, and **the owner and the agent decide together in phase 3**, by hand, on the numbers. Seed spreads already
  measured are quoted beside the numbers so phase 3 can read them: DROW stage 2 sd 2.2 pp (binary) and 3.5 pp
  (softmax) over five seeds, DROW whole detector 0.5-2.8 pp between two seeds, FROG whole detector a 0.32 pp range
  over three. A difference only more seeds could decide is ignored, not chased.
- **Multiple seeds only in phase 4**, to finalise and freeze the architecture phase 3 chose.
- **Third-party models: one seed, their published recipe, no bug fixing.** A result far from expectation is left as
  it is where training was never published (Li2Former) or no number exists (LFE on DROW); it is investigated only
  where the authors published documented training scripts, since there a mismatch can mean a bug in how this
  repository reads the dataset (LFE on FROG).
- **The residue runs before phase 5** (owner, 2026-12-14: "I would also prefer to move the residue tasks before the phase 5 tasks, if possible"): its rows sit between phase 4 and phase 5 below.
  A49.a and A48.6 closed 2026-12-15 (`CHANGELOG.md`).
  A32c's port is the agent's next work, but its cost has never been measured -- it stopped at a shape-inference pass over the graph, and its gate is a from-scratch FROG training -- so it does not hold phase 5's GPU queues back, which would otherwise leave the GPU idle for days; A32d.2 waits on A32c, and A49.b on its condition, as before.
- **The rest of phase 5, regrouped** (owner, 2026-12-19, revised the same evening and again 2026-12-20), in this order: (1) row 197's queue to its end -- **done 2026-12-20 17:26**, its cells written up; (2) **Li2Former's probes and runs** (row 159, Sixth-Sense the window way), before the speed session (owner, 2026-12-20: "let's go for Li2Former instead of speed session"); (3) **the speed session, every cell** (rows 137 and 188), **started on the owner's word** once the host is freed for it ("I'll tell you when to start speed measurement"); (4) **every proposed weight collected** -- row 134's archive plus row 188's sub-row seeds -- and whatever else outside git is worth keeping, and row 198's split, each where the host is free; (5) **the write-up**: row 79's citations, the writing, the temporary docs folded and deleted, the unfinished rows parked, the repository ready to present intermediate results; (6) **if time is left**, DROW3 on FROG (row 136), DR-SPAAM on JRDB (row 196), or both. PeTra and ST-Block are parked again (row 195, §4).
- **Phase 5 ends by 2026-12-23** (owner, 2026-12-16: "We should finish the experiments by December 23th-24th morning - I'm going to have to move the computer. The least important ones can be left in TODOs."): row 188's queue, done 2026-12-18 11:45; then the Li2Former probes and one guarded queue (row 192) to a hard stop at 2026-12-22 20:00; the speed session by hand, on the owner's word (2026-12-20); 2026-12-23 for the write-up and re-runs. What does not fit stays here for after the move, and so do rows 195 and 196.
- **A cell an authors' figure can fill ranks below a cell nothing fills** (owner, 2026-12-16), and **keeps that figure, with a remark, even where a run here was tried and failed**; such figures go into the table now, not after a run (`docs/COMPARISON.md`).
- **Phase 5's new third-party runs are conservative** (owner, 2026-12-16): one seed each, under row 192's resource guard, and **an honest skip** -- the cell left with its reason in a footnote -- where a run does not fit the host or the calendar.
- **Phase 5's table designed with the owner 2026-12-10** (`docs/COMPARISON.md`): rows the datasets, sub-rows this project's own splits, columns the detectors compared; each cell accuracy, deviation, CPU and GPU speed; this project's column on every row and sub-row, the others on rows only, an authors' figure footnoted as not directly comparable.
- **Phase 5 is designed with the owner after phase 4** (owner, 2026-11-25): what each third-party run measures and how
  is settled then, not before. The network limit no longer applies (LFE's TensorFlow install may proceed), and the
  heavy candidate caches may be deleted once phase 4 is done.
- **Phase 4 is designed with the owner first** (owner, 2026-11-25): the seed counts, what is reported and how, and which
  weights are published.
- **Everything before phase 3 runs now** (owner, 2026-11-19): every experiment that can still shape the final design, its parameters or its optional parts, and every number the article needs **except the final multi-seed numbers** of phase 4 -- so phase 5's one-seed third-party items run alongside phases 1-2, not after phase 4.

**Phases 0-3 are done** (`CHANGELOG.md`, 2026-11-18 to 2026-11-27). Phase 3 decided, with the owner:

- every plug-in is off by default and switched on per dataset by a measured property (`docs/ARCHITECTURE.md` section
  4.1): the per-beam norm, kernel 5 and a wall augmentation where test places are unseen in training, the softmax head
  where the dataset annotates person-like classes, circular padding on full circles;
- the featureless out-of-fold memory at 64 slots on every dataset, FROG included;
- the merge radius per class, chosen on val;
- Sixth-Sense as a fourth dataset: JRDB's recipe trained on the camera's crop and read on the wrapped full circle
  (section 6.5);
- the identity gallery as the identity layer (section 3);
- not adopted: adaptive focusing, batch-wise attention, the metric field and the coarse temporal convolution, which
  stay as plug-ins, off; online adaptation and the appearance embedding, dropped (`memory/rejected-ideas.md`).

| phase | id | what | GPU | agent | state |
| --- | --- | --- | ---: | ---: | --- |
| **4. finalise, multi-seed** | 134 | **the chosen architecture on every dataset** -- **gate (owner, 2026-11-25): notify the owner before it starts** -- **started 2026-11-30 on the owner's go** ("if there's nothing to act on, let's start phase 4"), after a last pass over TODO and its loose ends found nothing open but the gate, now the full suite less the one flaky GPU test as every other queue's (`queue_phase4.GATE`) -- approved 2026-11-26, then held for the pre-phase-4 work the owner added the same day (Sixth-Sense, adaptation, identity), all closed 2026-11-27: **it starts on the owner's go**; DROW also reports **per-class and agnostic** numbers, DROW3's way: per class from the joint decode at the fixed radii (0.5 / 1.0 / 1.2 m), and agnostic as DROW's "any object" -- the summed class probability decoded at 0.5 m and scored against every label whatever its class (owner, 2026-11-26) -- at stage 2 for every DROW seed; the inclusive memory is reported as a plug-in **at its one seed** (owner), with the frozen recipe per dataset written out; every seed retrains its own fold networks (0.2-0.4 h each). **Designed with the owner 2026-11-25**: (1) seeds FROG 3, DROW 5, **JRDB 3** (owner, 2026-11-26: two more can be added later at the same cost), **Sixth-Sense 3** (owner, 2026-11-27: seeds 1-2 trained as seed 0, each read on the crop, on the wrapped full circle and inside the camera's window, `queue_phase4.sixth_sense_readings`; JRDB's recipe, which the frozen FROG stage 2 trails by 6.0 pp end to end -- **approved by the owner 2026-11-27, the queue unchanged**) -- FROG's sd of 0.17 pp makes 3 enough; (2) reported as mean +- sd over seeds with every seed in an appendix, never the best seed: person AP at 0.5 m (the headline) and 0.3 m, peak F1, EER, stage 2 alone against the whole detector, DROW's wheelchair and walker AP, **CPU ms/frame (median, p99, split by phase) against each dataset's scan period, and the GPU's beside it** (the owner asked for it back; the CPU still decides; each CPU round also times Sixth-Sense's released model), parameter counts, phantoms per person-free frame and the calibrated operating point; (3) the second partitions at **one seed each**, FROG `balanced` and DROW `geometry-balanced`, under the final recipe **and reported with the same numbers as `official`** (owner: the same recipe, so DROW's densified bursts are built for `geometry-balanced` as `geometry-balanced-densified`; the same readings: calibration, the scoring pass, FROG's phantoms, CPU and GPU latency); (4) weights: every seed's stage 2 + stage 3 pair as `safetensors` plus a JSON config, with a loader, the median-val seed marked as recommended, collected into a directory and an archive -- **not published until each dataset's licence is checked**. **DROW drops the 45-epoch floor** (owner confirmed 2026-11-25: it changed nothing on DROW); JRDB keeps it. Seed 0 of each dataset is the run already on file where its recipe is the frozen one, so each dataset needs its further seeds. **Re-estimated 2026-11-25 with the out-of-fold recipe**: FROG seeds 1-2, ~7-8 h each (two fold networks, their candidate caches, a 5.2 h stage 3), plus each seed's calibration and phantom column, ~18-20 h; DROW seeds 1-4, ~6-7 h each (combined stage 2, two day folds, ~2.5 h of decoding, a ~2 h stage 3), ~26 h; JRDB seeds 1-4, ~3.5-4 h each with the floor, ~15 h; `geometry-balanced` DROW stage 2 at 2, ~1 h; one matched CPU sweep per dataset on an idle host, ~3 h; **revised 2026-11-25 with the owner's second-partition answer**: FROG `balanced` and DROW `geometry-balanced-densified` at one seed each, the whole detector with its fold networks, ~7 h each, and their readings, plus the GPU sweep beside the CPU one, ~2 h; **Sixth-Sense added 2026-11-27**: seeds 1-2 at ~1.5 h each and their readings, ~4 h. **The identity gallery added 2026-11-27 (owner)**: JRDB's three seeds replayed by `identity_replay.py`, IDF1, ID switches and time on target with the gallery chosen on each seed's val, so IDF1 gets a seed spread, minutes a seed. | ~80-85 h | -- | **the queue done 2026-12-03** (`CHANGELOG.md`, every dataset's mean +- sd and the matched speed sweep); **open: the weights export (4)**, which no job produced -- **collected into a ZIP archive once exported** (owner, 2026-12-04), DROW's second partition the `balanced` pair once item 180 has trained it; **the licences, read 2026-12-04**: DROW CC BY-NC-SA 3.0 (its authors' README), JRDB CC BY-NC-SA 3.0 (a secondary source; Monash's own terms to read), Sixth-Sense CC BY 4.0 (the Zenodo record's Rights field), FROG none stated on its dataset page (its benchmark repository not yet read) -- so weights trained on DROW or JRDB would carry NC-SA, and FROG's need its authors' word before anything is published; the ZIP stays local until then; **(4) exported 2026-12-10** (`export_weights.py --all --zip`; `CHANGELOG.md`, "Phase 4's weights exported"): 16 pairs in `weights_archive/phase4-2026-12-10/` and its 57 MB ZIP, every tensor identical to its checkpoint, no config naming the machine; **DROW's group re-exported 2026-12-15 with the range paste** (`CHANGELOG.md`, "Range paste over DROW's five whole-detector seeds"): `weights_archive/phase4-2026-12-15/` and its ZIP, seed 4 recommended, every other group byte for byte the 2026-12-10 export's; **left**: publishing, on the licences |
| **residue, before phase 5** (owner, 2026-12-14) | A32c, A32d.2 | LFE's PyTorch port and LFE-PPN's mislocalisation at 0.3 m on FROG -- investigated, since FROG's training is published | -- | open; 103 closed 2026-12-11 | agreed; the agent's next work, its cost not measured, so it does not hold phase 5's GPU queues back |
| **5. third party, one seed each** | 136 | **DROW3's cutout retrained on FROG, replicating the FROG authors' run** -- 97's last cell: FROG's published `T=1` is 73.9%; how (owner, 2026-12-16: "Ideally, we should replicate the FROG authors experiment"): their protocol as `memory/performance-log.md` records it -- `T=1` on DR-SPAAM's code path, 5 epochs at batch 8 (~67,700 minibatches) on the 108,356 `split == 0` frames, last weights -- so no frame stride; its cutout cache is ~19 GB at 120k frames, cached on disk or `--no-frame-cache` | ~8 h, estimated from DROW3's JRDB epochs at ~4x the cutouts | ½ day | agreed; **lowered 2026-12-16** (owner: "since we have authors' figures for this cell, let's lower its priority"): the authors' 73.9% fills the cell and stays in it whatever the run reads; last in row 192's queue; **last of phase 5, if time is left after Li2Former's probes** (owner, 2026-12-19) |
| 5 | 137 | **every third-party detector timed on DROW's and JRDB's own scans** -- why: today's CPU table is FROG's 720 beams only; **on the GPU as well** (owner, 2026-12-10: every cell of the comparison table carries a CPU and a GPU speed, `docs/COMPARISON.md`) | ~3-4 h of code; **~5 h of timing**, ~3.3 h of it windowed DR-SPAAM on the CPU (2.7 s a FROG frame, 1.3 s DROW, 4.5 s JRDB) | -- | **paused 2026-12-13 17:21 at the owner's request, half way through round 1 of the approved re-time** (owner, 2026-12-13: "Yes, le'ts do it", then "Can we stop measuring please for now?"): `results/latency/stock_wheel_2026-12-13/sweep.sh`, run by hand from `utils/`, its log beside it; round 1's TAKHeLiPeD and FROG table are done (stock wheel: TAKHeLiPeD 13.21 ms, p99 19.12; streaming DR-SPAAM 176.29; DROW3 361.74), stopped inside FROG's 300-frame step; **not resumed** (owner, 2026-12-14: "plans approved"): its timing is part of the comparison's one matched speed session at the end of phase 5 (`memory/interpreting-evaluation.md`, "The comparison table's speeds": every CPU row under the stock wheel, TAKHeLiPeD's included, every GPU row under ROCm, two interleaved rounds, every seed), run there whole by `utils/speed_session.py` (committed with row 188, 2026-12-15); the rule-based detector's step goes with row 190, and round 1 of 2026-12-13 is kept as a check on that session only. Why the re-time: the queue's CPU rows are not the answer. The chain ran 05:48-10:27, every job exit 0, results in `results/latency/`. The A/B on the idle host after it (`results/latency/blas_ab_2026-12-13/`, `memory/gotchas.md`) found two causes: (1) **session load** -- FROG's DROW3 reads 318-321 ms by hand at Normal priority, reproducing 2026-10-11's 320.93, against the queue's 447.06 at BelowNormal beside VS Code's C/C++ indexer, which is the rule in `memory/interpreting-evaluation.md` (no latency jobs in a queue) broken by this row's own plan; (2) **`.venv`'s torch does matrix products on a `generic`-target OpenBLAS with 16 uncapped threads** -- streaming DR-SPAAM uses 10.5 cores at `--threads 4` (338 ms; 474 held to 4), while the stock CPU wheel runs it in 175.5 ms on 4 and the whole TAKHeLiPeD in 12.23 ms against 19.94 (DROW3, convolutions only, is 360 against 318). Approved: every CPU row, TAKHeLiPeD's included, re-timed under the stock wheel (`.venv-ort-dml`) as one matched sweep by hand on an idle host, interleaved, two rounds, windowed DR-SPAAM at 300 frames a round (it is 20-100x over every budget, so its precision decides nothing); the GPU and DirectML rows once more in the same session (~15 min), being dispatch-bound and measured in the same loaded morning; the 20-frame smoke passed on every dataset and device, LFE's DROW graphs exported and within 1.8e-6 of Keras on 64 DROW test scans, and windowed DR-SPAAM runs last so it can be dropped without losing the rest. Found on the way: the FROG DR-SPAAM row of 2026-10-11 was `T=5` with untrained weights, not the released `T=10`, and its LFE rows used every core, not 4 threads -- both re-timed here; **the plan approved 2026-12-13** (owner: "Yes, I approve, let's go", then all three recommended options and both extras): how: `cpu_latency.py` gains `--dataset frog|drow|jrdb` (the test split's longest recording, 2,000 frames, JRDB's 900, each against its laser's period, 25 / 78.7 / 66.7 ms), `--device cpu|gpu` (ROCm through torch, synchronised) and a DR-SPAAM streaming row, its outputs named by dataset, device and threads; DROW: DROW3's published `T=5`, DR-SPAAM windowed and streaming, both LFE heads as their DROW-trained Keras models exported to ONNX (tf2onnx in `.venv-lfe`) and timed as the FROG graphs are, the rule-based detector on the CPU; JRDB: DROW3 `T=1` (the retrain) and DR-SPAAM both forms; LFE on the GPU through onnxruntime-directml in its own venv, `.venv`'s CPU runtime untouched; extras: every third-party detector on FROG's scans on the GPU, DR-SPAAM streaming there too, and Sixth-Sense's released model on the GPU; tests first, a 20-frame smoke on each dataset's real scans, then one detached queue on an idle host; **cells added since, which the session does not hold yet** (found 2026-12-18): LFE on JRDB, every third party on Sixth-Sense's circle (`cpu_latency.py` reads FROG, DROW and JRDB only), and Sixth-Sense's model on FROG, DROW and JRDB -- `speed_session.py` and `cpu_latency.py` learn them before the session, tests first, as the owner's minimum before the move holds every speed cell (2026-12-18); **written 2026-12-19 on `phase5-fill`, beside the joined queue** (owner: "Yes, for both proposals"): `cpu_latency.py --dataset sixth-sense` times DROW3, DR-SPAAM and LFE trained on the crop, round the full circle at 100 ms; JRDB gains LFE's two heads; `lfe_to_onnx.py --dataset drow|jrdb|sixth-sense`; `sixth_sense_retrain.py latency` times their network trained on FROG, DROW and JRDB as the released one is timed; the session declares them all. **tested 2026-12-19**: 24 new tests failed on the old scripts, then 257 passed and 2 skipped over the six touched files; with them `train.py` creates `--out`'s directory (DROW3 on Sixth-Sense died for want of it), its test seen failing then passing; **merged into main 2026-12-19 19:20**, the full suite 3,723 passed; LFE's JRDB and Sixth-Sense graphs exported at 19:33, within 9.2e-05 of Keras; **`--smoke` passed at 19:56, all 100 runs**; what is left is the session itself, from 2026-12-22 20:00 on an idle host |
| 5 | 188 | **TAKHeLiPeD's column complete on every sub-row of the comparison table** (owner, 2026-12-10: "our model column should be filled completely on every row and sub-row") -- what is left: the sub-rows' CPU and GPU speeds; how: the comparison's one matched session, `utils/speed_session.py`, which times every seed's memory on every row and sub-row; why: the table's spec, every cell an accuracy, a deviation and both speeds | in the session | -- | **seeds done 2026-12-18 11:45**, every sub-row at three seeds, in `CHANGELOG.md` and `docs/COMPARISON.md`: FROG `balanced` 83.75 +- 0.37%, DROW `balanced` with the paste 75.77 +- 2.84%, Sixth-Sense `balanced` 75.71 +- 1.04% and `geometry-balanced` 79.16 +- 0.56%; only the speeds are left, with the session from 2026-12-22 20:00 |
| 5 | 159 | **Li2Former retrained under its published recipe, on DROW, FROG and JRDB** (proposed 2026-11-26 for DROW, for the phase-5 discussion; FROG and JRDB added 2026-12-16) -- what: the authors' network (`OfficialLi2FormerDetector`) trained as their paper's Section IV-A3 states: Adam, batch 16, 40 epochs, learning rate 1e-4 decayed per iteration to 1e-6, `T=5`, the AFM at alpha 1.5 / delta 0.33; how: one epoch timed and its memory measured first, since batch 1 took 2.09 GiB a frame here and batch 16 may not fit this GPU's ~10.7 GB, in which case the largest batch that fits, stated as the departure; why: the reproduction (48.1% against 76.4%) trained at batch 1 for 12 epochs, where the batched-spatial encoder has no other sample to attend to, so it never trained the mechanism the paper adds -- with the recipe now published, the owner's third-party rule (investigate where training is documented) applies | not measured | ½ day | **agreed 2026-12-14, guarded** (owner: "we should be extra careful with it and we should not proceed with training in case it takes too much memory and/or time"): a probe first, on an idle GPU after row 187's queue -- batch 16 and their recipe for a few hundred iterations, peak GPU and host memory and seconds per iteration measured, nothing kept; **stop conditions confirmed by the owner 2026-12-14** ("Agreed."): batch 16 fits with its peak under 90% of the GPU's memory and 2 GB of host memory left free, and 40 epochs project under 24 h; a smaller batch is never substituted silently -- if batch 16 fails either bar, the probe's numbers go to the owner; **extended 2026-12-16 to FROG and JRDB** (owner: "with same conditions, protection and restrictions applied"), JRDB on its two 2D lasers, the row (owner), both on DROW's recipe, the only one published; one probe per dataset, Sixth-Sense's for row 194 included, on the idle GPU after row 188's queue; **the 24 h bar removed** (owner, 2026-12-16: "after probes we will have estimations for it anyway"): the memory bars stand, the time is row 192's guard -- the probe's projection x1.5, a run starting only if it fits before the hard stop; a dataset failing either is **an honest skip** (owner), its reason footnoted -- FROG's likely is, at 7.5x DROW's frames and 1.6x its beams (~11 h an epoch at the batch-1 rate); DROW's cell keeps the authors' 76.4% whatever the run reads, which would rank it below JRDB and Sixth-Sense, **but it runs first of the Li2Former runs** (owner, 2026-12-16: "Agreed, let's run Li2Former on DROW first"): it is the one check that the network here reproduces the paper, after 48.1% under a recipe not theirs; **its position-encoding cap raised to 1,091 beams 2026-12-18**, JRDB's two lasers, a checkpoint saved under the old 720 still loading (`CHANGELOG.md`); **the probe built 2026-12-18** (`utils/li2former_probe.py`, `CHANGELOG.md`): train.py's own steps at batch 16, the three bars as its verdict, the 40 epochs projected with evaluation; the paper names no weight decay, read as none, for the owner to confirm before the run; **DROW probed 2026-12-18: batch 16 fails at its first step**, out of GPU memory at one process's ~10.75 GiB ceiling (9.55 GiB allocated, 1.10 more refused; the card's own count of 5.85 GiB free is that ceiling's known signature, `memory/gotchas.md`, and was first misread as the host's commit), free commit under its bar too (0.48 GB) -- no rate, no projection, no smaller batch tried; gradient accumulation rejected as a deviation (their backbone's BatchNorm would see 4 scans at a time, and their regression loss averages over the people in the whole batch); **decided 2026-12-18** (owner: "I agree with one exception ... push re-probing Li2Former after we have closed all the strictly-empty ... for the other models"): **re-probed at batch 16 exactly, its activations recomputed in the backward pass instead of stored** -- the same gradients, slower, BatchNorm's running statistics kept from updating twice, tests first proving the gradients and statistics identical; the probe's GPU bar set against one process's ~10.75 GiB, not the card's 15.92; **after every cell no figure fills (ours or published) is closed for the other models**: rows 191, 193 and 194 -- then a run only if its projection x1.5 ends before the hard stop, otherwise an honest skip, the authors' figures kept; **the recomputation written 2026-12-19 on `phase5-fill`, tests first** (`0812bec`, then `62ee516`): each conv layer, each conv block, the backbone's MLP and each encoder layer checkpointed in place, BatchNorm's running statistics restored after a recomputation, `train.py --recompute-activations`, the probe's bar one process's 10.75 GiB -- not yet run, since torch waits for the window queue's end; **estimated peak ~10 GiB on DROW even so**, against the 9.68 GiB bar: one conv activation at batch 16 is 1.10 GiB (36,000 cutouts x 128 x 64 floats -- the exact size the first probe was refused) and one block's backward needs several at once; Sixth-Sense's 360 beams are 0.8x DROW's 450, JRDB's 1,091 and FROG's 720 more -- the probe decides; **Sixth-Sense the window way** (owner, 2026-12-19: "Yes, let's train Li2Former the window way"): all 360 beams in, the loss inside the camera's window alone, as row 197 trains the others; **regrouped 2026-12-19: the probes right after the speed session**, a run only where its projection x1.5 still ends before the hard stop |
| 5 | 79 | a checkable citation for every published cell | -- | ½ day | agreed |
| 5 | 192 | **Phase 5's guarded queue, and the resource guard** (owner, 2026-12-16) -- what: one detached queue of every phase-5 training left, each job under a guard that stops it when the host runs short; how: `run_queue.py` gains the guard, tests first -- free RAM under 2 GB for 2 minutes, **free commit (RAM plus page file) under 1 GB for 2 minutes** (owner, 2026-12-17: "I agree with increasing the cap to 1gb" -- the night of 2026-12-16 had commit, not RAM, as the danger: 1.37 GB free during DROW's cache builds with RAM above 4 GB, and S:, a 15.6 GB partition holding only the page file, has 0.93 GB left for it to grow into), C: under 60 GB free or more than 40 GB written by the job, or its time past 1.5x its estimate (`train.py --time-budget-h` where it runs, the runner's own clock elsewhere), and nothing starts that projects past the hard stop, 2026-12-22 20:00; a stopped job's item is skipped with its dependents, the queue carries on, and the observer reports it; the order, cells no figure fills first (owner, 2026-12-16): 191, 193, 194's DROW3, DR-SPAAM and LFE, Li2Former on DROW first, as the check that the network here reproduces the paper (owner, 2026-12-16), then on JRDB and Sixth-Sense where their probes pass, then DROW3 on FROG (136), whose cell the authors' figure fills; **Li2Former's re-probe only once 191, 193 and 194 are closed** (owner, 2026-12-18, row 159); `speed_session.py` gains every network trained by the hard stop. Why: the host moves on 2026-12-24, and a run it cannot carry should end itself rather than spend the night | ~100 h available, ~55-60 h planned before Li2Former's | ~1 day | **agreed 2026-12-16** (owner: "Calendar acceptable. Guard also fine"); **the guard built and merged 2026-12-18** (`run_queue.Guard`, `CHANGELOG.md`), its commit bar counting the page file's room to regrow; left: the Li2Former probes, the queue module and its jobs, and the session's new cells |
| 5 | 194 | **Every third-party detector trained on Sixth-Sense** (owner, 2026-12-16) -- what: DROW3 (`T=1`), DR-SPAAM, LFE-PPN and LFE-Peaks, and Li2Former under row 159's probe and rules, each one seed on its own DROW recipe; how (owner: "that would be fair"): trained on `official`'s 64-ray camera crop and read on the wrapped full circle against OptiTrack with the stalled front laser's rows unscored, as TAKHeLiPeD's row; `train.py` and `evaluate.py` gain the Sixth-Sense views, tests first; LFE only if its network runs on 360 rays after training on 64, otherwise an honest skip. Why: the row has no third-party cell but its authors' own model's; ST-Block's paper fills ST-Block's (51.4%, entered 2026-12-16) | ~10 h, Li2Former by its probe | ~1 day | **agreed 2026-12-16**; **DROW3 and DR-SPAAM built 2026-12-18** (`utils/queue_sixth_sense_third_party.py`, `CHANGELOG.md`): `train.py` and `evaluate.py` read the crop and the circle, each recipe as on DROW but its data, the first queue under the guard, ~16 h of training and ~5 h of reading estimated; **paused by the owner 2026-12-18 before any training**; **LFE built 2026-12-18 on a 66-ray crop** (owner's call: one more ray of the same scan each side, the camera's 65 deg rounded up to their network's multiple of 6), read on the same circle, checked on the real recordings by their own `DataLoader` -- PPN keeps the 2,149 training scans and 37 val scans with three people or more, their recipe, kept; **joined with row 191 into one queue 2026-12-18** (`utils/queue_sixth_sense_cells.py`: 21 jobs, 34 h at their estimates, `CHANGELOG.md`), run by the chain `lidar_fill_191_194` on the owner's word; **launched 2026-12-19 05:10**: LFE's export done 07:58 (crop train_val 48,881 scans, test circle 6,934, as checked); **DROW3's first attempt died at 08:06** saving its first epoch's resume state into `checkpoints_sixth_sense/`, which no run had made -- the directory made by hand at 08:06, attempt 2 saved there at 08:14 and finished 10:09, exit 0, 40 epochs in 2 h 0 min, person AP 87.1% on the crop's val split (6,180 frames; a selection figure, not the cell, which is its test read on the circle); DR-SPAAM trained 10:09-15:15, exit 0, 40 epochs in 5 h 4 min, val person AP 88.0% on the same crop; LFE's segmentation trained 17:03-17:10, their early stopping at epoch 24 restoring epoch 4's weights; **DROW3's cell 77.54% person AP on the circle** (6,934 frames, 17:19; `docs/COMPARISON.md`), above TAKHeLiPeD's 74.50 +- 4.11 there, one seed against three; DR-SPAAM windowed 77.41% (18:44), **streaming, the cell, 78.16%** (19:00); `train.py` making `--out`'s directory is on `phase5-fill`, tested; **LFE-Peaks 78.33%, LFE-PPN 42.54%** on the circle (19:12, 19:16), PPN trained 19:07-19:11 keeping epoch 32; **the queue ended 19:16 with all 21 jobs exit 0**; only Li2Former's cell is left, with row 159's probe |
| 5 | 197 | **Every third party retrained on Sixth-Sense the way TAKHeLiPeD's memory is trained** (owner, 2026-12-19: "Yes please, let's go for it, I think it's an important thing for the fairness of our research") -- what: DROW3, DR-SPAAM and LFE's two heads trained on the `window` view, all 360 rays in and the loss inside the camera's window alone, where row 194 trained them on the crop; the test read round the circle unchanged. How: `train.py --dataset sixth-sense-window` feeds DROW3 and DR-SPAAM only the in-window beams, with a margin for DR-SPAAM's attention ignored by the loss, each cutout and every history scan read from the full circle -- for a per-beam detector the same gradients as all 360 with the outside ignored, BatchNorm's batch statistics apart, at a fifth of the compute; LFE reads the circle with its loss masked to the window, a stated departure from their code (without it their loss would call every unlabelled person outside the camera background); tests first; one queue, ~20 h at the crop queue's pace (27 h at its estimates), DR-SPAAM ~12 h of it on 154 beams a frame. Why: on the crop DR-SPAAM's history is that row's own crop while the head pans (over 6.4 deg within its 0.9 s on 37% of rows, 15.5 deg at the 90th percentile) and LFE's global pool trains on 66 rays and is read on 360, so the crop is not the regime TAKHeLiPeD and Sixth-Sense's network train under | ~20 h | ~3 h | **agreed 2026-12-19**; **written and tested 2026-12-19** (`queue_sixth_sense_window.py`, `CHANGELOG.md`), **launched 2026-12-19 21:08**, **paused 23:28 for the owner's GPU use** (DROW3 after epoch 39 of 40, its state saved) and **relaunched 2026-12-20 02:20** (the gate runs again, as the runner always runs it; DROW3 resumes at epoch 40); DROW3 and DR-SPAAM trained (val 80.0% / 81.0%); **stopped 14:50 on a path bug in the LFE jobs** (`CHANGELOG.md`), fixed tests first and relaunched, the segmentation head kept; **done 2026-12-20 17:26**: DROW3 79.25%, DR-SPAAM 78.36% / 79.69%, all three above the crop-trained; **LFE collapsed** (Peaks 35.88%, PPN 14.00%, confident false positives outside the window, cause unknown) -- **awaiting the owner**: which LFE figure is the cell; the window-trained figures become the cells, the crop-trained ones a footnote (owner's yes to all three calls); then Li2Former's re-probe and the split by data property |
| 5 | 198 | **TAKHeLiPeD's Sixth-Sense gap split by data property** (owner, 2026-12-19: "let's recompute Li2Former probes and also run the split") -- what: TAKHeLiPeD against LFE-Peaks and DR-SPAAM as their cells stand -- DR-SPAAM window-trained (79.69%), LFE-Peaks crop-trained (78.33%), since the window-trained LFE collapsed (owner, 2026-12-20, option A) -- on the test recording's full circle, part by part: the person's range, people per frame, and inside against outside the camera's window; how: person AP per part against the same reference rows (`drow_locality_property.ap_by_bin`), the prediction for each part written before it is scored, on the CPU; why: Sixth-Sense is the one row TAKHeLiPeD does not lead (74.50 against 78.3-79.7 for the third parties' cells), and the write-up has to say where the gap lives and whether it is the training regime or the model | 0 | ~2 h | **agreed and scheduled 2026-12-19** (owner: "yes, let's schedule the split row"); on the CPU, where the host is free of Li2Former's runs and the speed session (2026-12-20) |
| 5, after the move | 196 | **DR-SPAAM retrained on JRDB's 2D lasers on its own JRDB recipe** -- what: the JRDB cell measured here beside the authors' 84.9%, as DROW3's was (71.71%); how: `queue_jrdb_cutout.py`'s recipe with DR-SPAAM's network and ten scans, as its DROW retrain (2026-12-12); why: the cell carries the authors' figure only | ~20-40 h (DROW's ~25 min an epoch at 2.4x the cutouts) | ½ day | **after the move**: the authors' figure fills the cell, so it ranks last (owner's rule, 2026-12-16) |
| 5, after the move | 199 | **Why LFE collapses when trained on Sixth-Sense's circle with its loss in the window** -- what: the window-trained LFE-Peaks reads 35.88% against the crop-trained 78.33%, 64.81% against 68.03% inside the camera's window and 33.83% against 78.65% outside, with 2-5 times the confident false positives, its detections where the crop-trained head's are (`CHANGELOG.md`, 2026-12-20); how: one 23-minute CPU retrain with the circle outside the window blanked to no return, the crop's view at the circle's width -- back near 78% says the full circle's context does it, still collapsed points at this project's masked loss (`utils/lfe_window.py`); why: until then LFE's Sixth-Sense cells stay crop-trained, the one third party not trained the way TAKHeLiPeD is (owner, 2026-12-20, option A) | 0 | ~2 h | **after the move**; the cells stand meanwhile |

#### 1. Open rows in detail

| id | what | gate | excludes | condition | cost |
| --- | --- | --- | --- | --- | --- |
| **79** | give every `published` cell of the accuracy table a citation that can be checked -- **leads found 2026-11-25**: JRDB's DROW3 / DR-SPAAM cells are **cited to Jia et al., ICRA 2021, Table II since 2026-11-26** (the same 2D-laser input, test sequences and visibility rule as this project's JRDB; 82.9 / 84.9% are its "3D annotation" rows); Li2Former **checked against its PDF 2026-11-26** (the owner found it; `references/`, uncommitted): its 76.4% is person AP (Table I, Li2Former-A `T=5`), equal to DROW3's agnostic AUC by coincidence; its JRDB 81.4% is on a 10 cm knee-height slice of JRDB's 3D point cloud and is marked not comparable (`docs/RESEARCH.md` section 3.3.2) | -- | not a re-measurement -- a sourcing pass over figures already quoted | a cell names paper, table, row, split, radius and the configuration it was published at, or it is deleted | ~half a day, no GPU |

#### 2. Residue -- single measurements the closed items left behind; runs before phase 5 (owner, 2026-12-14)

| id | what | gate | excludes | condition | cost |
| --- | --- | --- | --- | --- | --- |
| **A32c** | port LFE to PyTorch from its own ONNX graph | -- | the architecture funnel that also wanted it closed 2026-10-10; what is left is the **retrainable static control** of the four-cell rule (`memory/interpreting-evaluation.md`), and no longer the route to LFE's DROW cell, which the authors' own code filled on 2026-12-11 (`CHANGELOG.md`) | **attempted and stopped, and this is the resume point**: 29 convolutions reproduce in order, but two blocks' dataflow needs a shape-inference pass over the graph first (`docs/PAPER.md`). Until that is done every LFE comparison is against LFE as published, which is the fair comparison and stated there as a limitation. Gate before use as a control: from-scratch training on `official` must land near the published 64.9 / 66.5% | a shape-inference pass, then the weight-port check |
| **A32d.2** | our LFE-PPN is mislocalised -- -0.6 pp at `d = 0.5` but **-9.4 pp at `d = 0.3`** | A32c | do **not** re-calibrate by fitting residuals: tried, and a metric association radius caps angular residuals at ~`r/d` and fakes a metric-looking convention whatever the truth | settled by reading the target encoding out of the graph during the weight port, not by a sweep | with A32c |
| **A49.b** | odometry-compensated jitter | -- | today's jitter figures are upper bounds that include the robot's own motion | build it **only if** some dataset's jitter comes near the 0.5 m match radius; FROG's is 9-20 mm and JRDB's median 4-17 mm (2026-11-27), so neither | -- |

#### 3. Writing, and what is the owner's

| id | what | gate | condition |
| --- | --- | --- | --- |
| **pre-print** | the FROG pre-print itself | nothing -- the other datasets run **beside** the writing and never gate it | the one caveat it must carry: the six design arms ran with the `selective` recurrence, which minGRU replaced on 2026-10-23 on a 0.52 pp tie (`memory/slot-design-evidence.md`) |
| **A53** | rewrite `docs/RESEARCH.md` around TAKHeLiPeD | -- | the header note landed 2026-09-23; the body still argues the superseded framing |
| **review** | the owner's read of `docs/PROPOSAL.md`, and the pre-print's own read-through | -- | **owner's** |
| **A33's rule** | *(not a task)* a ranking test is not trusted until it is validated against a known-good ranking -- the one thing the closed funnel leaves behind | -- | applies to any future cheap screen, which is why it outlived A33-A36 |

#### 4. Parked, each with its trigger

**The two transfer regimes were parked here on 2026-11-06, by the owner.** The DROW cell is **native-only**:
item 72 already trained from scratch on DROW with no pre-existing weights, which is the measurement the owner
wants, and the two rows that would have initialised from FROG cost ~13 h plus code to answer a question about
**DROW's training-set size** rather than about this architecture.

| id | what | trigger that un-parks it |
| --- | --- | --- |
| **195** | PeTra and ST-Block run here on every row they lack -- **parked 2026-12-19, again** (owner: "we try not to re-implement any 3rd-party code (for ST-Block) and also we measure people AP not leg (for PeTra)"); their cells keep their authors' figures; what their releases hold, read 2026-12-19, is in `CHANGELOG.md` and `memory/rejected-ideas.md` | ST-Block's authors releasing its code; a PeTra trained and released on people rather than legs |
| **74** | FROG -> DROW zero-shot, plus the `selective` dt row | a reviewer asking for the transfer column, or JRDB giving a second dataset worth transferring *between*. **Its real cost is that it parks item 37's last defence** -- the dt-aware recurrence has still only ever been fed a 1%-spread constant, and a rate change is the only test of it. The stake is small: `selective` is the bespoke cell minGRU already replaced on a 0.52 pp tie |
| **80** | the **fine-tuned** regime, initialised from item 73's weights | items 81, 84 and 76 reporting first. Every transfer number is read against the native arm, and 2026-11-05 established that the native arm is **measurably mishandled** -- 56.4% of DROW's test objects trained as background, and no gradient crossing an annotation gap. Measuring a regime comparison against a baseline known to be wrong spends 7 h to produce a number that has to be re-run |

§S holds what was stalled by the 2026-09-10 redirection, §B what waits for a retrain sweep, §C what waits for
data, §D what is understood and not worth the cycles.

**Item 79. Give every published cell a citation it can be checked against.**

**What.** Each `plain` cell of `memory/performance-log.md`'s accuracy table carries its paper, table, row, split,
matching radius and the configuration the figure was published at -- and, where this project runs the authors'
weights, the row matching **those weights** rather than the paper's headline.

**How.** Item 71's method applied to the rest: read the filename and the loader of whatever `library/setup.py`
downloads, find which published row that configuration is, and record it. Two cells are already known to need it.
**DR-SPAAM on DROW**: 69.6% matches neither the paper's **70.3** nor the repository's retrained **72.3**, and our
wrapper's 56-point cutouts straddle the two, so the streaming reproduction's gap is -1.2 or -3.2 pp rather than the
recorded -0.52. **DROW3 and DR-SPAAM on JRDB**: taken from a repository README that states neither split nor class.

**Why.** A cell sat in that table for two months naming a figure that exists in no primary source, and the error
**inverted the sign of a reproduction gap** -- what read as a +4.6 pp overshoot, which the standing rule says means
the harness is broken, was a -5.2 pp undershoot, which it says is ordinary. The rule only works if the reference is
real.

**Item 74. FROG -> DROW zero-shot, and the dt-aware recurrence row.** *(parked 2026-11-06, owner -- the
register's §4 holds the trigger; the design below is kept because it is the only test of the dt-aware cell
left and whoever un-parks it should not re-derive the confound)*

**What.** Item 73's model run on DROW test with no DROW training, scored on the 10 m-restricted label set beside item
72's native arm; and `--recurrence selective` against the adopted minGRU on that same row.

**How.** Inference only for the transfer. The recurrence row is **not free, contrary to A63 step 2's note**: every
`selective` checkpoint predates the frozen architecture -- the six-arm design screen carried `selective`, and minGRU
replaced it on 2026-10-23 on a 0.52 pp tie -- so setting one against a frozen minGRU arm across a rate change would
confound the recurrence with the backbone. It costs **one** stage-3 seed with `--recurrence selective` on item 73's
stage 2, after which both arms transfer by inference.

**Why.** A63 step 2, and **item 37's last defence**. DROW runs at 12.70 Hz against FROG's 40.01 Hz, so a cell reading
real elapsed time should survive the rate change where one taking fixed steps cannot. Item 37 found the mechanism has
never been fed anything but a 1%-spread constant, so this is the only test of it left; and the result answers the
owner's 2026-09-15 question directly -- one model per dataset, one transferred, or both.

**Item 80. The fine-tuned regime, and the hole it fills.** *(parked 2026-11-06, owner -- after items 81, 84
and 76 give it a native baseline worth comparing against; the `step3a --init` design below is the part that
survives, since item 80 is the only thing that needs it)*

**What.** DROW training initialised from item 73's FROG weights rather than from scratch: stage 2 through the
existing `step2 --init`, stage 3 through a `step3a --init` that does not exist yet. Scored on DROW test beside
item 72's native arm and item 74's zero-shot one, on both label sets.

**How.** One arm, at a lower learning rate than a from-scratch run, off **item 73's** chain and not the 0.25 deg
headline -- otherwise the regime is confounded with the kernel arc the way item 74 would have been.
`step3a --init` is the one piece of code owed: about ten lines mirroring `step2 --init`, which loads weights
only and leaves a fresh optimiser, and the test is that a `--init` run with a matching architecture reproduces
the loaded checkpoint's own candidates before it trains. Note that initialising stage 3 from FROG's memory is a
warm start on a **different** candidate distribution, since stage 2 has moved; that is the regime as defined,
not a flaw in it, and it is why the fallback arm below exists.

**If it regresses below zero-shot, the fallback arm is §D's frozen-backbone variant**, which that section
proposed for exactly this failure: an earlier full fine-tune of a superseded architecture fell to 14.6% against
26.7-28.0% zero-shot, which reads as catastrophic forgetting on a small training set. Freezing the early
backbone and tuning the later layers is a flag, not a design change.

**Why.** `memory/interpreting-evaluation.md` states three regimes -- zero-shot, native, fine-tuned -- and that
quoting a DROW number without saying which one produced it is close to meaningless, with a spread of 2x or more
between them. Items 72 and 74 produce two of the three. This produces the third, and it is the only one never
measured for this architecture.

**What to expect, written down first.** The standing finding is that **zero-shot wins outright over both other
regimes, for every one of the three superseded architectures** -- a genuine result, driven by DROW's 17.8x
smaller effective training set rather than by a bug. So the informative outcome here is a **win**: it would mean
the architecture's capacity is matched to DROW's data where the older ones' was not, which is the same question
item 75 asks of width. A loss confirms a finding this project already rests on, and costs 7 h to confirm it.

### A53. Rewrite `docs/RESEARCH.md` around TAKHeLiPeD

**What.** `RESEARCH.md` is still titled and framed as *Full-Scan, Non-Recursive Convolutional Architectures*, which names the superseded line of work. A header note added 2026-09-23 says so and points at `PROPOSAL.md`/`PAPER.md`, but the body below it has not moved.

**How.** Keep §1 (problem and metric), §3 (baselines and the fidelity audit), §4 (preprocessing) and §7 (related work), which are all still authoritative. Replace §2's goal and constraints with TAKHeLiPeD's, fold §5 and §6 into one provenance section, and fill §8 from `memory/performance-log.md` rather than restating numbers that will go stale.

**Why.** It is the document a reader outside this repo is pointed at, and it currently argues for a design the project has moved past. It is also the only place where the fidelity audit against each published paper lives, so it cannot simply be retired.

---

---

## §S STALLED and SUPERSEDED — parked 2026-09-10

Nothing here is abandoned; it is parked with a stated reason and a stated trigger.
The 2026-09-10 reorganisation (§A) redirected the project, and most of what was queued assumed the old direction.
**Do not pick anything up from here without checking whether §A's phase 2 has changed its premise.**

### Superseded -- nothing here is work

A20, A24, A25, A30 and A31 became the three loading modes and their metrics, and both are **done 2026-09-10**.
A26 and A27 pointed at A35 and A34, which the architecture funnel closed on 2026-10-10. **A21 is answered** --
the four-way history ablation is now `memory/performance-log.md` footnote 3, moved there on 2026-11-05. **A5
dissolved rather than being done**: the 244-316 ms/frame was never the Python loop but a second sigmoid applied
to a channel the ONNX graph had already sigmoided, so 3,600 anchors entered an O(n²) merge every frame; fixed
at the source at **1.56 ms/frame**, with nothing left to vectorise.

**A1, the `dtime`/`time_frame` sweep, is the one row with a rule attached**: it was cut to one point, run, and
stopped at epoch 13, because a sweep over an axis the model provably ignores (0.5 pp under shuffle) measures
nothing. **Do not resume it without a reason from the register.**

### Stalled — still open, still valid, wrong moment

**A22 and A23 were merged into §D on 2026-11-05 and no longer exist here.** A22's `--diff-channels` is §D's
frame-to-frame difference channels; A23's `pos_weight` half is §D's class-imbalance check. Both were stalled on
a funnel that closed and an architecture that was replaced, so what is left of each is the §D idea, which is
written against the architecture that exists. A23's other half is closed: `balanced` supplies person-free
training frames from the same sensor and venue, and they were measured on 2026-11-04.

**A7. Clean up `scratch_frog_weights/`.** Housekeeping, no trigger; do it when convenient.

**A9. Makefile Python 3.12 check.** Housekeeping, independent of research direction.

**A10. Stop hardcoding `RESULT_CONF` in the ROS node.** Deployment-side; nothing reaches the robot until someone rebuilds the image anyway.

**AL1-AL7 (CI, ruff, shellcheck, hadolint, per-detector smoke tests, markdown strictness).**
All independent of the research direction and all still worth doing; parked only because §A is where the value is right now.
AL6 (a smoke test per detector class) is the one that would pay off soonest, since A35 will add architectures.

---

## §B UPON A FULL RETRAIN SWEEP

Batched because each item needs a from-scratch run, and this project batches several combinations behind one
GPU session rather than retraining once per idea. **Both of this section's experiments have left it**, so what
remains is one standing caveat rather than a queue:

- The capacity-shrink experiment is **register item 75** as of 2026-11-04, against TAKHeLiPeD's stage 2 rather
  than the retired `SpaceTimeCNN`, and it is no longer expensive: stage 2 trains on annotated frames only,
  17,665 of them on DROW against FROG's 108,356, so an arm is ~15 minutes. **Closed 2026-11-05** (`CHANGELOG.md`,
  "Item 75: DROW's score is not capacity-limited").
- ~~Retrain `FullScanTCN` and `TemporalUNet` at real-odometry `dtime=5`~~ **removed 2026-11-05**: item 32
  retired both detectors on 2026-10-31, so there is nothing to retrain.

**The caveat that stays.** Every FROG checkpoint trained with `--align-scans` before 2026-09-14 saw wrongly
interpolated headings in the windows touching a +-180 deg crossing (A48, closed; `CHANGELOG.md`, 2026-09-15). The next sweep retrains on the fixed
loader, and no number from an old checkpoint is compared with a new one without saying so.

## §C BLOCKED — waiting on time or data

*Empty since 2026-11-11.* JRDB was the last item here, and its data is now on disk; the work is register row A63.3.

---

## §D LATER

### Identity and tracking, re-tiered 2026-11-27 -- none of it gates phase 4

- **A63.4, the slots scored as a tracker on JRDB.** IDF1, ID switches and MOTA were measured by the identity replay
  (2026-11-26, `utils/identity_replay.py`); HOTA and OSPA(2) remain. What: both, from the same replay; how: one more
  metric pass over `identity_replay.py`'s frames; why: the tracking papers' own metrics, if a reviewer asks for them.
- **A63.5, a self-supervised memory, or an identity loss from slot tracks** (A56's E18, item 21's identity loss).
  DROW's bursts are densified by interpolation since 2026-11-22, so only the identity loss is left. What: a loss
  that keeps one person in one slot, trained on JRDB's identities; how: a stage-3 arm, one seed; why: the gallery
  repairs churn after the fact, and a memory that held identities itself would need no gallery.
- **Sixth-Sense's identities.** What: IDF1, switches and time on target with the adopted gallery on the test
  recording; how: `identity_replay.py` needs per-person identities, and whether the processed files carry
  OptiTrack's marker identities, rather than per-ray presence alone, is unchecked; why: a second dataset for the
  identity layer, though three marked people make a thin one.

### Two questions that left this section, kept as pointers

The owner's 2026-09-17 hypothesis -- *do the object slots already cover the coarse horizon?* -- was answered as
A60 on 2026-10-08: **the coarse convolution was dropped and removed**, AP -0.87 and first-second recall +0.59
against a +2 bar. The `balanced` partition left for A63 step 0 on 2026-10-10 and is **done**.

**The partition rule both leave behind, which is the part still worth having:** never mix partitions.
`balanced`'s val split is 11-36 + 10-31 and **11-36 is half of `official`'s train**, so validating there while
training on `official` scores the model on its own training data. State the deviation when quoting: the
published baselines trained on 11-36 + 12-43, where `balanced` trains on 12-43 + 14-57.

### C++ modernization: compile check, Meson migration, `clang-tidy`, `clang-format`

**What.** Pulled out of the active alignment plan (originally `AL6`) on 2026-09-08: not the current priority since there's no physical robot to deploy against right now, but real work this project will come back to.
Bundles: (1) confirm the C++ side still actually compiles — `.github/workflows/build-lidar-vision-image.yml`'s `build-cpp-static-library` job already runs `sudo make build-lib` on `ubuntu-latest`, but its current pass/fail status hasn't been checked this session, so verify it before assuming new work is needed; (2) migrate the build system to Meson; (3) `clang-tidy` (config plus `compile_commands.json` via `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, or Meson's native `compile_commands.json` output if (2) lands first); (4) `clang-format`, with a `.clang-format` config.

**How.** Scope properly when picked up rather than now — in particular, (2) needs a real decision on scope: `library/cpp_core/` is a plain CMake target and a reasonable Meson migration candidate, but `deploy/takheliped/` is a **catkin** ROS package, and catkin is built on CMake specifically — ROS Noetic has no supported Meson build path, so a full migration likely means "migrate the standalone library, leave the ROS package on CMake," not a uniform switch, unless someone finds a workable catkin+Meson bridge worth the risk.

**Why.** Grouped as one item rather than broken into an AL-style sequence because it's explicitly deferred, not because it's small — real scoping (especially the Meson/catkin question) happens when this is picked back up, per the "don't invent a rule/plan for something not yet earned" principle this documentation layout otherwise follows.

### Small tooling gaps found 2026-09-17

- ~~**ruff is not installed in `.venv`**~~ **installed 2026-10-02 (A56)**; `memory/commands.md` has the interim invocation. A project-level ruff config for `library/` and `utils/` is still to be written.
- **`duration_curve.py --help` prints a `SystemExit: 0` traceback and exits 1.** Its `__main__` wrapper catches `BaseException`. Catch `Exception` or let `SystemExit` through, as the ROCm hang workaround allows.

### Per-track adaptive tracker gating

**What.** `SimpleTracker`'s one fixed `match_radius` cannot work at both fine and wide invocation strides (`memory/rejected-ideas.md`).

**How.** Scale the gate by a track's own estimated speed, or use a proper covariance/Mahalanobis gate.

**Checked 2026-10-02 (A56), and the covariance gate is not available off the shelf.** `SortTracker`'s and `ByteTracker`'s point Kalman filter carries SORT's noise scaling, which was set for pixel boxes: measurement noise `R = I` is 1 m^2 here, so the innovation covariance is at least 1 m^2 and a 99% chi-squared gate is at least 3 m wide -- useless in FROG's crowds. A Mahalanobis gate first needs the filter's `R` and `Q` set in metres for a 2D LiDAR point (centimetre-scale measurement noise, walking-pace process noise), and then the SORT rows would no longer be SORT. That is its own experiment, not a flag.

**Why.** Would reopen the wide-invocation-stride tracker result — a real piece of engineering, not a parameter tweak, so not urgent against A1-A5 above.

### Investigate LFE-PPN's residual DROW gap

**What.** After fixing the padding-value and beam-index-as-angle bugs, `LFEPPNDetector` on DROW measures 24.0% wp-AUC — right at the "maybe still broken" threshold that started that investigation, and a smaller absolute improvement than `LFEPeaksDetector` got from the identical input-side fix despite sharing the same preprocessing.

**How.** `LFEPPNDetector` has already had two other, unrelated bugs found in it (a hardcoded anchor count, a broken recall metric) — that track record is reason enough to suspect a third rather than assume the residual gap is pure cross-dataset transfer penalty.

**Why.** Not investigated further at the time because it wasn't urgent; revisit if `LFEPPNDetector`'s DROW number matters for a later comparison.

### DROW-native accuracy ideas that avoid heavy (DR-SPAAM-style) per-beam preprocessing

**What.** DR-SPAAM's *slowness* comes from ~450 independent per-beam network passes over pre-made cutouts; its *accuracy* advantage plausibly comes from a separate thing, each crop being locally centered/scale-normalized before that pass.
The two are separable, and none of the ideas below reintroduce per-beam-independent inference.

**How**, in the recommended order (#1-#2 first — cheapest, most direct, and each targets an already-verified mechanism rather than an unconfirmed hypothesis):

1. ~~**Beam-index shift augmentation**~~ **was register item 78** from 2026-11-04, built as `--roll-deg` and screened on
   2026-11-21 (`CHANGELOG.md`): it lifts the two sector-scan datasets' stage 2 and not JRDB's full circle.
2. **Frame-to-frame difference channels** — **absorbed §S's A22 on 2026-11-05**, which asked for the same thing
   (`--diff-channels`, a collapse operator, an auxiliary motion loss) against an architecture since replaced — feed the current frame plus `(T-1)` delta channels (`frame[t] - frame[t-1]`, post-alignment) instead of `T` raw stacked frames, making "temporal" explicitly about motion rather than repeated absolute position.
3. ~~**Local/relative range normalization**~~ **is the default input**: merged into register row A39 on 2026-11-05,
   and A39 closed on 2026-11-19 because `beam_features` already centres each beam's neighbours on its own return in
   its own frame, alongside `r - median` (`CHANGELOG.md`).
4. **Range/scale jitter augmentation** — randomly scale/offset a whole frame's range values during training, forcing invariance to absolute distance rather than removing that information via a fixed transform.
   Complements #3.
5. **Frozen-backbone fine-tuning from FROG** — **now register item 80's fallback arm** rather than a separate
   idea (2026-11-05). An earlier full, unfrozen fine-tune of a superseded architecture regressed *below*
   zero-shot transfer (14.6% against 26.7-28.0% wp-AUC on that run, a cruder attempt than the `--init-weights`
   result in `memory/interpreting-evaluation.md`), which reads as catastrophic forgetting on DROW's small
   training set. Freezing the early backbone and tuning only the later layers is a flag, so it is the thing to
   try if item 80's full fine-tune repeats that failure.
6. **Class-imbalance check** (lower priority) — verify whether the classification loss already weights the
   heavily-imbalanced person-vs-background beam classes; a class-balanced or focal loss is a standard, cheap
   lever if it does not. **Absorbed §S's A23 `pos_weight` half on 2026-11-05**, which was the same question
   asked of a retired architecture.

**Why.** Targets DROW-native accuracy specifically. **Two of the six have been promoted and two merged**, so
what is left here is ideas 2, 4 and 6 -- each unstarted, each behind the register's DROW chain, and each now
written in only one place.

---

## §E PROJECT EVOLUTION

### Should any of this project's newer detectors, the tracker, or the real-odometry pipeline ever be wired into the ROS deployment?

Today the robot runs only `DrowDetector`, unchanged in spirit since before this research began (`memory/deployment.md`).
Wiring in `SpaceTimeCNN` (the current accuracy leader) or `SimpleTracker` would need real ROS-node integration work — a new node or a modified `DROW_detector`-equivalent, plus on-robot CPU inference-speed validation, since the training-side ms/frame numbers in `memory/performance-log.md` are batched, not single-frame-real-time measurements.
Needs an owner decision: is on-robot deployment of the research results a goal at all, or does this project's scope end at the research comparison?
