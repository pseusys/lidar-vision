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
| **4. finalise, multi-seed** | 134 | **the chosen architecture on every dataset** -- **gate (owner, 2026-11-25): notify the owner before it starts** -- **started 2026-11-30 on the owner's go** ("if there's nothing to act on, let's start phase 4"), after a last pass over TODO and its loose ends found nothing open but the gate, now the full suite less the one flaky GPU test as every other queue's (`queue_phase4.GATE`) -- approved 2026-11-26, then held for the pre-phase-4 work the owner added the same day (Sixth-Sense, adaptation, identity), all closed 2026-11-27: **it starts on the owner's go**; DROW also reports **per-class and agnostic** numbers, DROW3's way: per class from the joint decode at the fixed radii (0.5 / 1.0 / 1.2 m), and agnostic as DROW's "any object" -- the summed class probability decoded at 0.5 m and scored against every label whatever its class (owner, 2026-11-26) -- at stage 2 for every DROW seed; the inclusive memory is reported as a plug-in **at its one seed** (owner), with the frozen recipe per dataset written out; every seed retrains its own fold networks (0.2-0.4 h each). **Designed with the owner 2026-11-25**: (1) seeds FROG 3, DROW 5, **JRDB 3** (owner, 2026-11-26: two more can be added later at the same cost), **Sixth-Sense 3** (owner, 2026-11-27: seeds 1-2 trained as seed 0, each read on the crop, on the wrapped full circle and inside the camera's window, `queue_phase4.sixth_sense_readings`; JRDB's recipe, which the frozen FROG stage 2 trails by 6.0 pp end to end -- **approved by the owner 2026-11-27, the queue unchanged**) -- FROG's sd of 0.17 pp makes 3 enough; (2) reported as mean +- sd over seeds with every seed in an appendix, never the best seed: person AP at 0.5 m (the headline) and 0.3 m, peak F1, EER, stage 2 alone against the whole detector, DROW's wheelchair and walker AP, **CPU ms/frame (median, p99, split by phase) against each dataset's scan period, and the GPU's beside it** (the owner asked for it back; the CPU still decides; each CPU round also times Sixth-Sense's released model), parameter counts, phantoms per person-free frame and the calibrated operating point; (3) the second partitions at **one seed each**, FROG `balanced` and DROW `geometry-balanced`, under the final recipe **and reported with the same numbers as `official`** (owner: the same recipe, so DROW's densified bursts are built for `geometry-balanced` as `geometry-balanced-densified`; the same readings: calibration, the scoring pass, FROG's phantoms, CPU and GPU latency); (4) weights: every seed's stage 2 + stage 3 pair as `safetensors` plus a JSON config, with a loader, the median-val seed marked as recommended, collected into a directory and an archive -- **not published until each dataset's licence is checked**. **DROW drops the 45-epoch floor** (owner confirmed 2026-11-25: it changed nothing on DROW); JRDB keeps it. Seed 0 of each dataset is the run already on file where its recipe is the frozen one, so each dataset needs its further seeds. **Re-estimated 2026-11-25 with the out-of-fold recipe**: FROG seeds 1-2, ~7-8 h each (two fold networks, their candidate caches, a 5.2 h stage 3), plus each seed's calibration and phantom column, ~18-20 h; DROW seeds 1-4, ~6-7 h each (combined stage 2, two day folds, ~2.5 h of decoding, a ~2 h stage 3), ~26 h; JRDB seeds 1-4, ~3.5-4 h each with the floor, ~15 h; `geometry-balanced` DROW stage 2 at 2, ~1 h; one matched CPU sweep per dataset on an idle host, ~3 h; **revised 2026-11-25 with the owner's second-partition answer**: FROG `balanced` and DROW `geometry-balanced-densified` at one seed each, the whole detector with its fold networks, ~7 h each, and their readings, plus the GPU sweep beside the CPU one, ~2 h; **Sixth-Sense added 2026-11-27**: seeds 1-2 at ~1.5 h each and their readings, ~4 h. **The identity gallery added 2026-11-27 (owner)**: JRDB's three seeds replayed by `identity_replay.py`, IDF1, ID switches and time on target with the gallery chosen on each seed's val, so IDF1 gets a seed spread, minutes a seed. | ~80-85 h | -- | **the queue done 2026-12-03** (`CHANGELOG.md`, every dataset's mean +- sd and the matched speed sweep); **open: the weights export (4)**, which no job produced -- **collected into a ZIP archive once exported** (owner, 2026-12-04), DROW's second partition the `balanced` pair once item 180 has trained it; **the licences, read 2026-12-04**: DROW CC BY-NC-SA 3.0 (its authors' README), JRDB CC BY-NC-SA 3.0 (a secondary source; Monash's own terms to read), Sixth-Sense CC BY 4.0 (the Zenodo record's Rights field), FROG none stated on its dataset page (its benchmark repository not yet read) -- so weights trained on DROW or JRDB would carry NC-SA, and FROG's need its authors' word before anything is published; the ZIP stays local until then |
| 4 | 178 | **Sixth-Sense's test read in train's and val's own setup** (owner, 2026-12-03: "how does memory behave if we crop test set just like we crop train and val set? This will decide if it's a transferring issue or something else"; labels: the head camera's tracker, owner's pick; **the primary question is the val/test gap itself** (owner: "the whole detector on test giving around 30% AP using OptiTrack labels, while val has more than 80%... that's primarily why I would like to score the whole detector on test using the same labels and conditions as val") -- what: on the camera crop the whole detector reads 25.9 / 29.4 / 33.5% on test against OptiTrack and ~87% on val against the tracker, stage 2 38.4 / 41.8 / 39.9% against ~82.6%; the memory, secondarily, adds +1.6 pp on the wrapped circle against OptiTrack (+7.03 / -5.06 / +2.85), loses 10.5 pp on the test crop against OptiTrack, and gains ~+4.7 on val. The test crop is cut like train's and val's but scored against OptiTrack, which marks three people, and only 66% of the tracker's people are OptiTrack's, so a person rightly found but unmarked counts as a false positive. How: a crop loader on the tracker's labels (`SixthSense_Dataset(view="crop", labels="sensor")`, a `sixth-sense-tracker` dataset), test first; then `train_takheliped.py score` of every seed's calibrated memory and its stage 2 on it, six runs, after phase 4's chain. Why: every other dataset is read in its training field of view and labels. **Condition, fixed in advance**: (1) the gap -- test on the matched crop within 5 pp of val or above it (on FROG, DROW and JRDB test lies at or above val) -> the OptiTrack scope made the gap, and Sixth-Sense's figures are reported on the matched crop like every other dataset's, the circle against OptiTrack kept as the authors'-scope comparison; still more than 5 pp below val -> a real val-to-test gap (another recording, another place), stated as such and taken apart by range and crowding before anything else; (2) the memory -- ahead of stage 2 on the matched test -> its losses were the label scope's; still behind -> not a transfer issue, reported as the honest negative, the panning head (the crop's frame turning under the memory) the next suspect | ~1.5 h | ~1 h | **ran 2026-12-04 02:18-03:06** (`CHANGELOG.md`): on the matched crop the whole detector reads **41.57 +- 4.76%** and stage 2 **55.45 +- 1.66%** -- (1) still 27-45 pp under val, so the gap is real; (2) the memory still behind, -13.9 pp on every seed. **Found with it**: val (`break_area` 2025-01-21 17:35) is the session of a training recording 18 min earlier, test (`lab` 2025-01-29) a day after a training one -- val is near-seen, test is not. **Decided 2026-12-04: (B), as item 181** -- this row stays until 181's entry carries both |
| 4 | 180 | **DROW `geometry-balanced`'s walkers** (found 2026-12-04; the owner: "worst case: we might need to reassemble the dataset, making it balanced in terms of labels as well") -- what: the partition balanced enclosure, not class composition; walkers are 6.7% of train's labels but **1.0% of val's (94) and 3.3% of test's (179, in three recordings)**, against `official`'s 2.5% and 12.8% (581), so its stage-2 walker AP of 4.72% (precision 7.9%, recall 19.5%, one seed) rests on 179 labels with operating choices made on 94; pedestrians and wheelchairs are represented in every split. How (**plan confirmed by the owner 2026-12-04**): a new partition **`balanced`** (and its densified twin `balanced-densified`), `geometry-balanced` kept generated for reproducibility but out of the reported rows; `drow_geometry_partition.py`'s integer program keeps every `geometry-balanced` condition -- a place whole, the official composition (staged, lunch and turning runs in train; val and test driving runs), sizes within 5%, the enclosed share within 2 pp, the fewest scans moved -- and adds **each split's share of each class within walker +-2 pp and person / wheelchair +-3 pp of DROW's overall shares (53.8 / 40.9 / 5.3% of 53,855 labels)**, counted per place from `.wp` / `.wc` / `.wa`; tests first (the solver honours the bounds and refuses when they are infeasible, the table keeps places whole); a feasibility check reporting each split's class counts before any training; then one seed retrained -- stage 2, its two fold networks, the val pick, the memory, calibration, score and per-class reading (~8-10 h; latency skipped, the sensor being DROW's). Why: a per-class table must not carry a number its test cannot support | ~8-10 h | ~3 h | **built and merged 2026-12-04** (`c12398b`: walkers val 681 / 5.6%, test 390 / 6.4%, every split inside the bounds, 103 tests); **ran 03:12-12:32** (`CHANGELOG.md`): whole **75.91%**, stage 2 60.27%, inside `official`'s five-seed range -- but **walker still 7.64%** on 390 test walkers, so the collapse is the class's, not the count's; **awaiting the owner**: where `balanced`'s walkers go (a class-confusion read, proposed) |
| 4 | 181 | **Sixth-Sense's `balanced` split: a val that is not a training session** (owner, 2026-12-04: "let's try creating an 'unofficial' split (just like we did in DROW and FROG before), that would be more fair and non-leaking... report it the same way as DROW and FROG: official + fixed, with a comment explaining what flaw exactly we attempted to fix"; val a corridor session and the name `balanced`, the owner's picks) -- **the flaw**: official val (`break_area` 2025-01-21 17:35) is the session of a training recording made 18 minutes earlier in the same room, so model selection and calibration are tuned on a near-replay of training, while test (`lab` 2025-01-29) is a new session a day after its training one; read on val's own setup (item 178) test lies 27-45 pp under val and the memory gains on val but loses 13.9 pp on test. How: the rule is DROW's place rule at Sixth-Sense's grain -- **the recordings of one session (room and day) never cross a split**; test stays official's (the OptiTrack recording) so the authors' figures stay comparable; **val becomes a corridor session** -- a room train sees, on a day it does not, which is test's own relation to train -- the one whose frame count is closest to official val's 6,180, chosen by that rule before training; the two `break_area` recordings return to train together. A partition argument on `SixthSense_Dataset` and on every Sixth-Sense dataset spec, tests first (sessions never cross, test unchanged, the corridor rule), checked on the files; then the three seeds retrained -- stage 2, two fold networks, the memory -- and read as phase 4 read Sixth-Sense: calibration, the crop against OptiTrack and against the tracker, the wrapped circle, the camera's window. Why: every other dataset's val predicts its test; this one's cannot | ~5-6 h | ~3 h | **built and merged 2026-12-04** (`13edd94`: the rule picks `corridor_2024_12_19-10_02_15`, 6,039 rows against official val's 6,180; 50 tests; the loader checked on the files -- train 9 recordings, 42,842 rows); **running since 12:36** (`queue_sixth_sense_balanced.py`, gate passed 3,006); **cut to one seed at 13:00 (owner: "for balanced datasets, we normally only test one seed... let's run one seed, then check the results, then try making this split geometry-balanced as well, then test on one seed again")** -- I had queued three. Early read: its new val reads stage 2 at 85.99%, as easy as official's, so the 18-minute leak may not be what made val easy; test's room is 2.9% of training (one 1,228-row `lab` recording) where val's corridor is ~90%. Next, after seed 0's readings: the split made geometry-balanced as well, one seed. **Seed 0 read, 15:19** (`CHANGELOG.md`): tracker crop 39.11 / 56.43, OptiTrack crop 27.43 / 40.93, wrapped circle 60.24 / 60.01, val 89.31 / 87.42 -- inside official's spread on every view, so the leak was not the gap's cause; **the geometry-balanced version agreed as item 182** |
| 4 | 182 | **Sixth-Sense `geometry-balanced`: sessions whole and every split's scan geometry balanced** (owner, 2026-12-04: "try making this split geometry-balanced as well, then test on one seed again"; test may change and sizes are the tightest feasible, the owner's picks) -- what: measured on the files, a scan is enclosed when its median return within 10 m is under 2.28 m (official train's p10, DROW's rule); Sixth-Sense is 7.8% enclosed overall, but its official test, the OptiTrack `lab` recording, is **0%**, so no split keeping that test can be geometry-balanced; test's room is also 2.9% of training rows and test is the least crowded (0.45 tracker people per row against 0.67-1.04 in the corridors). How: `drow_geometry_partition.solve_partition` over Sixth-Sense's sessions -- a session (room and day) never crosses a split, every split's enclosed share within 2 pp of 7.8%, the fewest rows moved from official, sizes at the tightest tolerance the solver admits; a generated table beside `SIXTH_SENSE_PARTITIONS`; the default label source on test becomes the tracker wherever test is not all OptiTrack-equipped `lab` recordings; tests first; **each split's rows, rooms, enclosed share and people per row reported to the owner before training**; then one seed, scored on the tracker crop (val's setup) against official and `balanced`. Why: to tell a geometry or room shift from a model weakness | ~2 h | ~3 h | **built and merged 2026-12-04** (`af710da`; 106 tests; sizes +-75%, the tightest feasible: train 32,669 rows 8.1%, val corridor 12-17 10,173 rows 6.5%, test corridor 12-19 + lab 01-29 14,374 rows 8.0%); **the owner's go 2026-12-04, launched** (`queue_sixth_sense_geometry.py`, one seed); **read 17:17** (`CHANGELOG.md`): test 48.58 / 64.62 on the tracker crop, val 76.07 / 72.19 -- stage 2's val now predicts its test (7.6 pp, against 27-31), the memory still -16.0 pp; **held (owner, 2026-12-04): no decision on Sixth-Sense -- which split it reports, or anything written about it -- until its memory gain is positive and explained**, which is item 184 |
| 4 | 184 | **why the memory loses on Sixth-Sense** (owner, 2026-12-04: "we will have to dig into these results and understand why is memory losing. We can't report a negative value without a proper explanation. Maybe we should also try the DROW-style parameters for Sixth Sense as well (normalisation, etc.)... We should not make any decisions on Sixth Sense until we have a positive memory gain") -- what: on every split the memory gains 3.9-4.7 pp on val and loses 13-17 pp on test (crop, tracker labels); stage 2's val now predicts its test (item 182). How: (a) done 2026-12-04, no training (`CHANGELOG.md`, "Why the memory loses on Sixth-Sense's crop"): the memory reads an old slot as a person, and on the crop old slots are seldom people -- the head pans, so people start new slots each time they come back into view while fixed objects keep theirs, and the test lab's objects score like people (0.71 against val's 0.255); without the false positives on slots of 5 s and over the crop's loss closes on every seed (-0.9 / -3.9 / +0.6 pp) and so does the full circle's seed-1 loss; the people are the most predictable of four datasets; stage 2 has a candidate on 84.7% of test's crop people, so the rest of the gap is ranking. (b) chosen with the owner from what (a) found, then a one-seed screen -- the options: the memory reading stage 2's features (it is featureless, so a standing person and a fixed object look alike to it); the full circle as the memory's input with the loss kept to the window (the crop is a protocol, not a deployment, and there the memory gains on two seeds of three); slot age kept from deciding a score on its own; or DROW's stage-2 levers against the lab's confident objects (the per-beam normalisation, kernel 5, the transplant / roll levers, densified labels, the floor); (c) once the gain is positive and explained, Sixth-Sense written up the way the other datasets now are (`docs/PAPER.md`, "The same detector on DROW and JRDB"): its official split, then the fixed one, with the flaw it removes -- val a near-replay of a training session 18 minutes earlier, and OptiTrack's test leaving a person unlabelled whenever their marker is lost (one of three on 37.9% of rows). Why: a negative component cannot be reported without its cause | -- | ~1 day | **(b) closed 2026-12-05** (`CHANGELOG.md`, "Feeding Sixth-Sense's memory more does not fix it"; seed 1): neither option gains inside the camera window -- stage 2's features -10.4 pp on fold network 0 (featureless -6.2), the memory fed the full circle -12.5 (phase 4's -9.6) -- while both gain outside it (+5.2, +4.9) and on the full circle (+2.7, +1.3, phase 4's -5.1 turned); every loss closes to -1 to -3 pp without the false positives on slots of 5 s and over, and the full-circle memory heads its ranking with five fixed spots of the test lab. Stage 2 alone is now scored inside the window too (it was charged for the whole circle). **The no-training reading closed 2026-12-05** (`CHANGELOG.md`): training shows the memory such objects (99 a 1,000 frames) and it pushes them down below a stage-2 score of 0.95; the test lab's rate at 0.95 and over read 7.6 times training's. **What set test apart, found 2026-12-05** (`CHANGELOG.md`, "Sixth-Sense's test recording has a frozen front laser"; owner: "what is so much different in train and val from test?"): the test file's front laser repeats one scan for its first 140 s (rows 1-1,400) while the robot drives; there the people vanish (21% of labels with a return near them, 99.3% elsewhere) and the frozen scene sits on old slots -- 57-78% of the person-like old-slot objects. Without those rows the crop's loss is -1.75 / -9.20 / -0.68 (seeds 0-2; tracker -0.55, `geometry-balanced` -0.27), the memory fed the full circle gains inside the window (+4.44 / +5.49 tracker), and stage 2 rises 13-18 pp; seed 1's remaining loss is in false positives past 3 m; `geometry-balanced`'s held-out corridor day gains +2.50. The owner's reshuffle does not apply: the property is a sensor fault in one file, not the room's. **The frozen rows' treatment was built and every figure re-scored as row 186** (2026-12-06, `CHANGELOG.md`): without them the crop's loss is -2.20 / -9.73 / -1.09 and the memory trained on the full circle gains inside the window at seed 1 (+3.84, tracker +5.06). **Waits on the owner**: row 186's default; then seed 1's loss past 3 m, (c) and row 185 |
| 4 | 185 | **the memory's ranking read on DROW, FROG and JRDB** (owner, 2026-12-04, after row 184 (b)) -- what: whether their memories also read an old slot as a person, and how much of their gain (+15.5 / +4.8 / +4.8 pp at phase 4) rests on old slots, where Sixth-Sense's crop showed it fails. How: `sixth_sense_ranking.py` widened to any dataset (renamed, since it is no longer Sixth-Sense's; tests first), phase-4 seed 0 of each, no training; then whatever lever (b) adopts, read on them. Why: a lever that fixes Sixth-Sense must not cost the others, and a gain resting on slot age alone breaks in any room whose fixed objects stage 2 takes for people | -- | ~2 h | agreed; after row 184 (b) |
| 4 | 186 | **Sixth-Sense's test without its stalled front laser** (owner, 2026-12-05: "Do you think we could try to 'sanitize' the dataset instead (remove the faulty records)? Also let's try your proposal") -- what: two variants of every Sixth-Sense partition, keyed to a condition a robot can measure on itself -- **a stalled laser**: a raw laser (front or rear) repeating the row before exactly on over half its valid beams for 2 s or more (`STALL_S`; the test's front laser for its first 140 s, and nothing in train or val, whose longest repeat is 0.9 s, `corridor_2024_12_12`, so no trained checkpoint changes). `<partition>-sanitized` (the owner's) drops the stalled rows from the data, refused mid-recording where it would join rows across a time gap; `<partition>-stall-unscored` (the agent's) keeps them as input and leaves them unscored, as DROW's unannotated scans are, so the memory still carries what it saw there into the live rows. How: `stalled_rows` and the variants in `sixth_sense_dataset.py`, tests first; `SIXTH_SENSE` lists them so every reader takes them through `--frog-mode` and the candidate caches key them apart; `sixth_sense_ranking.py` resolves their recordings; the authors' model re-read with `--partition` (their own scorer stays on the released file); checked on the files (only the test lab stalls, raw rows 0-1,400; sanitized keeps 6,934 rows and 2,342 of 2,902 crop labels); then every Sixth-Sense test figure re-scored on both variants, no training (`queue_sixth_sense_stall.py`: each released `score` job with only `--frog-mode` and `--out` changed, 42 figures x 2 plus the authors' model; stage 2 alone is read on both too, since the memory's jobs build both variants' candidates anyway, and its stride-1 figures agreeing between them checks the variants). Why: the stalled rows are a sensor fault, not data the detector could read; which variant ends as the default, and how the official figure is reported beside it, is the owner's call on the numbers | ~2 h | ~3 h | agreed 2026-12-05; built (`4ef420e`) and **re-scored 2026-12-06** (85 jobs, none failed; `CHANGELOG.md`): the two variants read alike (stage 2 identically, the memory within 1 pp); three seeds sanitized, circle 72.18 +- 3.65 (gain +2.82), crop 50.25 +- 2.64 (-4.34), tracker 69.19 +- 1.41 (-3.87); the authors' model 64.53 inside the window, 71.68 on the circle. **Waits on the owner**: which variant reports Sixth-Sense's test -- `-stall-unscored` (the agent's pick: the recording the robot had, and the one a mid-recording stall does not refuse), `-sanitized`, or the test as released with the fault beside it -- and whether the memory trained on the full circle, the one reading that gains inside the window (seed 1: +3.84, tracker +5.06, circle +5.56), is finalised on seeds 0 and 2 |
| **5. third party, one seed each** | 103 | LFE on DROW, a port of their code, its result left as it is | not measured | ½-1 day | agreed |
| 5 | A32c, A32d.2 | LFE's PyTorch port and LFE-PPN's mislocalisation at 0.3 m on FROG -- investigated, since FROG's training is published | -- | with 103 | agreed |
| 5 | 135 | **DR-SPAAM retrained on DROW** -- how: its released recipe, one epoch timed before the rest; why: the like-for-like temporal reference, which today is its published weights scored here (69.08%) | 1 h, then ~10-30 h (unmeasured) | ½ day | agreed |
| 5 | 136 | **DROW3's cutout retrained on FROG** -- 97's last cell: FROG's published `T=1` is 73.9%, and at 120k frames its cutout cache is ~19 GB, so `--no-frame-cache` or a frame stride | not measured | ½ day | agreed |
| 5 | A48.6 | DR-SPAAM's windowed `T > 1` evaluations on corrected odometry | a few hours | small | agreed |
| 5 | 137 | **every third-party detector timed on DROW's and JRDB's own scans** -- why: today's CPU table is FROG's 720 beams only | ~2-3 h | -- | agreed |
| 5 | 159 | **Li2Former retrained on DROW under its published recipe** (proposed 2026-11-26, for the phase-5 discussion) -- what: the authors' network (`OfficialLi2FormerDetector`) trained as their paper's Section IV-A3 states: Adam, batch 16, 40 epochs, learning rate 1e-4 decayed per iteration to 1e-6, `T=5`, the AFM at alpha 1.5 / delta 0.33; how: one epoch timed and its memory measured first, since batch 1 took 2.09 GiB a frame here and batch 16 may not fit this GPU's ~10.7 GB, in which case the largest batch that fits, stated as the departure; why: the reproduction (48.1% against 76.4%) trained at batch 1 for 12 epochs, where the batched-spatial encoder has no other sample to attend to, so it never trained the mechanism the paper adds -- with the recipe now published, the owner's third-party rule (investigate where training is documented) applies | not measured | ½ day | proposed |
| 5 | 160 | **JRDB from a knee-height slice of its 3D point cloud, as a second JRDB partition** (the owner's idea, 2026-11-26) -- what: Li2Former's JRDB input (its Section IV-A1): a 10 cm horizontal slice "around human knee position" of JRDB's Velodyne clouds, read as a 360 deg 2D scan, labels under four points ignored -- a second JRDB partition beside the 2D lasers, as FROG has `balanced` and DROW `geometry-balanced`; how: the clouds come out of the rosbags already on disk (`unpack_jrdb.py` reads them); the slice height, the ring source and the angular binning are not in the paper or its code, so they are chosen and stated; one seed of the frozen recipe, then the cutout reference on it if the owner wants the like-for-like; why: a second sensor model for one dataset, and the input Li2Former's 81.4% and its baseline rows were measured on (DROW3 `T=5` 76.5%, DR-SPAAM 76.8% there, against 82.9 / 84.9% on the 2D lasers), so the comparison becomes approximate rather than impossible. **Optional (owner, 2026-11-26): the real 2D lasers matter more** | ~4 h a seed, plus extraction | ~1 day of code | optional |
| 5 | 79 | a checkable citation for every published cell | -- | ½ day | agreed |

#### 1. Open rows in detail

| id | what | gate | excludes | condition | cost |
| --- | --- | --- | --- | --- | --- |
| **79** | give every `published` cell of the accuracy table a citation that can be checked -- **leads found 2026-11-25**: JRDB's DROW3 / DR-SPAAM cells are **cited to Jia et al., ICRA 2021, Table II since 2026-11-26** (the same 2D-laser input, test sequences and visibility rule as this project's JRDB; 82.9 / 84.9% are its "3D annotation" rows); Li2Former **checked against its PDF 2026-11-26** (the owner found it; `references/`, uncommitted): its 76.4% is person AP (Table I, Li2Former-A `T=5`), equal to DROW3's agnostic AUC by coincidence; its JRDB 81.4% is on a 10 cm knee-height slice of JRDB's 3D point cloud and is marked not comparable (`docs/RESEARCH.md` section 3.3.2) | -- | not a re-measurement -- a sourcing pass over figures already quoted | a cell names paper, table, row, split, radius and the configuration it was published at, or it is deleted | ~half a day, no GPU |
| **123** | **what JRDB's false positives sit on** (owner, 2026-11-14: "inspect the false positives by comparing their locations to the actual images") -- what: the whole detector's 3.8 false positives per test frame at peak F1, 2.6 of them on no label within 1 m and 2.2 of those within 5 m (A63.3 a), sorted into furniture or fixtures, people JRDB left unlabelled in 3D, the robot's own surroundings, and the rest. How: no download is needed -- every test bag carries the stitched 360-degree panorama (`ros_indigosdk_node/stitched_image0`, ~15 Hz), the ten cameras and both Velodynes, and `labels_2d_stitched` / `detections_2d_stitched` are unpacked. First an automatic pass over every false positive: is its bearing inside a JRDB 2D person box on the panorama of the nearest frame (DR-SPAAM's `jrdb_transforms` projects into the stitched image), and how tall is the Velodyne return above its ground position (a table top under 1 m against a person's 1.2-2 m); then a rendered sample for the owner -- panorama crops with the bearing marked beside a top-down laser view, stratified by range and recording. `opencv-python` and `matplotlib` are already declared. Why: if a real share is unlabelled people, part of the precision deficit is the labels' and says so as a dataset property; if it is furniture or table legs, it is the model's, and it tells row 122 what to aim at | none: the checkpoints and the files exist, and the cutout's false positives are sorted on file (`results/jrdb_visibility.json`), so both detectors are sorted the same way | not a relabelling of JRDB, and not a change to the scored protocol, which stays DR-SPAAM's | the category shares decide where the gap sits: architecture limit or dataset fault, part by part | ~half a day of code, CPU only |
| **103** | **LFE trained on DROW** -- **proposed again 2026-11-11 as an optional check, **agreed 2026-11-17 for phase 5, one seed, its result left as it is**; earlier: item 107 found the causes in our own architecture, so this is now a second whole-scan model's reading rather than the fallback; after JRDB finishes downloading, since the TensorFlow install is network-heavy; its own venv approved 2026-11-09** -- the owner's strongest evidence (2026-11-08): a *published* full-scan model failing to transfer on DROW would show DROW suits full-scan models poorly independently of ours. Train LFE on DROW with its own released trainer (`robotics-upo/2DLaserPeopleBenchmark`, Keras), score it on DROW train and test, and score its released FROG weights on FROG's train split, so LFE has a train/test ratio on both datasets. LFE is the right test: 53,258 parameters, whole-scan context through a global max broadcast into every block (`docs/RESEARCH.md`'s graph) | a Keras environment beside `.venv` (unmeasured: TensorFlow has no ROCm path on Windows, so CPU, plausible at 53k parameters), or A32c's PyTorch port | not 101's LFE-shaped arm, which is LFE's input and widths on our topology. Their trainer runs as released, defects reported rather than fixed (`SegDataGenerator` never shuffles, `memory/static-detector-diagnosis.md`) | LFE's DROW ratio near ours (2.16) and far from the cutout's (1.05) -> full-scan models transfer poorly on DROW whoever designed them; near the cutout's -> the problem is our architecture's own, and a global-max context is not what memorises | ~half a day for the environment and the export, plus training (unmeasured) |

#### 2. FROG residue -- single measurements the closed items left behind

| id | what | gate | excludes | condition | cost |
| --- | --- | --- | --- | --- | --- |
| **A48.6** | DR-SPAAM windowed evaluations at `T > 1` on DROW and FROG, on corrected odometry | -- | **absorbs A47's remainder**: time the **streaming** form in the same pass, since the windowed row overstates its cost by encoding ten scans per frame where the published detector encodes one | a change beyond the third significant digit is itself a finding to write up | hours |
| **A32c** | port LFE to PyTorch from its own ONNX graph | -- | the architecture funnel that also wanted it closed 2026-10-10; what is left is the **retrainable static control** of the four-cell rule (`memory/interpreting-evaluation.md`), and since 2026-11-08 a route to 103's LFE-on-DROW cell | **attempted and stopped, and this is the resume point**: 29 convolutions reproduce in order, but two blocks' dataflow needs a shape-inference pass over the graph first (`docs/PAPER.md`). Until that is done every LFE comparison is against LFE as published, which is the fair comparison and stated there as a limitation. Gate before use as a control: from-scratch training on `official` must land near the published 64.9 / 66.5% | a shape-inference pass, then the weight-port check |
| **A32d.2** | our LFE-PPN is mislocalised -- -0.6 pp at `d = 0.5` but **-9.4 pp at `d = 0.3`** | A32c | do **not** re-calibrate by fitting residuals: tried, and a metric association radius caps angular residuals at ~`r/d` and fakes a metric-looking convention whatever the truth | settled by reading the target encoding out of the graph during the weight port, not by a sweep | with A32c |
| **A49.a** | move the baselines' missing-return clamp into their own preprocessing | -- | the loaders stop preprocessing; `DatasetSpec` already states the limit per dataset | one baseline re-run must come back unchanged, and it must read a train/val file too, since 61.0 m is never clamped | ~1 h |
| **A49.b** | odometry-compensated jitter | -- | today's jitter figures are upper bounds that include the robot's own motion | build it **only if** some dataset's jitter comes near the 0.5 m match radius; FROG's is 9-20 mm and JRDB's median 4-17 mm (2026-11-27), so neither | -- |

#### 3. Writing, and what is the owner's

| id | what | gate | condition |
| --- | --- | --- | --- |
| **pre-print** | the FROG pre-print itself | nothing -- the other datasets run **beside** the writing and never gate it | the one caveat it must carry: the six design arms ran with the `selective` recurrence, which minGRU replaced on 2026-10-23 on a 0.52 pp tie (`memory/slot-design-evidence.md`) |
| **A53** | rewrite `docs/RESEARCH.md` around TAKHeLiPeD | -- | the header note landed 2026-09-23; the body still argues the superseded framing |
| **A54** | a formal bibliographic reference for prof. O. Aycard's `AlgorithmicDetector` | -- | **owner's.** Cite as personal communication until it arrives; the credit itself is already stated everywhere |
| **review** | the owner's read of `docs/PROPOSAL.md`, and the pre-print's own read-through | -- | **owner's** |
| **A33's rule** | *(not a task)* a ranking test is not trusted until it is validated against a known-good ranking -- the one thing the closed funnel leaves behind | -- | applies to any future cheap screen, which is why it outlived A33-A36 |

#### 4. Parked, each with its trigger

**The two transfer regimes were parked here on 2026-11-06, by the owner.** The DROW cell is **native-only**:
item 72 already trained from scratch on DROW with no pre-existing weights, which is the measurement the owner
wants, and the two rows that would have initialised from FROG cost ~13 h plus code to answer a question about
**DROW's training-set size** rather than about this architecture.

| id | what | trigger that un-parks it |
| --- | --- | --- |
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

### A48. Re-run everything downstream of the two heading-wrap fixes

**What.** Two bugs fixed 2026-09-14 (`CHANGELOG.md`): `FROG_Dataset._load_odom` interpolated heading straight through 0° at every ±180° crossing (54 single-frame jumps above 2° on the test recording, up to 144°; now 2), and `cutout()` shifted windows by an unwrapped heading difference (a 2π shift at a crossing). Every stored number computed through either is stale, by an amount expected to be small (~0.14% of FROG frames) but unmeasured.

**How.** Re-run and diff against the documented numbers, cheapest first; a change beyond the third significant digit is itself a finding to write up:

1. `tracker_sweep.py` -- the SORT exchange rates (3.8 / 9.8) in `docs/PAPER.md`.
2. `persistence_map.py` and `--background` (A41 0.57, A44 1.90).
3. `temporal_oracle.py`, `horizon_sweep.py`, `horizon_sweep.py --discrimination` (A45 2.54 / 4.20).
4. `motion_analysis.py --people / --phantoms / --headroom`, `phantom_analysis.py` (`memory/dataset-properties.md`).
5. `slot_budget.py` and `--memory` (`PROPOSAL.md` §5.5).
6. DR-SPAAM windowed evaluations with `T > 1` on DROW and FROG (overlaps A47 -- do them together).

Trained `--align-scans` checkpoints saw the bad headings in the windows touching a crossing; they are not worth a retrain for that alone and go stale with the next retrain sweep (§B).

**Status 2026-09-15: items 1-5 re-run (13 scripts, all exit 0; logs to be written up); item 6 open.** First read against the documented numbers:

- SORT (`tracker_sweep.py`): AP up 0.1-0.9 pp at every `min_hits`, FN slightly down; LFE-Peaks at `min_hits = 3` now 63.7% AP, 1.430 FP / 0.715 FN per frame, exchange rate 4.06 against the documented 3.85. Qualitative claims hold.
- Unchanged: recall oracle +9.6 pp to 85.5%; phantom trails (67.7% of detections on trails of 1 s or more, 89.7% removable at 30 s, LFE-Peaks' longest 36.7 s); persistence map (0.50 m, 30 s: 73.9% removed, recall 23.2%); phantom recurrence 88.3% / 77.6%; people moved < 0.5 m (67.4 / 47.0 / 36.5 / 30.3 / 15.3% at 1-30 s, documented 67.3 / 46.6 / 36.0 / 29.5 / 16.3%); motion headroom within 0.2 pp.
- Changed: person trajectories 1,087 -> 888, median 4.9 s -> 6.8 s, max 67.7 s -> 74.8 s, 3.6% -> 4.6% reaching 30 s (fewer broken tracks); background model best 1.90 -> ~1.80 (LFE-PPN 3.32 -> 2.92).
- **Slot occupancy fell sharply and `PROPOSAL.md` §15's unexplained spike is gone** -- it was the heading bug breaking association. At a 10 s retire window, p99 / max slots: people 31 / 40 -> **16 / 19**, LFE-Peaks 55 / 79 -> **39 / 44**, LFE-PPN 105 / 164 -> **73 / 112**; the people p99.9 jump from 0 s to 1 s is now 9 -> 10, not 9 -> 28. Memory replay at 256 slots: LFE-Peaks 21.6 / 73 / 91 -> **20.4 / 49 / 54**, LFE-PPN 79.1 / 179 / 256 -> **76.0 / 151 / 172**, and **no slot is ever replaced** (LFE-PPN person-slot replacements 2 -> 0), so the rule-versus-oracle comparison in `PROPOSAL.md` §5.5 no longer tests anything; coverage of missed people unchanged (71.7% / 90.6%).
- **Closed 2026-11-27:** the displacement oracle's fall from 4.20 to 2.58 is not reproducible from any change on record, and no bug was found in today's code (`CHANGELOG.md`, 2026-11-27).

**Why.** `AGENTS.md` rule 3 and the evidence rules: the paper's exchange-rate tables and the §2.4 numbers the proposal is argued from must be measured on correct odometry before they are quoted.

### A54. Get a formal citation for `AlgorithmicDetector` from prof. O. Aycard — **owner's to answer**

**What.** The rule-based detector this repo ports is **prof. O. Aycard's** algorithm and implementation; the only attribution that exists is the header comment in `library/cpp_core/sources/detector.cpp` ("Person detector using 2 lidar data / Written by O. Aycard"). The credit is now stated in `README.md`, `AGENTS.md`, `docs/RESEARCH.md` §2.1 and §2.2, `memory/performance-log.md` (footnote 0), `memory/detector-architectures.md`, `memory/deployment.md`, `detector.hpp` and the Python wrapper's docstring.

**What is missing:** a bibliographic reference — a paper, a technical report, a thesis, or an explicit "unpublished, cite as personal communication". Nothing of the sort is in the repository, and inventing one would be worse than having none.

**How.** Ask him. Then put the reference in `docs/RESEARCH.md` §2.1 and §9, and replace the "still to be obtained" notes that point here.

**Leads found 2026-09-28, none of them the reference.**
His laser tracking work: Vu & Aycard, *Laser-based detection and tracking moving objects using data-driven Markov chain Monte Carlo*, ICRA 2009 (single-layer laser, vehicles); Gómez, Aycard & Baber, *Efficient Detection and Tracking of Human Using 3D LiDAR Sensor*, Sensors 23(10) 4720, 2023.
Neither describes the two-2D-LiDAR leg-and-chest detector, so they are context for the question, not an answer to it.

**Why.** Every other detector in the comparison is cited to its paper; this one is cited to a source-file comment. That asymmetry is fine internally and not fine in anything published.

**Blocked on the owner**, not on effort.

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
  17,665 of them on DROW against FROG's 108,356, so an arm is ~15 minutes. It is running as this is written.
- ~~Retrain `FullScanTCN` and `TemporalUNet` at real-odometry `dtime=5`~~ **removed 2026-11-05**: item 32
  retired both detectors on 2026-10-31, so there is nothing to retrain.

**The caveat that stays.** Every FROG checkpoint trained with `--align-scans` before 2026-09-14 saw wrongly
interpolated headings in the windows touching a +-180 deg crossing (A48). The next sweep retrains on the fixed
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
