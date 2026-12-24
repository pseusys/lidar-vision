# TODO — open work

**Open work only.**
Settled decisions live in [`CHANGELOG.md`](CHANGELOG.md) for what was done, and in [`memory/rejected-ideas.md`](memory/rejected-ideas.md) for what was deliberately not done, both with the evidence.
Every item states **What / How / Why** so a future agent can act on it cold, without reconstructing the reasoning.

## Where the project stands (2026-12-24)

**Paused, with nothing running and nothing half-done.**
TAKHeLiPeD is final: trained at several seeds on all four datasets, its weights exported, and every planned cell of [`docs/COMPARISON.md`](docs/COMPARISON.md) filled and timed.
To resume on a fresh clone, [`memory/commands.md`](memory/commands.md), "From a fresh clone", says what git does not hold and where each piece comes back from.
What is left is below: one change the robot does not run yet, work parked until something triggers it, housekeeping, and one change of direction waiting on a result.

**Numbering.** `A<n>` numbers the items opened before 2026-10-10, a bare number the list of 2026-10-10 and everything added since; `A37` and `37` are different items, both cited in `CHANGELOG.md`.
Numbers are never reused or renumbered, so the gaps a closed row leaves are deliberate; they appear only in this file, `CHANGELOG.md` and commit messages.

| Section | Meaning |
| --- | --- |
| ⚠️ NOT DEPLOYED | State, not work: what is in the repo but inert on the robot. |
| §A NOW | The working queue: actionable this session or in the next few days. |
| Parked | Understood and unblocked, each waiting on the trigger it names. |
| Housekeeping | No trigger: do it when convenient. |
| Direction | Not a task: a change of direction, decided on a stated result. |

---

## ⚠️ In the repo but NOT deployed

One merged change has a different effect on the robot from what is running: the vote grid's growth (2026-12-23), since `deploy/takheliped/nodes/drow_detector.py` decodes through `votes_to_detections`.
Otherwise the DR-SPAAM cutout-normalization fix (`CHANGELOG.md`) doesn't touch `DrowDetector`'s own preprocessing (it's a no-op at DROW's own `window_depth=1.0`), and none of the odometry, tracker, or full-scan-architecture work is wired into any ROS node at all — the node only ever runs the original `DrowDetector`.
That's a structural gap, not a pending deploy — row 200 and the direction below.

| Change | File | Production effect when deployed |
| --- | --- | --- |
| the vote grid grows to every vote within 30 m (`VOTE_REACH_M`) | `library/takheliped/utils/drow_utils.py` | the robot's `drow_detector` reports people more than 5 m behind it and past 15 m to its sides, which it drops today; a frame with every vote inside the old box decodes as before |

---

## §A NOW

*Empty since 2026-12-24*, when a release could be written back as `.pth` checkpoints and a fresh clone's suite stopped failing on files git does not hold (`CHANGELOG.md`).
Put new work here the moment it is agreed, with What / How / Why.

---

## Parked, each with its trigger

| id | what | trigger | cost |
| --- | --- | --- | --- |
| **134** | **The weights published** -- what: every seed of every dataset is exported (`weights_archive/phase4-2026-12-20/` and its ZIP, 26 pairs, `docs/ARCHITECTURE.md` section 7.3) and nothing is published; how: the export as it stands, each pair carrying its dataset's licence; why: DROW's and JRDB's licences make the weights non-commercial and share-alike, and FROG's dataset page states none | Monash's own JRDB terms read, and the FROG authors' word | an afternoon |
| **200** | **TAKHeLiPeD checked in ROS, or at least in its Docker image** -- what: the image runs `DrowDetector` alone, and no number in `docs/` was measured inside ROS; how: a node built on the detector's per-scan `step`, a recorded dataset replayed through `file_loader` into it inside the image (`make launch-docker-local`), its detections and per-scan latency checked against the offline score and the CPU sweep on the same recording, then the same on the robot (`make launch-docker-robot`), `memory/deployment.md`; why: every deployment claim in `docs/RESEARCH.md` rests on offline timing on a desktop, and the ROS `leg_detector` can only be measured fairly inside its own stack (`docs/RESEARCH.md` section 7.6) | the robot available again, or a decision to deploy | ~2 days |
| **208** | **The published-weights test made to fail again rather than skip** -- what: `test_the_published_weights_still_fit_the_default_network` skips when `pip install ./library` has not downloaded DROW's weights, so a fresh clone's suite does not fail on a download (`CHANGELOG.md`, 2026-12-24); how: the skip removed, so a missing download fails the suite; why: those are the weights the robot runs, and the check that they still fit `DrowDetector` matters again once ROS work resumes | row 200 starting, or the other detectors' published weights tested again | minutes |
| **201** | **Pre-training on the target domain** (suggested by a colleague) -- what: pre-train stage 2's backbone on unlabelled 2D scans of the target domain with a task that needs no person labels, then train it to detect people; how: a self-supervised objective such as masked-beam reconstruction or next-scan prediction over each dataset's unannotated scans (about 95% of DROW's are unannotated), stage 2 initialised from it and trained as now, read against the same seed trained from scratch, DROW first since its test places differ most from its training ones; why: pre-training before the downstream task is standard practice in general computer-vision pipelines, and it could narrow the gap between training and test environments, rooms and corridors, that the per-position norm and the wall augmentations address today, and that on JRDB costs stage 2 22.6 pp from train to test against DROW3's cutout's 10.4 at the same fit, most of it at 3-10 m (`docs/RESEARCH.md` sections 6.4 and 11) | work on the detector resuming | a few GPU hours a dataset; ~1 week |
| **204** | **The other DROW3 and DR-SPAAM cells re-read through the grown vote grid** -- what: the vote grid now keeps every vote within 30 m of the laser (`CHANGELOG.md`, 2026-12-23), and the DROW, FROG and Sixth-Sense cells of both detectors were scored before it grew; how: each re-read at its next scoring, with `evaluate.py --upstream-grid` so both decoders' readings land on disk; why: nobody on those test splits stands outside the old box, so only a vote kept behind the robot or past its sides can move a cell, as a false positive, which is not worth a CPU queue of its own | the next scoring of any of those cells | ~4 h CPU |
| **A32c** | **LFE ported to PyTorch from its own ONNX graph**, as a retrainable control -- what: LFE is compared as its authors published it, through their own code; a port would let it be retrained under this project's recipes; how: 29 convolutions already reproduce in order, and two blocks' dataflow needs a shape-inference pass over the graph first (`docs/RESEARCH.md` section 7.4), then the weight-port check; why: the gate before it can serve as a control is a from-scratch training on FROG `official` landing near the published 64.9 / 66.5% | a from-scratch FROG training wanted, with the GPU free for one | a shape-inference pass, then the port check |
| **A32d.2** | **This repository's LFE-PPN is mislocalised**: -0.6 pp at `d = 0.5` but -9.4 pp at `d = 0.3` -- settled by reading the target encoding out of the graph during A32c's port, not by a sweep; do **not** re-calibrate by fitting residuals, since a metric association radius caps angular residuals at ~`r/d` and fakes a metric-looking convention whatever the truth | A32c | with A32c |
| **A49.b** | **Odometry-compensated jitter** -- today's jitter figures are upper bounds that include the robot's own motion; build it only if some dataset's jitter comes near the 0.5 m match radius, where FROG's is 9-20 mm and JRDB's median 4-17 mm (2026-11-27) | a dataset whose jitter nears 0.5 m | -- |
| **74** | **FROG -> DROW zero-shot, and the dt-aware recurrence** -- design below | a reviewer asking for the transfer column, or a second dataset worth transferring between | one stage-3 seed, then inference |
| **80** | **The fine-tuned regime**, initialised from FROG's weights -- design below | a reviewer asking for the third regime; the native baseline it waited on is now the final DROW recipe | ~7 h, and ~10 lines of code |
| **A63.4** | **The slots scored as a tracker on JRDB, by the tracking papers' own metrics** -- IDF1, ID switches and MOTA are measured (`utils/identity_replay.py`); HOTA and OSPA(2) remain, from one more metric pass over the same replay | a reviewer asking for them | one metric pass |
| **A63.5** | **An identity loss from slot tracks** -- a loss that keeps one person in one slot, trained on JRDB's identities, as one stage-3 arm; the gallery repairs churn after the fact, and a memory that held identities itself would need no gallery | work on the identity layer resuming | one seed |
| -- | **Sixth-Sense's identities** -- IDF1, switches and time on target with the adopted gallery on the test recording; `identity_replay.py` needs per-person identities, and whether the processed files carry OptiTrack's marker identities, rather than per-ray presence alone, is unchecked; a second dataset for the identity layer, though three marked people make a thin one | the identity layer evaluated again | ~a day |
| -- | **Per-track adaptive tracker gating** -- `SimpleTracker`'s one fixed `match_radius` cannot work at both fine and wide invocation strides (`memory/rejected-ideas.md`); scale the gate by a track's own speed, or use a Mahalanobis gate, which first needs the filter's `R` and `Q` set in metres for a 2D LiDAR point: SORT's pixel-box noise gives a 99% gate at least 3 m wide here (checked 2026-10-02) | the post-hoc tracker studied again | its own experiment |
| -- | **LFE-PPN's residual DROW gap in this repository's port** -- `LFEPPNDetector` reads 24.0% on DROW after two input bugs were fixed, and has had two unrelated bugs before, so a third is plausible; the comparison reads LFE through its authors' code since 2026-12-11, so this matters only for the port | the port's DROW number mattering again | -- |
| -- | **DROW-native accuracy without per-beam cutouts** -- three unstarted ideas: frame-to-frame difference channels (`frame[t] - frame[t-1]`, post-alignment, in place of raw stacked frames), range and scale jitter augmentation (a whole frame's ranges scaled or offset during training), and a check that the classification loss weights the 20:1 background-to-person imbalance; the cutouts' accuracy plausibly comes from each crop being locally normalised, which is separable from their per-beam cost | work on DROW's accuracy resuming | a screen each |

### The designs kept for rows 74 and 80

**74. FROG -> DROW zero-shot, and the dt-aware recurrence.**
*What*: FROG's model run on DROW test with no DROW training, scored beside DROW's native arm; and `--recurrence selective` against the adopted minGRU on the same row.
*How*: inference only for the transfer; the recurrence row costs **one** stage-3 seed with `--recurrence selective` on the FROG stage 2, since every `selective` checkpoint predates the frozen architecture and setting one against a frozen minGRU arm would confound the recurrence with the backbone.
*Why*: DROW runs at 12.70 Hz against FROG's 40.01 Hz, so a cell reading real elapsed time should survive the rate change where one taking fixed steps cannot; the dt-aware cell has only ever been fed a 1%-spread constant, so this is the only test of it left.
The stake is small: `selective` is the bespoke cell minGRU replaced on a 0.52 pp tie.

**80. The fine-tuned regime.**
*What*: DROW training initialised from FROG's weights rather than from scratch, scored beside the native and zero-shot arms on both label sets.
*How*: one arm at a lower learning rate, stage 2 through the existing `step2 --init` and stage 3 through a `step3a --init` still to write, about ten lines mirroring `step2 --init` (weights only, a fresh optimiser), tested by reproducing the loaded checkpoint's own candidates before it trains.
If it regresses below zero-shot, the fallback is a frozen early backbone with only the later layers tuned: an earlier full fine-tune of a superseded architecture fell to 14.6% against 26.7-28.0% zero-shot, which reads as catastrophic forgetting on a small training set.
*Why*: `memory/interpreting-evaluation.md` states three regimes -- zero-shot, native, fine-tuned -- and this is the only one never measured for this architecture.
*Written down first*: zero-shot beat both other regimes for every superseded architecture, driven by DROW's 17.8x smaller effective training set; so the informative outcome is a win, and a loss confirms what the project already rests on.

---

## Housekeeping

- **A9, the Makefile's Python 3.12 check**: `make venv` creates `.venv` with whatever `python` resolves to, which is 3.14 on the measured host; every pin is tested with 3.12, and the root file's ROCm wheels are cp312-only.
- **A10, `RESULT_CONF` no longer hardcoded in the ROS node**: deployment-side, and nothing reaches the robot until someone rebuilds the image anyway.
- **AL1-AL7, CI and linters**: CI, ruff in CI (it runs locally today, `ruff.toml`), shellcheck, hadolint, a smoke test per detector class, markdown strictness.
- **`duration_curve.py --help` prints a `SystemExit: 0` traceback and exits 1**: its `__main__` wrapper catches `BaseException`; catch `Exception`, or let `SystemExit` through as the ROCm hang workaround allows.
- **C++ modernization**: (1) confirm the C++ side still compiles -- the `build-cpp-static-library` job of `.github/workflows/build-lidar-vision-image.yml` runs `sudo make build-lib`, and its status has not been checked lately; (2) a Meson build for `library/cpp_core/`, the standalone library, while `deploy/takheliped/` stays on catkin, which is built on CMake and has no supported Meson path in ROS Noetic; (3) `clang-tidy`, from `compile_commands.json`; (4) `clang-format`, with a `.clang-format` config.
  Scoped properly when picked up, the Meson and catkin question first.

---

## Direction

### Wiring TAKHeLiPeD into the ROS deployment

Today the robot runs only `DrowDetector`, unchanged in spirit since before this research began (`memory/deployment.md`).
The first step is row 200: TAKHeLiPeD checked inside the Docker image on a replayed recording, then on the robot.
Whether it then replaces `DrowDetector` on the robot, and drives the follow-me behaviour through its slot identities, is decided on that check's result.
