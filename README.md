# lidar-vision — TAKHeLiPeD

A research project on **person detection from knee-height 2D LiDAR data**, of the kind carried by mobile service robots.
Its contribution is **TAKHeLiPeD**, a streaming detector that carries an explicit, learned **object memory** across seconds to a minute of scans, so that a chair the robot has watched for half a minute stops looking like a person.
It is benchmarked against the published DROW3, DR-SPAAM, Li2Former and LFE-Peaks/LFE-PPN detectors, among others, on FROG, DROW, JRDB and Sixth-Sense; the table is [`docs/COMPARISON.md`](docs/COMPARISON.md).
The surrounding pipeline (detection, tracking, a follow-me behaviour) also runs end-to-end on a real mobile robot (RobAIR) over ROS.

## The name

**TAKHeLiPeD** — **T**(emporal) **A**(daptive) **K**(nee-)**He**(ight) **Li**(dar) **Pe**(rson) **D**(etector).
Pronounced *TA-KHé-Li-PeD*.

It names the detector that the older documents call "the three-horizon detector", and since 2026-10-11 the code says so too: the package is `takheliped`, the module `takheliped.py`, the trainer `train_takheliped.py`.
**One path keeps the old word on purpose**: `checkpoints_three_horizon/`, because every checkpoint on disk stores the absolute path of the stage 2 it was trained on, and `coarse_e2e.py` resolves it — renaming the directory would dangle ~30 runs' provenance for a name nobody outside this repository sees.

## How it works, in one paragraph

`detections, state = model.step(scan, odometry, state)` — one raw scan in, a detection list and a fixed-size state out, at constant cost per frame.
**Stage 1** turns each beam into 10 features with no parameters, after mapping every dataset's "no return" encoding onto one value, so the model is fed raw scans.
**Stage 2**, a single-scan ConvNeXt 1D U-Net over the whole scan (0.96 M parameters) with DROW's vote head, emits candidates, sub-threshold ones included; it has no state.
**Stage 3**, an **object memory** (~44 k parameters, 64 slots in room coordinates: rule-based bookkeeping, a minGRU recurrence and a distance-biased recall attention), rescores those candidates from what it remembers of each place.
The architecture as built, and the parts switched on per dataset by a measured property, are [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the problem, the temporal horizons it is built on, how the design was reached and what the results show are [`docs/RESEARCH.md`](docs/RESEARCH.md).
For how this differs from the cutout-based baselines, see [`memory/detector-architectures.md`](memory/detector-architectures.md) and [§7 of the research write-up](docs/RESEARCH.md#7-the-published-detectors-and-how-faithfully-they-are-reproduced).

## Results

**Person AP at a 0.5 m match radius on every annotated test frame, the whole detector**, mean ± sd over seeds; the speed is the median on four CPU threads of a Ryzen 7 5700X, one scan at a time.

| dataset | **TAKHeLiPeD** | CPU ms / frame (scan period) | the strongest other figure |
| --- | --- | --- | --- |
| FROG `official` | **87.56 ± 0.11%** (3 seeds) | 10.55 (25) | DR-SPAAM `T=5`, 75.6% *(published)* |
| DROW `official` | **76.67 ± 1.06%** (5) | 8.58 (78.7) | Li2Former, 76.4% *(published)*; DR-SPAAM's released weights read 69.08% here |
| JRDB, its two 2D lasers | 76.03 ± 1.01% (3) | 14.48 (66.7) | DR-SPAAM, 84.9% *(published, trained on 17 recordings to our 14)*; retrained here and decoded as their authors decode, DROW3 83.29% and DR-SPAAM 83.04% |
| Sixth-Sense, the full circle | 74.50 ± 4.11% (3) | 10.81 (100) | DR-SPAAM retrained here, 79.69% |

The full table, every detector on every dataset and split with each published figure's source, is [`docs/COMPARISON.md`](docs/COMPARISON.md).
A *published* figure is its authors' own, through their pipeline, and is not directly comparable for the reason its footnote there gives.
Every speed, ours and the third parties', comes from one matched session on an idle host (2026-12-21); the two networks retrained after it were timed the same way on 2026-12-22, and five cells whose decoding changed on 2026-12-23.

- **The temporal gain is the memory's.** On the same stage-2 candidates it adds +4.8 pp on FROG, +13.5 on DROW, +4.8 on JRDB and +5.1 on Sixth-Sense's circle; on FROG a tuned ByteTrack + CBMOT on those candidates bought +1.33 pp where the memory bought +3.49 ([§6.1 of the research write-up](docs/RESEARCH.md#61-frog-the-three-results-and-the-bound), measured on the architecture frozen 2026-10-30).
- **Where it does not lead.** On Sixth-Sense, DR-SPAAM, DROW3 and LFE-Peaks trained here on the same labels read 78-80%, and the gap lives outside the camera's window, where no training label reaches; on JRDB DROW3 and DR-SPAAM, retrained here and decoded as their authors decode, read 83.29% and 83.04%, level with their published figures; this project's own vote grid, which until 2026-12-23 could not see 13% of JRDB's people, had read them at 71.71% and 70.91%.
  The JRDB gap lies between 3 and 10 m, where stage 2 fits the training recordings as well as the cutout and loses twice as much on new ones ([§6.4](docs/RESEARCH.md#64-jrdb)).
- **The cost.** Every row fits its sensor's period on four CPU threads, at 52% of FROG's 25 ms at the 99th percentile at worst; on the same CPU a FROG frame takes DROW3's per-beam cutouts 143 ms at one scan (360 ms at its released five) and streaming DR-SPAAM 177 ms, while LFE's graphs take 1-2 ms.
- **The weights** of every seed are exported to `weights_archive/` (outside git) and stay unpublished until each dataset's licence is checked.

The regime behind every number, and the caveats that stop two of them being compared: [`memory/performance-log.md`](memory/performance-log.md) and [`memory/interpreting-evaluation.md`](memory/interpreting-evaluation.md).

## Documentation

| Document | What it holds |
| --- | --- |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | the research write-up: the problem and its metric, the phantom finding, the datasets and their splits, the idea, how the design was reached and what was tried on the way, what the results show on each dataset, how faithfully the published detectors are reproduced, related work, limitations, future work, how to reproduce the numbers, and sources |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the detector as built: every stage, the parts switched on per dataset and when, each dataset's values and results, its cost, and how to train it |
| [`docs/COMPARISON.md`](docs/COMPARISON.md) | every detector on every dataset and split, with each published figure's source and the host the speeds were timed on |
| [`docs/ROS_IMAGE.md`](docs/ROS_IMAGE.md) | building and running the ROS/Docker deployment |
| [`utils/README.md`](utils/README.md) | every script, grouped by what it is for: training and scoring, the datasets, the comparison, the research analyses, the job chains |

Within the write-up:

| Question | Section |
| --- | --- |
| The whole argument, on one screen | [Summary](docs/RESEARCH.md#summary) |
| What problem this is, and how it is scored | [§1 The problem](docs/RESEARCH.md#1-the-problem) |
| Why the false positives are the error to attack | [§2 The phantom finding](docs/RESEARCH.md#2-the-finding-the-work-starts-from-phantoms-the-benchmark-cannot-see) |
| How each dataset is split, and why | [§3 Datasets and splits](docs/RESEARCH.md#3-datasets-and-splits) |
| How the design was reached, and what was tried and dropped | [§5 How the design was reached](docs/RESEARCH.md#5-how-the-design-was-reached) |
| How DROW3, DR-SPAAM, Li2Former and LFE work, and how faithfully they are reproduced | [§7 The published detectors](docs/RESEARCH.md#7-the-published-detectors-and-how-faithfully-they-are-reproduced) |
| Where this sits in the literature | [§9 Related work](docs/RESEARCH.md#9-related-work) |

The rest:

- [`AGENTS.md`](AGENTS.md) — orientation, repo layout, and the working rules
- [`memory/`](memory/README.md) — the knowledge base: how things work now, the house rules, the environment traps, and what was tried and rejected
- [`CHANGELOG.md`](CHANGELOG.md) — what changed, when, and the evidence
- [`TODO.md`](TODO.md) — what's open

**On older documents.** Three whole-scan architectures preceded TAKHeLiPeD ([§5.1](docs/RESEARCH.md#51-a-first-line-of-work-whole-scan-networks-over-a-window-of-scans)).
**Two of them, `FullScanTCNDetector` and `TemporalUNetDetector`, were retired on 2026-10-31**; their code last existed at commit `98b0716`.
**`SpaceTimeCNNDetector` stays in the registry**, because the history ablation that reorganised this project was measured on it, and keeping the class is what keeps that decision reproducible.
Every accuracy number the three carried is retracted, not quoted as a result.

## Setup

Python 3.12, from the repository root, either way.
On any platform, with PyTorch from PyPI (the CUDA build on Linux, the CPU build on Windows and macOS):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r utils/requirements.txt                    # .venv/Scripts/python.exe on Windows
```

Or as on the host every number here was measured on, Windows 11 with an AMD GPU through ROCm 7.2.1:

```bash
py -3.12 -m venv .venv                                                       # 3.12 explicitly; see memory/gotchas.md
.venv/Scripts/python.exe -m pip install --no-cache-dir -r requirements.txt
```

Both install the same packages at the same versions, PyTorch's build aside, and the library with them.
The library's first install downloads DROW and FROG with the published weights, about 2 GB, and Sixth-Sense's 3.5 GB of recordings into `library/takheliped/include/`; JRDB needs its authors' registration and is unpacked by hand ([`memory/commands.md`](memory/commands.md), "Install and build").
The trained weights are not in git; what a fresh clone needs besides the code, and where each piece comes back from, is in [`memory/commands.md`](memory/commands.md), "From a fresh clone".
No secrets to configure — this project has none (`AGENTS.md`).
GPU is auto-selected CUDA/ROCm -> DirectML -> CPU; read [`memory/gotchas.md`](memory/gotchas.md) before assuming DirectML training will just work.

## Useful commands

Run the training and evaluation scripts from `utils/` — their relative paths (`../checkpoints`, `../results`) assume it.

```bash
python train_takheliped.py step2                                  # TAKHeLiPeD stages 1-2, the calibration network
python train_takheliped.py step3a --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth   # the object memory on its candidates
python evaluate.py --dataset frog --lfe-peaks --lfe-ppn              # published baselines, no training
python render_video.py --dataset frog                                # render a detection video
```

```bash
.venv/Scripts/python.exe -m pytest tests -q   # from the repo root: ~3,900 tests, CPU-only, no GPU or dataset needed
make launch-docker-local                      # the full ROS pipeline in Docker, laptop only
```

The complete, current reference — every flag, every phase — is [`memory/commands.md`](memory/commands.md).

## Deployment

The ROS pipeline reaches RobAIR via a manually-triggered Docker rebuild, not a CI auto-deploy: `make launch-docker-local` (laptop) or `make launch-docker-robot` (the real robot).
**Only `DrowDetector` is currently wired into it** — TAKHeLiPeD, the tracker and the real-odometry pipeline have never been integrated into a ROS node.
See [`memory/deployment.md`](memory/deployment.md) for what runs, what doesn't, and why.

## Credits

- **The robot's rule-based detector** — the classical leg+chest clustering-and-tracking detector in `library/cpp_core/`, run by the ROS node `algorithmic_detector`, is **prof. O. Aycard's** algorithm and implementation (`sources/detector.cpp`, *"Person detector using 2 lidar data — Written by O. Aycard"*).
  It must be credited to him in anything published from this repository.
  It is not part of the research comparison: it was never published, so it cannot be cited ([`memory/deployment.md`](memory/deployment.md)).
- **DROW3, DR-SPAAM, Li2Former, LFE-Peaks, LFE-PPN and Sixth-Sense's network** are their authors' work, run here from their released weights and code; each is credited with its papers in [§7 of the research write-up](docs/RESEARCH.md#7-the-published-detectors-and-how-faithfully-they-are-reproduced), and every published figure quoted is cited in [`docs/COMPARISON.md`](docs/COMPARISON.md).
- **The FROG, DROW, JRDB and Sixth-Sense datasets** are their authors' and carry their own licences, which every exported weight file records ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), section 7.3).
- **TAKHeLiPeD, and the evaluation and training pipeline around all of the above**, are this project's own.

## License

[MIT](LICENSE)
