# Every detector on every dataset

*keywords: phase 5, comparison table, accuracy deviation speed, CPU GPU ms/frame, sub-rows, custom splits, published numbers, not directly comparable, PC setup, Ryzen 7 5700X, RX 9060 XT, ROCm*

The final comparison: rows are datasets, sub-rows this project's own splits of them, and columns the detectors this project compares against.
Designed with the owner on 2026-12-10, after phase 4; phase 5 fills it in.
**TAKHeLiPeD's column is to be complete on every row and sub-row; every other column on the rows only.**
Where a cell cannot be measured here it is either left out with a footnote, or carries the authors' own figure, marked as such.

## How to read a cell

- **Accuracy**: person AP at a 0.5 m matching radius on every annotated test frame, the whole detector as deployed.
  It is the same trapezoidal area under a Hungarian-matched precision-recall curve as the papers' AP (`memory/interpreting-evaluation.md`).
- **Deviation**: the sample standard deviation over training seeds, with the number of seeds in brackets.
  A third-party model is trained or scored at one seed, so it has none.
- **Speed**: median milliseconds per frame, scan in and detections out, at batch 1, on the host described below.
  **CPU** on 4 threads, **GPU** on the RX 9060 XT; the CPU is the speed that counts (owner, 2026-10-19).
  Every speed comes from **one matched session at the end of phase 5**, by hand on an idle host: two interleaved rounds, every seed, the CPU under PyTorch's stock CPU wheel and the GPU under ROCm (decided 2026-12-14; the full protocol is `memory/interpreting-evaluation.md`, "The comparison table's speeds").
  The speeds in the table today come from earlier sessions, their CPU rows under `.venv`'s ROCm build, whose CPU matrix products ignore the thread cap; that session replaces every one of them.
  Only cells timed on this host compare with each other; a speed quoted from a paper was measured on other hardware and is never ranked against them.
- **Marks**: a plain figure is measured here; an *italic* one is the authors' own and **not directly comparable**, for the reason its footnote gives; *pending* is phase-5 work, listed below the table; *later* is planned for after 2026-12-24, when the host moves; -- is a cell nobody plans to fill, with its reason.
  An authors' figure stays in its cell, with its remark, even where a run here was tried and failed (owner, 2026-12-16).

## The table

| dataset | **TAKHeLiPeD** (ours) | DROW3 | DR-SPAAM | Li2Former | LFE-PPN | LFE-Peaks | PeTra | ST-Block | Sixth-Sense's model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **FROG** `official` | **87.56** +- 0.11 (3)<br>CPU 15.90 / GPU 14.67 ms | *73.9*[^pub]<br>CPU 320.93[^cut] / GPU *13.08*[^gpu] | *75.6*[^pub]<br>CPU 1195.88[^win] / GPU *13.99*[^gpu] | --[^li2frog] | 69.5 (*69.2*)[^lfe]<br>CPU 2.06 / GPU *1.49*[^gpu] | 65.2 (*65.6*)[^lfe]<br>CPU 1.14 / GPU *1.76*[^gpu] | *50.1*[^pub]<br>GPU *28.17*[^gpu] | *66.4*[^pub]<br>CPU *3.36*[^stb] | 62.52 (1)[^ssother]<br>*pending* speed[^dsp] |
| - FROG `balanced` | 83.75 +- 0.37 (3)<br>CPU 14.98 / GPU 13.70 ms | | | | | | | | |
| **DROW** `official` | **76.67** +- 1.06 (5)[^paste]<br>CPU 19.37 / GPU 14.25 ms | 66.5 (*71.7*)[^drowpub]<br>*pending* speed[^dsp] | 69.08 (*70.3*)[^drowpub]<br>retrained here 67.40[^drspaamre]<br>*pending* speed[^dsp] | *76.4*[^li2drow] | 22.70[^lfedrow]<br>*pending* speed[^dsp] | 17.91[^lfedrow]<br>*pending* speed[^dsp] | *later*[^later] | *later*[^later] | 11.77 (1)[^ssother]<br>*pending* speed[^dsp] |
| - DROW `balanced` | 75.77 +- 2.84 (3)[^balpaste]<br>*pending* speed[^same] | | | | | | | | |
| **JRDB** (its two 2D lasers) | **76.03** +- 1.01 (3)<br>CPU 22.66 / GPU 19.31 ms | 71.71[^jrdbdrow] (*82.9*)[^jia]<br>*pending* speed[^dsp] | *84.9*[^jia]<br>*pending* speed[^dsp] | --[^li2jrdb] | 5.45[^lfejrdb]<br>*pending* speed[^dsp] | 43.70[^lfejrdb]<br>*pending* speed[^dsp] | *later*[^later] | *later*[^later] | 29.11 (1)[^ssother]<br>*pending* speed[^dsp] |
| - JRDB, a knee-height slice of its 3D cloud | 78.01 (1)[^knee]<br>not timed | | | *81.4*[^knee] | | | | | |
| **Sixth-Sense** `official`, the full circle | **74.50** +- 4.11 (3)[^ssrow]<br>CPU 21.01 / GPU 16.81 ms | 79.25 (1)[^thirdss]<br>*pending* speed[^dsp] | 79.69 (1)[^thirdss]<br>*pending* speed[^dsp] | --[^third] | 42.54 (1)[^lfess]<br>*pending* speed[^dsp] | 78.33 (1)[^lfess]<br>*pending* speed[^dsp] | *later*[^later] | *51.4*[^stbss]<br>*later*[^later] | 71.68 (*48.5*)[^ssmodel]<br>CPU 5.49 / GPU *pending* |
| - Sixth-Sense `balanced` | 75.71 +- 1.04 (3)[^sssub]<br>*pending* speed[^same] | | | | | | | | |
| - Sixth-Sense `geometry-balanced` | 79.16 +- 0.56 (3)[^sssub]<br>*pending* speed[^same] | | | | | | | | |

The ROS `leg_detector` reads 20.2% on FROG in the FROG paper (Table 4, AP at d = 0.5 m); it is a classical baseline with no other figure, so it has no column.

[^pub]: The FROG paper's Table 4, AP at d = 0.5 m on FROG's test, every model trained on FROG's train split by the FROG authors: rows `DROW3 (T=1)`, `DR-SPAAM (T=5)` and `PeTra` on its own loss (`PeTra*`, trained on LFE's loss, reads 59.0). ST-Block is Arreghini et al., Table II, row `Ours (High Resolution)`: their `RS` variant trained on FROG at its full 720 rays through an adapter layer, scored by FROG's own benchmarking suite at 0.5 m. Not reproduced here: none of these released FROG weights.
[^cut]: The cutout detectors' CPU figures are this host's one protocol on FROG's scans (`memory/performance-log.md`, the speed section): one network pass per beam, 3,600 cutouts a frame for DROW3 at `T=5`.
[^win]: DR-SPAAM's windowed form, which encodes ten scans a frame; the published detector streams one and attends to a carried template, so this overstates its cost. Its streaming form is to be timed with the rest.
[^gpu]: The FROG paper's Table 4 `Time` column, end to end through each detector's ROS node on its authors' desktop (Intel Core i9-9900X, NVIDIA TITAN RTX): DROW3 and DR-SPAAM on PyTorch with CUDA, LFE on ONNX Runtime's CUDA backend; the paper names no device for PeTra's, and Arreghini et al.'s Table II lists the other four as GPU. DR-SPAAM's is its `T=5` row. Kept to show the hardware gap; never compare it with a figure timed here.
[^li2frog]: Li2Former has no FROG figure, published or measured. An honest skip (owner, 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host, past the calendar.
    The `Li2FormerDetector` class timed here at 1,675 ms is this project's single-layer variant, not the authors' network, so it is not quoted as theirs.
[^lfe]: The authors' released ONNX graphs scored here over every annotated test frame; in brackets the authors' own figure, the FROG paper's Table 4, AP at d = 0.5 m, rows `LFE-PPN` and `LFE-Peaks`. LFE was published on FROG only.
[^stb]: Arreghini et al., Table II, row `Ours (High Resolution)`: end to end on their robot's onboard CPU, an Intel Core i7-10700, at the full 720 rays.
[^ssother]: Its authors' `train.py` run here as released, one seed, their 10 epochs, on the dataset's official splits written in their layout: the last 30 scans moved into the current pose and binned onto their 360 rays, 10 m at most; no orientation term, the dataset having none. Scored at 0.5 m against the dataset's own test labels, their peak suppression at its lowest threshold; a person past 10 m is beyond what it can place and stays a miss.
[^paste]: With the range paste, DROW's drop-in since 2026-12-10: five seeds, each against the same seed without it, which read 73.48 +- 2.61%; every seed gains, +1.72 to +6.80 pp (`memory/performance-log.md`). The speeds are phase 4's sweep of the same network, since the paste is training-only.
[^drowpub]: The authors' published weights scored here, DR-SPAAM in its streaming form; in brackets the authors' figure, AP at 0.5 m on DROW's test. DROW3's is Beyer et al.'s Fig. 4, the `DROW3x + validation` curve: five scans fused late with odometry rotation, trained on train and validation, the configuration of the weights downloaded here. DR-SPAAM's is Jia et al. 2020's Table I, row `DR-SPAAM`: ten past scans, no odometry, decoded by the paper's voting; its release's README reads 72.3 for the same detector with the voting replaced by a 0.5 m non-maximum suppression. This harness decodes both with its own clustering (`memory/performance-log.md`).
[^drspaamre]: DR-SPAAM trained here on its authors' DROW recipe, the one DROW3 at `T=1` was retrained on here, with its own network and ten scans: one seed, 40 epochs, last weights, read in its streaming form (65.94% windowed); through the same pipeline it sits 1.7 pp under its released weights, where DROW3's retrain sits 3.4 pp under the 66.6% DR-SPAAM's paper gives it; ten scans and the attention add 4.2 pp over that retrain's 63.20% (`memory/performance-log.md`).
[^dsp]: The third-party detectors were timed on FROG's 720 beams only. Their times on DROW's 450 beams, JRDB's 1,091 and Sixth-Sense's 360-ray circle, CPU and GPU, are phase-5 work.
[^li2drow]: Yang et al., Table I, row `Li2Former-A` at `T=5`, person AP at 0.5 m on DROW's test. Not reproduced here: the authors' network trained here at batch 1 for 12 epochs, a recipe not theirs, read 48.1%.
    Retraining it under their published recipe is an honest skip (owner, 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host, past the calendar.
[^lfedrow]: LFE trained on DROW by its authors' own code as released, one seed, its result left as it is. Their test scripts' detections are scored here as `evaluate.py` scores LFE; their own matching gives the same AP within 0.7 pp. Train / test 1.55 (PPN) and 1.77 (Peaks), where the released weights hold 1.13 and 1.10 on FROG, our adopted stage 2 1.70 on DROW and DROW3's cutout 1.05 (`memory/performance-log.md`). The authors published no DROW figure.
[^balpaste]: With the range paste, as the row above.
    On this split the paste is neutral: seed 0 without it read 75.91%, where on `official` the paste gains 3.19 pp.
    It does lift the walker, read at stage 2: 20.51 +- 4.41% against 7.64% at seed 0 without it (`memory/performance-log.md`).
[^same]: The same network as the row above on the same sensor, so its speed should match the row's; it is timed all the same, since the decode's cost follows the candidates.
[^jrdbdrow]: DROW3 at `T=1` trained here on DR-SPAAM's JRDB recipe, one seed, read on the same test labels as this project's row.
[^jia]: Jia et al. 2021, Table II, row `3D Annotation`, AP at 0.5 m on JRDB's test: the same 2D-laser input and the same 10 test sequences, but trained on 17 sequences where this project trains on 14, under their "3D annotation" supervision, so not directly comparable.
[^knee]: Yang et al., Table I, Li2Former-A on JRDB at 0.5 m, whose input (their Section IV-A1) is a 10 cm horizontal slice at knee height cut from JRDB's 3D point cloud, labels under four points ignored. This project's row on it is one seed of the adopted recipe (2026-12-11) on a slice of its own, since Li2Former did not publish its slice's height or binning (`memory/data-model.md`); labels with four slice returns, 51,708 on test. Closed at that one seed and not timed (owner, 2026-12-13): it is the JRDB row's network on the JRDB row's grid. Li2Former's paper figure sits here because it was measured on this input and on no other.
[^ssrow]: The memory trained on the full circle, scored on the wrapped circle against OptiTrack, with the stalled front laser's rows left unscored (`memory/interpreting-evaluation.md`). Speed is phase 4's network on the same input.
    The gap to the third parties' cells lies outside the camera's window, where 86% of the test's people stand: there TAKHeLiPeD trails DR-SPAAM by 6.2 pp and LFE-Peaks by 4.0, and inside it by 0.7 and 2.7 (`memory/performance-log.md`, "Where TAKHeLiPeD's Sixth-Sense gap lives").
[^ssmodel]: The authors' released model scored here on the same view, rows and labels. In brackets Arreghini et al.'s Table I, row `Baseline`: Sixth-Sense's fully convolutional architecture as they trained it, a mean of three replicas on their own test, the 8k `Lab` samples with OptiTrack, which is not released; not the released weights' own figure.
    In brackets the same network's figure in its authors' 2026 paper (Arreghini et al., arXiv 2607.21309, Table I, "Baseline"), on their own test and AP, as the footnote to ST-Block's cell describes.
[^third]: Li2Former has no Sixth-Sense figure, published or measured. An honest skip (owner, 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host, past the calendar.
[^thirdss]: Trained here the way TAKHeLiPeD's memory is (owner, 2026-12-19): on `official`'s full circle, the camera's 64-ray window's beams and their attention's reach cut from it, the loss inside the window alone, by its own DROW recipe, one seed.
    Read as this row is: the full circle against OptiTrack, the stalled rows unscored, 6,934 test frames; one seed against three.
    DR-SPAAM in its streaming form, as on the other rows (78.36% windowed).
    Trained on the 64-ray camera crop instead, as these cells first were, they read 77.54% (DROW3) and 78.16% streaming, 77.41% windowed (DR-SPAAM): the window's training gains each 1.0-1.7 pp.
[^lfess]: LFE trained here by its authors' code as released, one seed, on `official`'s camera crop widened to 66 rays (their pools take a multiple of 6), and read as this row is: the full circle against OptiTrack, the stalled rows unscored, 6,934 test frames. The Peaks head stopped early at epoch 24 and kept epoch 4; PPN stopped at 52 and kept 32. As on JRDB, PPN falls far below Peaks off FROG: 9.38 false positives a frame at its peak F1 against Peaks' 1.97.
    LFE on the crop widened to 66 rays, one more ray of the same scan each side, since its network's pools take a multiple of 6 (owner, 2026-12-18); its network reads the 360-ray circle at any width.
    Trained the way DROW3 and DR-SPAAM are on this row, on the full circle with its loss inside the window, LFE reads 35.88% (Peaks) and 14.00% (PPN).
    It finds people as well as before -- the same -1 deg offset, more people matched within 1 m -- but fires 2-5 times as many confident false positives, most of them outside the window, where it reads 33.83% against the crop-trained head's 78.65% (64.81% against 68.03% inside).
    Its input is each ray's range alone, so it cannot know where the window is, and the cause is not established; so its crop-trained figures stay the cells (owner, 2026-12-20).

[^li2jrdb]: Li2Former has no figure on JRDB's two 2D lasers, this row's input. An honest skip (owner, 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host, past the calendar.
    Its published 81.4% is on another input, the sub-row below.
[^lfejrdb]: LFE trained on JRDB's two 2D lasers by its authors' code as released, one seed, its result left as it is, read on the same test labels as this project's row.
    Their loader learns JRDB's scan, 1,092 beams with one wrapped, and nothing else changes.
    PPN's validation loss was lowest at its second epoch and rose after, so their early stopping kept that epoch's weights; on DROW it trained to epoch 95 (`memory/performance-log.md`).
    The authors published no JRDB figure.
[^later]: Planned for after 2026-12-24, when the host moves.
    PeTra has never run here and ST-Block was read, not run; whether their code and weights were released is the first step.
[^stbss]: Arreghini et al., Table I, row `Ours (RS)`, the variant their FROG row uses: a mean of three replicas on their own test, the 8k `Lab` samples with OptiTrack, from a larger collection than Sixth-Sense's released one (their reference `-S` variant reads 52.6%).
    It was tested on 8k OptiTrack samples in their lab after training on a larger collection than the released one, and their AP integrates 28 thresholds over per-ray targets, which on the released labels caps recall near a third; so not directly comparable.
[^sssub]: The memory trained on the full circle, three seeds of the final recipe, the stalled front laser's rows unscored.
    `balanced` is read as the row is, on the wrapped circle against OptiTrack.
    `geometry-balanced`'s test is not all OptiTrack recordings, so it is read inside the camera's window against the body tracker's labels, and does not compare with the row's figure.
    Phase 4's memory, before the full-circle memory was adopted, read 73.02% and 74.56% at one seed.

## What is left to fill

Everything here runs by 2026-12-23, when the host moves; what does not fit waits for after the move (owner, 2026-12-16).
A cell nothing fills comes before one an authors' figure fills, and each new third-party run is one seed under a resource guard that stops it when the host runs short of memory, disk or time.

| cells | the work | estimate |
| --- | --- | ---: |
| every speed cell, ours and the third parties' | the one matched session at the end of phase 5, CPU and GPU, every row and sub-row and every network trained by then (`memory/interpreting-evaluation.md`), run by `utils/speed_session.py` on the owner's word, once the host is freed for it (owner, 2026-12-20) | ~8-10 h |
| DROW3 on FROG | the FROG authors' run replicated: `T=1`, 5 epochs at batch 8 on every training frame; ranked last, since their 73.9% fills the cell | ~8 h |
| PeTra and ST-Block on every row they lack; DR-SPAAM retrained on JRDB | after the move: PeTra's and ST-Block's code checked first; DR-SPAAM on its own JRDB recipe, beside its authors' 84.9% | not measured; DR-SPAAM ~20-40 h |

## Where the published figures come from

Every *italic* figure's footnote names its paper, table or figure, row, split, radius and configuration; the papers are these.
Checked 2026-12-20: the FROG paper's and Jia et al. 2020's tables against their arXiv versions, Jia et al. 2021's and Arreghini et al.'s against their PDFs; Yang et al.'s Table I on 2026-11-26 and Beyer et al.'s Fig. 4 on 2026-11-04.

| short name | paper |
| --- | --- |
| the FROG paper | Amodeo, Pérez-Higueras, Merino, Caballero. *FROG: A new people detection dataset for knee-high 2D range finders.* Frontiers in Robotics and AI 12, 2025. doi:10.3389/frobt.2025.1671673, arXiv:2306.08531 |
| Beyer et al. | Beyer, Hermans, Linder, Arras, Leibe. *Deep Person Detection in 2D Range Data.* IEEE Robotics and Automation Letters 3(3), 2018. arXiv:1804.02463 |
| Jia et al. 2020 | Jia, Hermans, Leibe. *DR-SPAAM: A Spatial-Attention and Auto-regressive Model for Person Detection in 2D Range Data.* IROS 2020. arXiv:2004.14079 |
| Jia et al. 2021 | Jia, Steinweg, Hermans, Leibe. *Self-Supervised Person Detection in 2D Range Data using a Calibrated Camera.* ICRA 2021. arXiv:2012.08890 |
| Yang et al. | Yang, Yang, Yao, Liu, Chen. *Li2Former: Omni-Dimension Aggregation Transformer for Person Detection in 2-D Range Data.* IEEE Transactions on Instrumentation and Measurement 73, 2024, 8505612. doi:10.1109/TIM.2024.3420353 |
| Arreghini et al. | Arreghini, Nava, Carlotti, Paolillo, Giusti. *Factorized Spatio-Temporal Convolutions for Human Pose Estimation from Planar Lidar.* arXiv:2607.21309, 2026 |

## The host

Every figure in this table not marked as the authors' own was measured on one desktop.

| part | what |
| --- | --- |
| CPU | AMD Ryzen 7 5700X, 8 cores and 16 threads, 3.4 GHz base and 4.6 GHz boost |
| memory | 16 GB DDR4, two 8 GB Kingston modules rated 3,200 MT/s and running at 2,400 MT/s |
| GPU | AMD Radeon RX 9060 XT, 16 GB, driver 32.0.32029.2010, through PyTorch's ROCm 7.2 build on Windows; one process gets about 10.7 GB of it |
| motherboard | Gigabyte B550M AORUS ELITE |
| storage | a 1 TB WD Green SATA SSD holding the datasets and checkpoints; a 3 TB SATA hard disk |
| operating system | Windows 11 Home, 10.0.26300 |
| software | Python 3.12.10, PyTorch 2.9.1 with ROCm 7.2.1, NumPy 1.26.4, ONNX Runtime 1.28.0 for the LFE graphs |

**How the speed was taken.**
`utils/tracking_baselines.py latency` for TAKHeLiPeD and `utils/cpu_latency.py` for the rest.
Each reads 2,000 consecutive test scans in order, one at a time, after an untimed warm-up.
The CPU is limited to 4 threads.
Each total is that frame's own phases added, then percentiled.
TAKHeLiPeD's rows come from one interleaved sweep, three rounds, the CPU then the GPU, on a host doing nothing else (2026-12-03).
The third-party FROG rows come from an earlier session under the same protocol (2026-10-11), so they compare with each other exactly and with TAKHeLiPeD's to within a session's drift.
At batch 1 the GPU is barely faster than the CPU: one scan leaves it waiting on kernel launches.
This is a desktop, not a robot's computer.
