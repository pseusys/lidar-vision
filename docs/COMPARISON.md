# Every detector on every dataset

*keywords: phase 5, comparison table, accuracy deviation speed, CPU GPU ms/frame, sub-rows, custom splits, published numbers, not directly comparable, PC setup, Ryzen 7 5700X, RX 9060 XT, ROCm*

The final comparison: rows are datasets, sub-rows this project's own splits of them, and columns the detectors this project compares against.
Designed on 2026-12-10, once TAKHeLiPeD's final design had been trained at several seeds on every dataset, and filled in over the two weeks after.
**TAKHeLiPeD's column is to be complete on every row and sub-row; every other column on the rows only.**
Where a cell cannot be measured here it is either left out with a footnote, or carries the authors' own figure, marked as such.

## How to read a cell

- **Accuracy**: person AP at a 0.5 m matching radius on every annotated test frame, the whole detector as deployed.
  It is the same trapezoidal area under a Hungarian-matched precision-recall curve as the papers' AP (`memory/interpreting-evaluation.md`).
- **Deviation**: the sample standard deviation over training seeds, with the number of seeds in brackets.
  A third-party model is trained or scored at one seed, so it has none.
- **Speed**: median milliseconds per frame, scan in and detections out, at batch 1, on the host described below.
  **CPU** on 4 threads, **GPU** on the RX 9060 XT; the CPU is the speed that counts (decided 2026-10-19).
  Every speed comes from **one matched session once every cell's accuracy was in**, by hand on an idle host: two interleaved rounds, every seed, the CPU under PyTorch's stock CPU wheel and the GPU under ROCm (decided 2026-12-14; the full protocol is `memory/interpreting-evaluation.md`, "The comparison table's speeds").
  Every speed in the table comes from that session, run on 2026-12-21 from 06:51 to 10:33 (`results/speed_session/cells.json`); the speeds before it, their CPU rows under `.venv`'s ROCm build, whose CPU matrix products ignore the thread cap, are replaced.
  The two cells whose networks were replaced after it, FROG's DROW3 and JRDB's DR-SPAAM, were timed again on 2026-12-22 under the same protocol, beside an unchanged cell that read within 0.5% of the session.
  Five were timed again on 2026-12-23, between two checks that read within 1.4% and 0.5% of the session: JRDB's DROW3 and both forms of DR-SPAAM, with the authors' decoder their accuracy is now read by, and FROG's and Sixth-Sense's DROW3, whose decode had timed nothing.
  Only cells timed on this host compare with each other; a speed quoted from a paper was measured on other hardware and is never ranked against them.
- **Marks**: a plain figure is measured here; an *italic* one is the authors' own and **not directly comparable**, for the reason its footnote gives; -- is a cell nobody plans to fill, with its reason.
  An authors' figure stays in its cell, with its remark, even where a run here was tried and failed (decided 2026-12-16).

## The table

| dataset | **TAKHeLiPeD** (ours) | DROW3 | DR-SPAAM | Li2Former | LFE-PPN | LFE-Peaks | Sixth-Sense's model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **FROG** `official` | **87.56** +- 0.11 (3)<br>CPU 10.55 / GPU 11.89 ms | 71.75[^drow3frog] (*73.9*)[^pub]<br>CPU 142.52 / GPU 14.53[^cut]<br>(GPU *13.08*[^gpu]) | *75.6*[^pub]<br>CPU 176.85 / GPU 17.65[^win]<br>(GPU *13.99*[^gpu]) | --[^li2frog] | 69.5 (*69.2*)[^lfe]<br>CPU 2.08 / GPU 2.48<br>(GPU *1.49*[^gpu]) | 65.2 (*65.6*)[^lfe]<br>CPU 1.10 / GPU 1.53<br>(GPU *1.76*[^gpu]) | 62.52 (1)[^ssother]<br>CPU 2.61 / GPU 3.65 |
| - FROG `balanced` | 83.75 +- 0.37 (3)<br>CPU 9.18 / GPU 10.71 ms | | | | | | |
| **DROW** `official` | **76.67** +- 1.06 (5)[^paste]<br>CPU 8.58 / GPU 11.55 ms | 66.5 (*71.7*)[^drowpub]<br>CPU 222.28 / GPU 21.72 | 69.08 (*70.3*)[^drowpub]<br>retrained here 67.40[^drspaamre]<br>CPU 99.89 / GPU 12.29[^win] | *76.4*[^li2drow] | 22.70[^lfedrow]<br>CPU 1.12 / GPU 1.59 | 17.91[^lfedrow]<br>CPU 0.80 / GPU 1.53 | 11.77 (1)[^ssother]<br>CPU 11.36 / GPU 10.72 |
| - DROW `balanced` | 75.77 +- 2.84 (3)[^balpaste]<br>CPU 8.52 / GPU 11.71 ms | | | | | | |
| **JRDB** (its two 2D lasers) | **76.03** +- 1.01 (3)<br>CPU 14.48 / GPU 15.76 ms | 83.29[^jrdbdrow] (*82.9*)[^jia]<br>CPU 240.09 / GPU 27.92 | 83.04[^drspaamjrdb] (*84.9*)[^jia]<br>CPU 289.58 / GPU 37.83[^win] | --[^li2jrdb] | 5.45[^lfejrdb]<br>CPU 14.68 / GPU 15.01 | 43.70[^lfejrdb]<br>CPU 3.26 / GPU 3.48 | 29.11 (1)[^ssother]<br>CPU 12.64 / GPU 11.55 |
| - JRDB, a knee-height slice of its 3D cloud | 78.01 (1)[^knee]<br>not timed | | | *81.4*[^knee] | | | |
| **Sixth-Sense** `official`, the full circle | **74.50** +- 4.11 (3)[^ssrow]<br>CPU 10.81 / GPU 13.51 ms | 79.25 (1)[^thirdss]<br>CPU 67.15 / GPU 9.56 | 79.69 (1)[^thirdss]<br>CPU 78.91 / GPU 11.18[^win] | --[^third] | 42.54 (1)[^lfess]<br>CPU 1.92 / GPU 2.51 | 78.33 (1)[^lfess]<br>CPU 0.76 / GPU 1.52 | 71.68 (*48.5*)[^ssmodel]<br>CPU 2.65 / GPU 3.61 |
| - Sixth-Sense `balanced` | 75.71 +- 1.04 (3)[^sssub]<br>CPU 10.90 / GPU 13.60 ms | | | | | | |
| - Sixth-Sense `geometry-balanced` | 79.16 +- 0.56 (3)[^sssub]<br>CPU 10.90 / GPU 13.63 ms | | | | | | |

The ROS `leg_detector` reads 20.2% on FROG in the FROG paper (Table 4, AP at d = 0.5 m); it is a classical baseline with no other figure, so it has no column.
PeTra and ST-Block have no column, as not directly comparable: PeTra segments legs and gives no detection score, so its FROG figure exists only through the FROG authors' unreleased adaptation, and ST-Block released no code or weights and was scored on an unreleased test under a per-ray AP ([`RESEARCH.md`](RESEARCH.md) section 7.6).

[^pub]: The FROG paper's Table 4, AP at d = 0.5 m on FROG's test, every model trained on FROG's train split by the FROG authors: rows `DROW3 (T=1)` and `DR-SPAAM (T=5)`. Neither's FROG weights are released; DROW3's run is replicated here, the cell's plain figure.
[^cut]: DROW3 at `T=1` as retrained here, the network whose accuracy the cell holds: 720 cutouts a frame on FROG, each its own network pass, timed on 2026-12-23 (below, "How the speed was taken").
    Its released weights, five scans fused late and 3,600 cutouts a frame, read CPU 360.09 / GPU 34.20 in the session: five times the cutouts for 2.5 times the CPU time.
[^drow3frog]: DROW3 at `T=1` trained here on FROG by the FROG authors' protocol, their section 5.2.3: DR-SPAAM's code path, 5 epochs at batch 8 on every annotated training frame, Adam with the rate falling exponentially from 1e-3 to 1e-6, DR-SPAAM's 56-point 1.0 m cutout; the person radius and the weights kept, which the paper does not state, are DR-SPAAM's DROW recipe's 0.35 m and the last epoch's.
    One seed, every annotated test frame; 2.2 pp under the authors' figure, the closest of DROW3's three retrains here to its published one (`memory/performance-log.md`).
[^win]: DR-SPAAM in its streaming form, the published algorithm: one scan encoded a frame, attending to the template carried from the last.
    Its windowed form, which re-encodes ten scans a frame, reads CPU 938.42 / GPU 83.92 ms on FROG, 521.26 / 56.08 on DROW, 1,581.88 / 176.54 on JRDB and 376.14 / 43.73 on Sixth-Sense.
    On FROG, where the cell is the authors' figure, the network timed is their released one on FROG's scans: the same network, so the same cost.
    On JRDB it is the network retrained here, timed on 2026-12-23 with its authors' suppression, about 7 ms of each frame; its wrapped 17-beam window costs what the released network's 11-beam one did.
[^gpu]: The FROG paper's Table 4 `Time` column, end to end through each detector's ROS node on its authors' desktop (Intel Core i9-9900X, NVIDIA TITAN RTX): DROW3 and DR-SPAAM on PyTorch with CUDA, LFE on ONNX Runtime's CUDA backend; Arreghini et al.'s Table II lists them as GPU times. DR-SPAAM's is its `T=5` row. Kept to show the hardware gap; never compare it with a figure timed here.
[^li2frog]: Li2Former has no FROG figure, published or measured. An honest skip (decided 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host.
    The `Li2FormerDetector` class timed here at 1,675 ms is this project's single-layer variant, not the authors' network, so it is not quoted as theirs.
[^lfe]: The authors' released ONNX graphs scored here over every annotated test frame; in brackets the authors' own figure, the FROG paper's Table 4, AP at d = 0.5 m, rows `LFE-PPN` and `LFE-Peaks`. LFE was published on FROG only.
[^ssother]: Its authors' `train.py` run here as released, one seed, their 10 epochs, on the dataset's official splits written in their layout: the last 30 scans moved into the current pose and binned onto their 360 rays, 10 m at most; no orientation term, the dataset having none. Scored at 0.5 m against the dataset's own test labels, their peak suppression at its lowest threshold; a person past 10 m is beyond what it can place and stays a miss.
    Its speed reads its 30-scan history from the file, already in the current pose, where a robot would first move it there, so the figure is a floor, as the released model's is.
[^paste]: With the range paste, DROW's drop-in since 2026-12-10: five seeds, each against the same seed without it, which read 73.48 +- 2.61%; every seed gains, +1.72 to +6.80 pp (`memory/performance-log.md`). The speeds are the five seeds' own networks.
[^drowpub]: The authors' published weights scored here, DR-SPAAM in its streaming form; in brackets the authors' figure, AP at 0.5 m on DROW's test. DROW3's is Beyer et al.'s Fig. 4, the `DROW3x + validation` curve: five scans fused late with odometry rotation, trained on train and validation, the configuration of the weights downloaded here. DR-SPAAM's is Jia et al. 2020's Table I, row `DR-SPAAM`: ten past scans, no odometry, decoded by the paper's voting; its release's README reads 72.3 for the same detector with the voting replaced by a 0.5 m non-maximum suppression. This harness decodes both with its own clustering (`memory/performance-log.md`).
[^drspaamre]: DR-SPAAM trained here on its authors' DROW recipe, the one DROW3 at `T=1` was retrained on here, with its own network and ten scans: one seed, 40 epochs, last weights, read in its streaming form (65.94% windowed); through the same pipeline it sits 1.7 pp under its released weights, where DROW3's retrain sits 3.4 pp under the 66.6% DR-SPAAM's paper gives it; ten scans and the attention add 4.2 pp over that retrain's 63.20% (`memory/performance-log.md`).
[^li2drow]: Yang et al., Table I, row `Li2Former-A` at `T=5`, person AP at 0.5 m on DROW's test. Not reproduced here: the authors' network trained here at batch 1 for 12 epochs, a recipe not theirs, read 48.1%.
    Retraining it under their published recipe is an honest skip (decided 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host.
[^lfedrow]: LFE trained on DROW by its authors' own code as released, one seed, its result left as it is. Their test scripts' detections are scored here as `evaluate.py` scores LFE; their own matching gives the same AP within 0.7 pp. Train / test 1.55 (PPN) and 1.77 (Peaks), where the released weights hold 1.13 and 1.10 on FROG, our adopted stage 2 1.70 on DROW and DROW3's cutout 1.05 (`memory/performance-log.md`). The authors published no DROW figure.
[^balpaste]: With the range paste, as the row above.
    On this split the paste is neutral: seed 0 without it read 75.91%, where on `official` the paste gains 3.19 pp.
    It does lift the walker, read at stage 2: 20.51 +- 4.41% against 7.64% at seed 0 without it (`memory/performance-log.md`).
[^jrdbdrow]: DROW3 at `T=1` trained here on DR-SPAAM's JRDB recipe, one seed, read on the same test labels as this project's row, **decoded by its authors' own suppression** (decided 2026-12-23): DR-SPAAM's `nms_predicted_center` at 0.5 m, the decoder their published AP was read with, under this project's metric; 0.4 pp above their figure and 7.3 above TAKHeLiPeD's.
    Its speed is timed with the same decoder.
    Through `evaluate.py`'s vote grid it read 71.71%: the grid's fixed extent, sized for DROW's scan, dropped every vote more than 5 m behind the robot, and with them 13.0% of JRDB's test people.
    Grown to the scan's reach since 2026-12-23, the grid reads 80.61%, its blur merging close neighbours the rest.
    The authors' released JRDB weights read 80.63% by their own decoder (70.80% through the old grid).
[^drspaamjrdb]: DR-SPAAM trained here on its authors' own JRDB recipe (`base_dr_spaam_jrdb_cfg.yaml`): ten scans, its 17-beam attention window wrapped round the circle, batch 4 for 20 epochs, last weights; one seed, read in its streaming form on the same test labels as this project's row and decoded by its authors' suppression, as DROW3's cell is: 1.9 pp under their figure and 7.0 above TAKHeLiPeD's.
    Through the old vote grid it read 70.91%; the authors' released weights read 80.87% by their decoder (71.00% through the old grid).
[^jia]: Jia et al. 2021, Table II, row `3D Annotation`, AP at 0.5 m on JRDB's test: the same 2D-laser input and the same 10 test sequences, but trained on 17 sequences where this project trains on 14, under their "3D annotation" supervision, so not directly comparable.
[^knee]: Yang et al., Table I, Li2Former-A on JRDB at 0.5 m, whose input (their Section IV-A1) is a 10 cm horizontal slice at knee height cut from JRDB's 3D point cloud, labels under four points ignored. This project's row on it is one seed of the adopted recipe (2026-12-11) on a slice of its own, since Li2Former did not publish its slice's height or binning (`memory/data-model.md`); labels with four slice returns, 51,708 on test. Closed at that one seed and not timed (decided 2026-12-13): it is the JRDB row's network on the JRDB row's grid. Li2Former's paper figure sits here because it was measured on this input and on no other.
[^ssrow]: The memory trained on the full circle, scored on the wrapped circle against OptiTrack, with the stalled front laser's rows left unscored (`memory/interpreting-evaluation.md`). Speed is the three seeds' networks on the wrapped circle, the view the memory is deployed in.
    The gap to the third parties' cells lies outside the camera's window, where 86% of the test's people stand: there TAKHeLiPeD trails DR-SPAAM by 6.2 pp and LFE-Peaks by 4.0, and inside it by 0.7 and 2.7 (`memory/performance-log.md`, "Where TAKHeLiPeD's Sixth-Sense gap lives").
[^ssmodel]: The authors' released model scored here on the same view, rows and labels. In brackets Arreghini et al.'s Table I, row `Baseline`: Sixth-Sense's fully convolutional architecture as they trained it, a mean of three replicas on their own test, the 8k `Lab` samples with OptiTrack, which is not released; not the released weights' own figure.
    Their AP integrates 28 thresholds over per-ray targets, which on the released labels caps recall near a third, so the bracketed figure is not directly comparable ([`RESEARCH.md`](RESEARCH.md) section 7.5).
[^third]: Li2Former has no Sixth-Sense figure, published or measured. An honest skip (decided 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host.
[^thirdss]: Trained here the way TAKHeLiPeD's memory is (decided 2026-12-19): on `official`'s full circle, the camera's 64-ray window's beams and their attention's reach cut from it, the loss inside the window alone, by its own DROW recipe, one seed.
    Read as this row is: the full circle against OptiTrack, the stalled rows unscored, 6,934 test frames; one seed against three.
    DR-SPAAM in its streaming form, as on the other rows (78.36% windowed).
    Trained on the 64-ray camera crop instead, as these cells first were, they read 77.54% (DROW3) and 78.16% streaming, 77.41% windowed (DR-SPAAM): the window's training gains each 1.0-1.7 pp.
[^lfess]: LFE trained here by its authors' code as released, one seed, on `official`'s camera crop widened to 66 rays (their pools take a multiple of 6), and read as this row is: the full circle against OptiTrack, the stalled rows unscored, 6,934 test frames. The Peaks head stopped early at epoch 24 and kept epoch 4; PPN stopped at 52 and kept 32. As on JRDB, PPN falls far below Peaks off FROG: 9.38 false positives a frame at its peak F1 against Peaks' 1.97.
    LFE on the crop widened to 66 rays, one more ray of the same scan each side, since its network's pools take a multiple of 6 (decided 2026-12-18); its network reads the 360-ray circle at any width.
    Trained the way DROW3 and DR-SPAAM are on this row, on the full circle with its loss inside the window, LFE reads 35.88% (Peaks) and 14.00% (PPN).
    It finds people as well as before -- the same -1 deg offset, more people matched within 1 m -- but fires 2-5 times as many confident false positives, most of them outside the window, where it reads 33.83% against the crop-trained head's 78.65% (64.81% against 68.03% inside).
    Trained instead on the same circle with every ray outside the window blanked to no return, the crop's view at the circle's width, it reads 74.23% (Peaks) and 46.86% (PPN): the collapse comes from what the circle holds outside the window in training, not from the masked loss (2026-12-23).
    Its crop-trained figures stay the cells (decided 2026-12-20).

[^li2jrdb]: Li2Former has no figure on JRDB's two 2D lasers, this row's input. An honest skip (decided 2026-12-20): its authors' recipe, batch 16 for 40 epochs, fits this GPU only with its activations recomputed, and its DROW probe then took ~27 minutes a step and ran the host out of committed memory at its second step, twice, the second time on a host freed of every other job (2026-12-21, `CHANGELOG.md`); even where it could run, its training would take up to ~150 h on this host.
    Its published 81.4% is on another input, the sub-row below.
[^lfejrdb]: LFE trained on JRDB's two 2D lasers by its authors' code as released, one seed, its result left as it is, read on the same test labels as this project's row.
    Their loader learns JRDB's scan, 1,092 beams with one wrapped, and nothing else changes.
    PPN's validation loss was lowest at its second epoch and rose after, so their early stopping kept that epoch's weights; on DROW it trained to epoch 95 (`memory/performance-log.md`).
    The authors published no JRDB figure.
[^sssub]: The memory trained on the full circle, three seeds of the final recipe, the stalled front laser's rows unscored.
    `balanced` is read as the row is, on the wrapped circle against OptiTrack.
    `geometry-balanced`'s test is not all OptiTrack recordings, so it is read inside the camera's window against the body tracker's labels, and does not compare with the row's figure.
    The memory of the multi-seed training, before the full-circle memory was adopted, read 73.02% and 74.56% at one seed.

## Completeness

Every planned cell is filled.
A third-party cell is one seed, run here where the host could take it; a cell that carries its authors' figure instead says in its footnote why no run here stands in for it.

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
| software | Python 3.12.10; PyTorch 2.9.1's stock CPU wheel (MKL, Intel's OpenMP) for every CPU row and 2.9.1 with ROCm 7.2.1 for the GPU rows; NumPy 1.26.4; ONNX Runtime 1.28.0 for the LFE graphs, its DirectML provider on the GPU |

**How the speed was taken.**
One session, `utils/speed_session.py`, on 2026-12-21 from 06:51 to 10:33, on a host doing nothing else: no training and no other Python process.
`utils/tracking_baselines.py latency` times TAKHeLiPeD, every seed's memory on every row and sub-row; `utils/cpu_latency.py` the third parties, each with the network its cell reads; `sixth_sense_baseline.py` and `sixth_sense_retrain.py latency` Sixth-Sense's model.
Each reads the test split's longest recording in order, one scan at a time, after an untimed warm-up: 2,000 scans on FROG, DROW and Sixth-Sense, JRDB's 900, windowed DR-SPAAM 300.
The CPU is limited to 4 threads; each total is that frame's own phases added, then percentiled.
Two interleaved rounds on each device, the second in reverse order; the three cells whose rounds disagreed by more than 5% got a third (LFE-Peaks and Sixth-Sense's model on FROG's GPU, windowed DR-SPAAM on DROW's CPU).
A cell is the median over its runs' medians, every seed and round.
Before each step the host's load was read; three steps met it above 10% and were moved to the end of their round, and one, a TAKHeLiPeD FROG seed on the GPU, was timed at 10.6% and is marked in the journal.
**The two replaced cells** were timed again on 2026-12-22 from 22:19 to 23:09, by the same script on the same idle host, launched through the Task Scheduler at Normal priority, once `cpu_latency.py` pointed their cells at the networks retrained here: FROG's DROW3 at `T=1` and JRDB's DR-SPAAM on its own recipe.
The released networks' runs of 2026-12-21 are kept aside, and every other cell is the session's.
An unchanged cell timed after them, JRDB's DROW3, read CPU 231.97 / GPU 19.66 ms against the session's 231.16 / 19.76.
Streaming DR-SPAAM's CPU rounds disagreed by more than 5% and got a third; windowed DR-SPAAM's first CPU round met the host at 13.2% and is marked in the journal.
**Five cells were timed again on 2026-12-23**, by the same script through the Task Scheduler at Normal priority, once `cpu_latency.py` timed each cell with the decoder its accuracy is read with: JRDB's DROW3 and DR-SPAAM with their authors' suppression, about 7 ms a frame, and FROG's and Sixth-Sense's DROW3 with the vote grid fed the person's column, which a one-column head had left empty, so their decode had timed nothing.
An unchanged cell, FROG's streaming DR-SPAAM, was timed before and after each sitting, and a sitting stood only if both read within about 1% of the session.
Two sittings failed that on the CPU, 2.2% and 4.3% slow with the host in use, and are kept aside; the cells are the third sitting's CPU runs, its checks at CPU 179.40 and 177.82 ms against the session's 176.85, and the second sitting's GPU runs, its checks at 17.67 and 17.75 against 17.65.
On the GPU the network pass of JRDB's DROW3 and streaming DR-SPAAM and of Sixth-Sense's DROW3 reads 8-11% slower than before in all three sittings, where the check's matched; not traced, and likely the card idling during the longer decode between passes.
At batch 1 the GPU is no faster than the CPU for TAKHeLiPeD and LFE, and at most 10% faster for Sixth-Sense's model: one scan leaves it waiting on kernel launches.
The cutout detectors are where it pays, 7-12x, one network pass per beam batched on the card.
This is a desktop, not a robot's computer.
