# PeTra and ST-Block on every dataset -- the porting plan (temporary)

**Refines:** how PeTra and ST-Block are brought to DROW, FROG, JRDB and Sixth-Sense, one seed each, beside their authors' figures (the PeTra and ST-Block row of `TODO.md`).
**Status:** a proposal, not agreed, 2026-12-19; every fact below was read from the sources named on 2026-12-19 and is also in `CHANGELOG.md`.
**Ends:** folded into `memory/detector-architectures.md` (what runs and how) and `docs/COMPARISON.md`'s footnotes (what each cell is), then deleted.

## What each released

| | PeTra | ST-Block |
| --- | --- | --- |
| paper | Guerrero-Higueras et al., Frontiers in Neurorobotics 2019 | Arreghini et al., arXiv 2607.21309 (IDSIA, 2026) |
| code | `github.com/ClaudiaAlvarezAparicio/petra`, LGPL-3.0: the training script, the ROS node, a labelling tool | none |
| weights | none in the repository | none |
| figures | FROG 49.6% AP at 0.5 m, its FROG authors' retrain; PeTra* 58.3% with a mixed loss | FROG 66.4% at 0.5 m (65.9% at 180 rays); its own data 51.3-54.8% |
| run on FROG by | the FROG authors (Amodeo et al., arXiv 2306.08531, section 5.2.2), their code for it unreleased | its authors, on FROG's front 180 deg |

## PeTra

**Their network and recipe** (`neuronal_network/training/train_neural_network.py`):
- a U-Net on a 256 x 256 single-channel image, two 3x3 ReLU convolutions a level with 8, 16, 32, 64 and 128 filters, 4x4 max pooling between levels, a 1x1 sigmoid output;
- Dice loss, Adam at 5e-4, batch 128, 30 epochs, no validation, the weights kept on the lowest training loss;
- Keras on TensorFlow 1.13.1, through standalone `keras` imports and no TF1-only call.

**Their input** (the ROS node, `networkPrediction.cpp`): each return within 5.12 m set to 1 in a grid of 2 cm cells reaching 5.12 m ahead and 2.56 m to each side, the image standardised before it is fed.
The label image holds the returns that belong to a person.

**Their output** (`processImage.cpp`): the map thresholded at 200 of 255, OpenCV's contours, each contour's centroid a leg; legs paired 0.1-0.5 m apart into people (`parameters.yaml`); no score.

**How the FROG authors adapted it**: a 512 x 256 image for FROG's 180 deg, 12,000 training scans drawn at random, 30 epochs at batch 16 with Adam at 5e-4, and a person's score the mean network output over its contour's points.
Trained with Dice, many points reach exactly 1.0, which is why their PeTra* adds binary cross-entropy.

**Proposed here**:
1. Their training script run as released in `.venv-lfe` (TensorFlow 2.15, whose bundled Keras answers the standalone imports), its data loading the only change, as LFE's scripts were run.
2. Each dataset exported to their `.npy` pair -- the returns rasterised as their node rasterises them, 2 cm cells within 5.12 m; the label the returns within each annotated person's radius, since no dataset here labels legs.
3. The grid: the FROG authors' 512 x 256 for a field of view up to 180 deg, 512 x 512 for a wider one (DROW's 225 deg, JRDB's and Sixth-Sense's full circles), the 5.12 m reach kept as their design.
4. The FROG authors' recipe -- 12,000 scans, batch 16 -- since it is the published one on data like ours; the original's batch 128 on all scans would be the alternative.
5. Scoring: the FROG authors' contour score, and their node's pairing; a person's score the mean of its two legs', an unpaired leg dropped -- the two choices their paper does not state.
6. PeTra only; PeTra* is the FROG authors' variant, a second training per dataset if wanted.

## ST-Block

**The architecture, as the paper states it** (section III-A, IV-B):
- input 30 scans x 360 rays, the history registered to the current pose by odometry;
- three blocks, each spatial 1D circular convolutions per scan, then a causal temporal convolution whose stride is its kernel -- 2, 3, 5, so 30 scans end as one;
- the spatial layers are the Sixth-Sense baseline's, split 3 / 2 / 2 across the blocks: 32 channels, LayerNorm, GELU, circular padding; read here as kernels 3, 3, 3 | 3, 5 | 7, 7 and dilations 1, 1, 1 | 2, 2 | 2, 2, the baseline's seven layers in order, which gives exactly the 43-ray receptive field the paper states;
- a residual per block (average pooling by the kernel in time, a 1D projection) and a skip from each block's latest scan through a 1x1 convolution, concatenated; the paper's reference variant keeps the skips;
- a linear head to four channels a ray: presence, distance, and the sine and cosine of the orientation;
- 40,100 parameters against the baseline's 32,356.

**The recipe**: Adam at 1e-4, batch 64, 250 epochs, the best validation loss kept; Gaussian noise and mirroring; loss presence MSE + distance MSE + half the sine and cosine MSE, the last two only on rays with a person, all inside the supervised field of view.
**Decoding**: presence thresholded and a non-maximum suppression, the ray and its distance a person.

**Not stated, so chosen here and named as ours**: the normalisation and activation inside the temporal part, the residual's channels, the suppression window, and the presence target's shape.
Each is taken from Sixth-Sense's released network wherever that code has one, since ST-Block is that baseline's successor and we already run it.

**Proposed here**:
1. Implemented from the paper on top of Sixth-Sense's released network, labelled "implemented from the paper -- no code released" in every cell.
2. Its fidelity check is FROG: our implementation trained on FROG's front 180 deg, beside its authors' 66.4%.
3. Every dataset at its own rays, as the high-resolution form's adapter does on FROG (32 channels, kernel 5, stride 4), or downsampled to 1 deg as the low-resolution form -- one, chosen before any run.
4. Orientation targets zero where a dataset has none, as its authors did on FROG.

## The machinery, tests first

- an exporter per dataset into PeTra's `.npy` pair, and their script's loader pointed at it;
- PeTra's output scored here: contours, pairing, the contour score, then the project's own AP at 0.5 m;
- ST-Block as a `train.py` detector reading `T = 30` registered scans, its loss and decoder;
- a probe for each, one epoch timed on each dataset: train it only where it projects to about 2 hours (owner, 2026-12-19).

## Questions for the owner

1. ST-Block implemented from its paper and labelled so -- or left an honest skip with its authors' figures?
2. PeTra on the FROG authors' recipe (12,000 scans, batch 16) or its original's (all scans, batch 128)?
3. PeTra* as well, or PeTra alone?
