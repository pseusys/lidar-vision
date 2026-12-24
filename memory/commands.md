# Commands

*keywords:* commands, invocation, flags, entrypoint, train.py, evaluate.py, render_video.py, pytest, make

Every routine invocation, with the flags actually used.
[`../README.md`](../README.md) carries the short list for humans; this is the full reference agents copy from.

## Prelude

**`.venv` is the one environment** (Python 3.12, PyTorch 2.9.1 on AMD ROCm 7.2.1), built from the root `requirements.txt`, whose header carries the full recipe:

```bash
py -3.12 -m venv .venv                                                           # 3.12 explicitly: a bare `python` is 3.14 on this machine
.venv/Scripts/python.exe -m pip install --no-cache-dir -r requirements.txt       # from the repo root; installs ./library too; AMD names driver 26.2.2 (gotchas.md)
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"     # ROCm exposes the GPU as torch.cuda
```

Do not use bare `python3` or `make venv` on this host — see `gotchas.md`.
On any other machine, `utils/requirements.txt` is the portable environment: the same packages at the same versions, PyTorch from PyPI, and `make venv` builds it.

## Install and build

```bash
pip install ./library                                       # library + downloads (DROW, FROG, bundled DROW/DR-SPAAM/LFE weights, Li2Former's and Sixth-Sense's pinned code, Sixth-Sense's 3.5 GB of recordings)
.venv/Scripts/python.exe -I utils/unpack_jrdb.py            # JRDB, downloaded by hand: the five 2019 train archives from ~/Downloads (--source) into include/JRDB-data/train_dataset/; rerun resumes
.venv/Scripts/python.exe -I utils/extract_jrdb.py           # then the bags into DROW's format, include/JRDB-data/{train,val,test}/, ~3 min; skips what exists (--force rewrites)
.venv/Scripts/python.exe utils/extract_jrdb_knee.py         # and the Velodynes' knee-height slice, the knee-slice partition, include/JRDB-data/knee-slice/, ~5 min; same --force
make build-lib                                               # cmake + make in library/cpp_core/build; installs system-wide only if run as root
```

## From a fresh clone

Git holds the code and the record; the data and the weights come back from elsewhere:

| not in git | comes back from |
| --- | --- |
| `library/takheliped/include/`: datasets, published weights, pinned third-party code | `pip install ./library`, then JRDB by hand (above), and LFE's own code by its `git clone` and `.venv-lfe` (the LFE blocks under "Another dataset") |
| TAKHeLiPeD's final weights, every reported seed | the release `phase4-2026-12-20.zip`: safetensors and a JSON per pair, loaded by `export_weights.load_pair` or written back as `.pth` by `export_weights.py --restore` ([`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) section 7.3) |
| the third parties trained here, every network a comparison cell was read from | `third-party-2026-12-23.zip`: byte-for-byte `.pth` and `.h5` copies under their repository paths, with `SHA256SUMS` |
| fold networks, epoch checkpoints, training states | the recipe retrains them (`queue_phase4.py`); no reported figure is read from them |
| `results/` | the queue or script that wrote each file; every figure the docs quote is written in the docs |
| `utils/.*_cache/` | rebuilt on demand, keyed on each checkpoint's path and modification time |
| `references/` | the cited papers, named in full in `docs/RESEARCH.md` |

```bash
git clone https://github.com/pseusys/lidar-vision && cd lidar-vision     # then the Prelude's install and the datasets above
unzip phase4-2026-12-20.zip -d weights_archive/          # weights_archive/phase4-2026-12-20/, its MANIFEST.md first
unzip third-party-2026-12-23.zip -d weights_archive/     # weights_archive/third-party-2026-12-23/, its MANIFEST.md first
(cd weights_archive/third-party-2026-12-23 && sha256sum -c SHA256SUMS)
cp -r weights_archive/third-party-2026-12-23/checkpoints* .                                   # each file back at its own path
cp -r weights_archive/third-party-2026-12-23/lfe_upstream/* library/takheliped/include/lfe_upstream/   # after LFE's checkout
(cd utils && python export_weights.py --restore ../weights_archive/phase4-2026-12-20)            # TAKHeLiPeD's 26 pairs as .pth, at their own paths
```

**TAKHeLiPeD's pairs come back as the `.pth` checkpoints they were exported from**, at their own paths under `checkpoints_three_horizon/`, each memory naming its restored stage 2, so `train_takheliped.py score`, `tracking_baselines.py latency` and the queues read them as they read the originals.
Each holds the tensors, the epoch, the stored arguments, its own dataset, partition and stride, and the memory's calibration; checked on 2026-12-24 against the 52 originals on the training host, every tensor and argument identical.
What a release does not carry -- the validation readings, `chunk_s`, an average's epoch list -- no script reads back, except `export_weights.py --all`, which exports from the originals.
A file already at its path is kept.

**The suite on a fresh clone** skips what needs a finished run's files: a test reading a run's directory skips while that run was never trained or restored here, and fails once the directory is here without the file (`tests/local_runs.py`).
DROW's published-weights test skips until `pip install ./library` has downloaded them.
On 2026-12-24 a fresh clone read no failures, before the restore and after it.

## Training (`utils/train.py`, run from `utils/`)

```bash
python train.py --detector spacetime_cnn --dataset frog --dtime 10               # defaults are now --epochs 100 --patience 15
python train_all.py --dataset frog --out-dir ../checkpoints                      # spacetime_cnn, li2former, in sequence
python train.py --detector spacetime_cnn --dataset frog --resume ../checkpoints/spacetime_cnn.best.pth --epochs 40   # resume: runs 40 MORE epochs, not "up to 40 total"; --resumable is the other kind: <out>.resume.pth after every epoch, continued to --epochs in total
python train.py --detector spacetime_cnn --dataset frog --init-weights ../checkpoints/spacetime_cnn.best.pth --lr 1e-4   # fine-tune from another checkpoint's weights only (fresh optimiser/epoch count, unlike --resume)

# Li2Former's OWN network. `--lr 1e-4` is required: the 1e-3 default kills their regression head in two epochs.
# Batch 1 was forced by their BatchFormer attending across B x N_beams tokens; with it off (the omni-dimension modes cannot
# run it) that constraint is gone and a larger batch may fit -- unmeasured, so batch 1 is kept for comparability.
python train.py --detector li2former_official --dataset drow --batch-size 1 --epochs 12 --patience 15 --lr 1e-4 --no-frame-cache --out ../checkpoints_drow/li2former_official_parallel.pth
python queue_li2former_drow.py --list                                                    # the DROW validation leg as a chain
python queue_li2former_drow_resume.py --list                                            # the 12-epoch resume leg at lr 1e-4, arm A
python queue_upstream_grid.py --list                                                    # their decoder and their metric, one pass per radius
# Their published recipe (batch 16, 40 epochs, 1e-4 decayed per iteration to 1e-6) measured before it may train: 300 of
# train.py's own steps on the GPU, the peak against 90% of the card, the least free host RAM (2 GB) and commit (1 GB),
# and the 40 epochs projected with evaluation; writes results/li2former_probe_<dataset>_b16.json and no weights.
# An idle host only -- it is a training job. A failing batch is reported as measured; nothing smaller is tried by itself.
python li2former_probe.py --dataset drow

# DROW3 at T=1 on DR-SPAAM's own DROW recipe (their cfgs/base_drow_drow_cfg.yaml, flag for flag): the known answer
# DROW *training* is checked against, 66.6% on DROW test in their Table I. Last weights, scored by evaluate.py.
python train.py --detector drow --dataset drow --time-frame 1 --drow-cutout drspaam --person-only --vote-radius 0.35 \
    --no-class-balance --vote-loss euclidean --vote-weight 1 --amsgrad --weight-decay 0 --lr 1e-3 \
    --lr-schedule exponential --min-lr 1e-6 --epochs 40 --batch-size 8 --dropout 0.5 --patience 0 \
    --out ../checkpoints_drow/drow_t1_drspaam_recipe.pth
python evaluate.py --dataset drow --split test --drow ../checkpoints_drow/drow_t1_drspaam_recipe.pth --no-bench --out ../results/drow_t1_drspaam_recipe_test.json
python queue_drow_validation.py --list      # that run, plus the scoring-path check, the label geometry and the fit-or-generalise scores

# Is their vote head alive? 8 beams, CPU, no dataset -- safe to run beside a training job.
# Their terminal ReLU dies within two epochs; this is what proves it, and what arm B has to disprove.
.venv/Scripts/python.exe -I utils/diagnose_vote_head.py                                   # fresh weights
.venv/Scripts/python.exe -I utils/diagnose_vote_head.py checkpoints_drow/li2former_official.best.pth
```

**The first optimizer step of any ROCm run takes 230-370 s of kernel compilation and prints nothing** -- per process and per
batch shape, so a shape change is another silent gap. Read a training log with `tr '\r' '\n'`, and only `-u` runs put tqdm's
bar in a redirected log at all (`gotchas.md`).

**TAKHeLiPeD**, the three-horizon detector, trains with its own script, because it streams recordings rather than sampling frames:

```bash
python train_takheliped.py step2 --checkpoint-every 0.25   # stages 1-2 on single frames, the adopted recipe by default (nms-mean, mirror, nearest labels, dropout 0.1); then average_checkpoints.py; --max-range-m sets the model range (default 10 m)
python train_takheliped.py step3a --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth     # stage 3 on stage 2's candidates (builds their cache first)
python train_takheliped.py step3b --stage2 ../checkpoints_three_horizon/step2_calibration.best.pth --memory ../checkpoints_three_horizon/step3a_object_memory.best.pth   # whole detector with feedback
#   step3b takes no --label-* flags: it reads the beam target, its radius and the dropout out of the stage-2
#   checkpoint and prints them, because fine-tuning has to minimise the objective those weights already minimised.
python train_takheliped.py step4 --stage2 ... --memory ... --joint ../checkpoints_three_horizon/step3b_joint.best.pth   # SORT and slot-count ablations, no training
python scan_anomalies.py --dataset frog    # raw-scan noise report: no-return encodings, invalid runs, spikes, jitter, timestamps (also drow, jrdb)

# Another FROG partition. `--frog-mode` reaches every step that loads frames and is **stored in the checkpoint**,
# so `evaluate.py` scores the partition the weights were trained on and refuses to put two in one pass. It also
# keys the stage-3 candidate cache, and a resume file written under another partition is refused rather than used.
python train_takheliped.py step2 --frog-mode balanced --no-aggregator --label-sigma-m 0.3 --seed 0 --out-dir ../checkpoints_three_horizon/balanced_stage2_s0 --resume
python queue_balanced.py --list                     # the whole one-seed chain plus the published pair on balanced's test

# Score a trained detector on a partition it did NOT train on -- the like-for-like comparison, no training.
# Stride 5 by default, because the frozen 86.29% is a stride-5 number; the partition mismatch is printed and
# stored in the output rather than refused, since that mismatch is the whole point of the mode.
python train_takheliped.py score --stage2 ../checkpoints_three_horizon/balanced_stage2_s0/step2_calibration.averaged.pth \r
    --memory ../checkpoints_three_horizon/balanced_stage3_s0/step3a_object_memory.best.pth \r
    --frog-mode official --split test --out ../results/score_balanced_on_official.json   # ~7 min on the CPU

# Is the partition what the loader claims? Real recordings, not the synthetic fixtures the unit tests use.
.venv/Scripts/python.exe -I utils/check_balanced_partition.py                 # all three splits, ~10 min
.venv/Scripts/python.exe -I utils/check_balanced_partition.py --splits val    # one at a time, for memory
python slot_experiments.py horizon --memory <step3a ckpt> --stage2 <step2 ckpt>    # how long a memory the model uses: AP against how often it is emptied
python slot_experiments.py odometry --memory ... --stage2 ... --sensor-memory <D1 ckpt>  # AP against odometry drift, room frame vs sensor frame
python slot_experiments.py crowding --memory ... --stage2 ...                    # AP by people per frame, candidates vs memory
python slot_experiments.py cost --memory ... --stage2 ...                        # ms per frame against slot count, 64-720
python slot_experiments.py odometry --memory ... --stage2 ... --out ../results/<name>.json   # --out names the results file; without it every run of a mode overwrites the same a51_<mode>.json, which destroyed E2's and E4's numbers once
python empty_scene.py --stage2 <step2 ckpt> --memory <step3a ckpt>               # detections per frame on FROG transferred's 72,533 person-free frames, where every one is a false positive
python empty_scene.py --stage2 ... --memory ... --frog-mode balanced --split test   # the same count on another partition's person-free frames; only those frames are counted and a split with none is refused (official is 100% populated)
python empty_scene.py --stage2 ... --memory ... --no-calibration                  # ignore the stage-3 checkpoint's fitted (temperature, bias) so a calibrated arm and an uncalibrated one are read at the same thresholds; off by default, which reproduces the published rows
python queue_person_free.py --list                                                    # both arms of the person-free comparison on balanced test's person-free frames: the balanced-trained pair, the official-trained one at matched scale, then the official one as published (~45 min)
python score_memory.py --memory ... --stage2 ... --out <json>                    # score an interrupted run's best checkpoint
python calibrate_rescore.py --memory ... --stage2 ... --out <json> [--frames <npz>]  # fit (temperature, bias) on val so a fixed threshold means something (~65 min/seed)
python calibrate_rescore.py --memory ... --apply <json>                          # store an already-fitted pair in the checkpoint, re-checking its gates; seconds, no re-measurement
python export_weights.py --all --out ../weights_archive/<release> --zip           # the release: every reported seed as safetensors + JSON, the median-val seed recommended, index.json, a ZIP; a minute, every pair loaded back
python export_weights.py --restore ../weights_archive/<release>                   # the way back: every pair as the .pth checkpoints it was exported from, any file already there kept
python queue_score_calibration.py --list                                                    # the three-seed chain, run via run_queue.py so the ROCm teardown hang cannot block the next seed
python queue_phantom_column.py --list                                                    # the phantom column re-measured on the calibrated checkpoints; empty_scene.py unchanged, the key comes from the checkpoint
python queue_frozen_tracking_baselines.py --list                                                    # the frozen candidates:'s rule/track/arms/report at three seeds on the frozen candidates, then summary (~13 h); `report` is blocked if `rule` fails
python judge_arms.py                                                            # every stage-3 arm's deltas and verdicts against a control's three-sigma bars; stdlib only, safe beside a running job
python train_takheliped.py step3a --stage2 ... --visibility                   # give the coasting head the free space the laser saw past each slot; rebuilds the candidate cache once
python tracking_baselines.py rule                                               # E15: the memory's bookkeeping with a rule score, 54-config grid on val, then test (~2.5 h)
python tracking_baselines.py track --workers 6                                  # E14: SORT, ByteTrack, ByteTrack + CBMOT by coordinate descent on val, then test (~35 min); never beside another torch job
python tracking_baselines.py arms                                               # every memory checkpoint's frames, test (every annotated frame) and val, plus LFE (~1 h)
python tracking_baselines.py report                                             # AP with block-bootstrap intervals, GOSPA, strata, first-detection latency -> a56/report.json (~15 min)
python tracking_baselines.py latency [--device cpu --threads 4]                 # E22: the whole detector streamed one scan at a time, stage by stage
python tracking_baselines.py merge --workers 6                                  # merge radius per saved output, chosen on val, bootstrapped, double reports dissected -> a56/merge.json (~10 min, needs arms + track)
python tracking_baselines.py {rule,track,arms,report} --stage2 <step2 ckpt> --out <dir> --arms E13:<run>   # the same replays on another stage 2 and memory; one --out per stage-2 seed, --arms on arms/report/merge
python tracking_baselines.py summary --out ../checkpoints_three_horizon/a61    # <out>/s*/report.json lined up by arm, with each bootstrap pair's intervals above zero counted -> <out>/summary.json
python tracker_sweep.py --tracker byte | byte-cbmot                             # ByteTrack (with CBMOT confidence) on the published LFE detectors
python train_takheliped.py step3a --stage2 ... --train-drift-m-per-s 0.05    # train with odometry drifting at a rate drawn per stream, the repair for D1's conditional win
python train_takheliped.py step3b --stage2 ... --memory ... --oracle-prior    # feed stage 2 a ground-truth prior: the ceiling on what feedback could buy
python train_takheliped.py step3b --stage2 ... --memory ... --no-rescore      # drop the rescoring correction, leaving the prior as memory's only route to the loss
python verify_oracle_prior.py --joint <step3b ckpt>                             # is E12's oracle prior real on recorded frames, and did the feedback weights move? needs the machine to itself
python measure_prior_share.py --runs a51_e12b_oracle a51_e12a_norescore        # what fraction of stage 2's bottleneck the feedback prior carries; explains E12's null
python judge_arms.py --control a51_b0_short --json ../results/a51_arms.json      # the same against the older control, written out as data
python memory_diagnosis.py --slot-speed --cache .takheliped_cache/<test cache>.pkl   # slot velocity against a >= 1 s displacement reference, stamped dt vs the trainer's running average; no model
python memory_diagnosis.py --recovery --stage2 ... --memory ... --out <json>     # who stage 3 misses, whether a slot holds them, and whether a candidate exists at all (feedback's headroom)
python takheliped_oracle.py             # the interpolation bound on OUR candidates: recall headroom above stage 2, and how much of it stage 3 takes (FROG by default; --dataset, --frog-mode, --split, --threshold 0 0.3)
python duration_curve.py --dir ../checkpoints_three_horizon/step2_control ../checkpoints_three_horizon/step2_dropout01   # test AP against training duration, from `step2 --checkpoint-every`'s checkpoints; pass --out, or it overwrites duration_curve.json; ~3.5 min per checkpoint
python stage2_probe.py --stage2 <step2 ckpts> --stride 5                        # the same stage-2 outputs through 7 decoders (vote grid, DR-SPAAM's NMS, LFE's peaks...), and recall by range and crowding against LFE at matched FP (~5 min per checkpoint)
python stage2_probe.py --stage2 <step2 ckpts> --split val --stride 25 --out ../results/stage2_probe_val.json   # the decoders' AP on val, where a decoder is chosen
python train_takheliped.py step2 --label-assign last --no-mirror --dropout 0   # the recipe before 2026-10-06; the defaults are nearest-person labels, mirroring and dropout 0.1, decoded by nms-mean
python train_takheliped.py step2 --input-features lfe | --channels 8 16 32   # ladder F1 / W: LFE's input alone, LFE's widths; the probe and averaging rebuild either from the checkpoint's args
python train_takheliped.py step2 --batch 8 --max-epochs 5 --min-epochs 5 --schedule exponential --lr 1e-3 --min-lr 1e-6 --weight-decay 0 --select last   # ladder R: DR-SPAAM's protocol; tests the last weights, kept as step2_calibration.last.pth beside the best
python coarse_e2e.py                                                            # the coarse convolution's verdict: the six E13 detectors' AP, AP@0.3, recall at a shared FP budget and first-second recall, and drop/keep for the coarse convolution; re-scores from its saved frames, since the coarse checkpoints no longer load (code at e76aa94)
python average_checkpoints.py ../checkpoints_three_horizon/<run> [...]         # stage 2's weight averaging (recipe since 2026-10-06): val-chosen window of a `--checkpoint-every 0.25` run -> <run>/step2_calibration.averaged.pth (~2 min per run)
# PASS THE RUN'S OWN DATASET FLAGS. Until 2026-11-06 this script ranked every window on FROG `official` val
# whatever the run trained on, and three runs chose their window on the wrong data (`memory/gotchas.md`).
python average_checkpoints.py ../checkpoints_three_horizon/<run> --dataset drow        # ranked on DROW val
python average_checkpoints.py ../checkpoints_three_horizon/<run> --beam-stride 2       # ranked at 0.5 deg
python average_checkpoints.py ../checkpoints_three_horizon/<run> --frog-mode balanced  # ranked on `balanced` val
python average_checkpoints.py ../checkpoints_three_horizon/<run> --dataset drow --rank-only   # re-rank and report only: writes averaging.rank_only.json, leaves the averaged checkpoint (and the old averaging.json) alone
python train_takheliped.py step1        # stage 3 on cached LFE-Peaks candidates, the memory in isolation (dropped from the plan 2026-09-15)
```

Every step takes `--resume`, **verified end to end on 2026-09-24** by killing a run at epoch 3 and relaunching it: it continued at epoch 4 with its validation curve and gate unbroken, then finished and wrote its results. It continues from `<step>_resume.pth` in `--out-dir` -- written after each evaluation, so a crash costs the time since it rather than the whole run. Relaunch the identical command with `--resume` added; it is off by default, so a fresh run never picks up an old state by accident.

**Long queues run through `utils/run_queue.py`**, which replaced the eight hand-copied PowerShell launchers. A queue is a committed Python module that builds `Job`s and calls `main`:

```bash
python ../checkpoints_three_horizon/<queue>.py --list          # the queue in dependency order, and which jobs are already done
python <queue>.py --steps ladder_probe a61_summary             # only these jobs; the others count as satisfied
python <queue>.py                                              # everything whose dependencies are met and whose outputs are missing
```

Each job names the files that prove it finished, so a finished job is skipped and an interrupted one is retried from its own `--resume` state, up to three attempts. A job whose log carries a training guard (`not finite at chunk`, `candidates' val AP moved`, `the training loss is`) stops after one attempt, because retrying cannot fix a run that is wrong rather than interrupted, and **a job whose dependency failed is recorded `BLOCKED` and never starts** -- the mistake the copied launchers made, since they waited for an idle machine and a stopped chain makes the machine idle. Progress goes to `checkpoints_three_horizon/progress.txt` in the `QUEUE <job> ...` format the watchers poll. Launch it detached through the Task Scheduler (`long-running-tasks.md`).

Each writes `../checkpoints_three_horizon/<step>_*.best.pth` (the run's best, whatever epoch or stage produced it) and `<step>_results.json`; every budget flag is in `--help`, defaults as in `--help`.
**There is no `--max-hours`** (removed 2026-10-09): a run is bounded by `--max-epochs` and `--patience`, and the wall-clock cap only ever truncated a healthy run -- it ended the first full-curriculum step 3a inside its first chunk-length stage. `--limit-recordings N` makes a smoke run. Launch long runs as a detached process, not as a child of an agent session, which ends with the session.

`--frog-mode {official,transferred,balanced}` selects the FROG partition (default `official`, the published benchmark).

**The ablation flags, and which script scores each.** Every one of these is recorded in the checkpoint and restored from it
(`network_shape` for stage 2, `object_memory` for stage 3), so a checkpoint rebuilds into the network it was trained as and
one written before a flag existed falls back to the adopted default.

| flag | step | item | arms |
| --- | --- | --- | --- |
| `--recurrence selective\|gru\|mingru` | `step3a` | 16 | which rule updates a slot's state; **only `selective` sees `dt`**, which is the comparison |
| `--vote-frame beam\|sensor` | `step2` | 18 | which frame the head regresses the offset to a person's centre in |
| `--block convnext\|residual` | `step2` | 19 | which block carries the U-Net's depth |
| `--channels 64 128 256` | `step2` | 19 | the widening half of the shape sweep; no new code was needed |
| `--gather-width-m`, `--gather-samples` | `step2` | 15 | the metric-width first layer -- **answered on FROG, it costs 1.42 pp**; reopened once on DROW, where a beam covers twice the arc |
| `--head binary\|multiclass`, `--class-norm softmax\|sigmoid` | `step2` | 84 | whether the head emits one person logit or a score per annotated class, and how a multi-class one is normalised. The vote regression is shared either way |
| `--eval-max-range-m` | `step2`, `score` | 82, 86 | score a finished pass again inside a tighter radius, both readings. Scoring only -- `--max-range-m` is what shapes the network |

Their queues: `queue_selective_vs_gru.py` (the recurrences, each with its own CPU latency job) and `queue_vote_frame_and_block.py` (three stage-2
arms at three seeds, each followed by its weight average, then one `stage2_probe.py` pass over all twelve checkpoints).

**The adopted architecture, as of 2026-10-27** -- slots + minGRU, **no aggregator, no curriculum, `dim 64`**
Stage 2 needs `--no-aggregator`; stage 3 needs these six flags and nothing else:

```powershell
cd utils
.\..\.venv\Scripts\python.exe train_takheliped.py step2 --checkpoint-every 0.25 --no-aggregator --seed 0 --out-dir ../checkpoints_three_horizon/<name>
.\..\.venv\Scripts\python.exe average_checkpoints.py ../checkpoints_three_horizon/<name>          # stage 3 loads the AVERAGED weights
.\..\.venv\Scripts\python.exe train_takheliped.py step3a --stage2 ../checkpoints_three_horizon/<name>/step2_calibration.averaged.pth --no-exchange --no-learned-match --no-coast --recurrence mingru --chunk-s 10 --dim 64 --seed 0 --out-dir ../checkpoints_three_horizon/<arm>
```

**The defaults are deliberately NOT the adopted recipe**, and flipping them would be a mistake: `network_shape` falls
back to a constructor default for any flag a checkpoint predates, so defaulting `aggregator=False` would make every
older stage-2 checkpoint rebuild without it and refuse its own weights.

**The matched CPU latency sweep**, which has now been needed four times and got
done wrongly once:

```powershell
cd utils
$s2 = "../checkpoints_three_horizon/a69_no_aggregator_s0/step2_calibration.averaged.pth"
foreach ($r in 1..3) { foreach ($a in @("dim128:a70_baseline_s0", "dim64:a71_dim64_s0")) {
  $n, $d = $a -split ":"
  .\..\.venv-ort-dml\Scripts\python.exe tracking_baselines.py latency --device cpu --threads 4 `
    --stage2 $s2 --memory "../checkpoints_three_horizon/$d/step3a_object_memory.best.pth" `
    --out "../results/lat_${n}_r${r}"
} }
```

**Five things make it valid, and dropping any one invalidates it.** The CPU rows run under **PyTorch's stock CPU wheel**
(`.venv-ort-dml`), never `.venv`, whose ROCm build does its CPU matrix products on an OpenBLAS that ignores `--threads`
(`gotchas.md`; decided 2026-12-14, the comparison table's whole protocol in `interpreting-evaluation.md`).
The arms must be **interleaved within one
session**, because rows from different sessions drift ~3% and that is how the wrong `gru_cpu` row (23.87 ms
against a true 20.57) was produced. The host must be **idle** -- do not run the sweep while anything trains, and do
not run anything else while the sweep runs. Each run needs **its own `--out`**, because the tool names its file
`latency_cpu_t4.json` from the device and thread count only and silently overwrites otherwise. And the **`stage2`
phase is read first**: it is byte-identical work across arms, so its spread *is* the session's noise floor, and it also
catches ordering bias -- in the 2026-10-27 sweep it showed `dim 64` running 0.31 ms slower on identical work purely
because it went second.

**When the arms' stage 2s differ** -- a stage-2 change priced end to end, each arm with its own stage 2 and the stage 3
trained on it -- the `stage2` phase is the thing being measured, not the noise floor. Read the **`memory` phase** for
the floor instead, provided both memories share one recipe and feature width: it is the same arithmetic in both arms.
In the per-beam norm's end-to-end sweep (2026-11-13; `results/lat_freeze_frozen_r1-3` against
`results/lat_freeze_per_beam_norm_k5_r1-3`) the two memory phases agreed to 0.04 ms.

**`calibrate_rescore.py` is post-hoc and monotone, and that is the whole safety argument**. It fits
`calibrated = (logit + bias) / temperature` on **val** by binary NLL, so **AP, recall at matched false positives and
every other rank-based number cannot move** -- only the fixed-threshold columns do, which is the decalibration the diagnosis
phase 1b measured and never fixed. Four things to know before using it:

- **It refuses `--split test`**, because a transform chosen on the split it is reported on is not a measurement.
- **The fitted pair lives in the checkpoint's top-level `calibration` key**, not in `args`: it is fitted after training,
  so recording it as a training argument would claim something that never happened. `object_memory` reads it back and
  **falls back to the identity `(1.0, 0.0)`**, so every checkpoint written before the key scores bit-identically.
- **It is applied to the candidate logit only**, never to the coasting head's. Without that head `_coasting` pins the
  slot logit at `SILENT_COAST_LOGIT`, and a bias there would un-silence the coasting head that was removed.
- **A write refuses when the label cross-check disagrees** with the reported metric by more than 2 pp, or when AP moved
  by more than `AP_TOLERANCE` (1e-6). `_prec_rec_2d` is deliberately *not* refactored to supply the labels, because
  every published number in this repo rests on it, so the two must be compared rather than assumed equal — **at the
  operating threshold on both sides**, which is the only place they are comparable. All three freeze seeds agreed to
  ~0.001.
- **The labels follow the metric's rule, not `candidate_targets`'.** `greedy_labels` accepts detections in descending
  score order, one-to-one within the match radius, exactly as `_prec_rec_2d` accepts its prefix. `candidate_targets`
  minimises **distance** and is score-blind, so it gives a person to a candidate 0.1 m away scoring 0.05 over one
  0.3 m away scoring 0.9 — labelling the metric's own true positive a negative. That noise is anti-correlated with the
  score, which is the one kind a temperature fit cannot survive. It cost the first attempt (`CHANGELOG.md`).
- **Use `--apply <json>` to store a pair, not a fresh `--write`.** Writing is two floats; re-running the fit to do it
  redoes ~55 min of scoring per seed. **Where the hour goes:** ~8 min of GPU replay, then `score_detections` **twice**
  (uncalibrated and calibrated) over 2.1 M detections. So `--frames` buys reproducibility — a re-fit needs no GPU, no
  checkpoints and no 1 GB candidate cache — and **not** wall clock.
- **Run the seeds through `run_queue.py`** (`utils/queue_score_calibration.py`), never a shell loop: the script's `os._exit` still
  leaves the process lingering, and in a loop that hang blocks the next seed. The runner caps it at one
  `EXIT_GRACE_SECONDS`.

**`--state-grad-clip FLOAT`** bounds each frame's gradient at the carried slot state, in the
training loop rather than the model, so the forward is bit-identical. **It is off by default and must stay off** for
any arm being compared with one already measured: `a74_fixed256_s0`'s 85.73% trained without it. It is needed only by
`--iterations > 1`, whose residual update compounds 2.1x per frame and overflows float32 about 60 frames into a chunk.
The epoch line then reports `clipped N/M frames`; a high share means the estimator was modified heavily and the arm's
number needs that said out loud. **Calibrate the bound before trusting an arm that uses it**: replay a chunk through a
healthy arm with the hook counting only, read the p100 per-frame state-gradient norm, and set the bound an order of
magnitude above it. No value is baked in, and the 10.0 used in the gradient probe was arbitrary. `GRAD_CLIP` cannot substitute -- it runs after `backward` has already finished.

**Pricing one flag against another** uses the same latency sweep, one `--memory` per arm, which is how `iterations`
1-against-3 was priced at 19.65 against 31.45 ms total (2026-10-28). Any two memory checkpoints of the same feature
width are interchangeable here, because only the arithmetic per frame is being timed, not the accuracy -- so arms
trained on different stage 2s can still be compared, provided **one** `--stage2` is passed to both so the `stage2`
phase stays byte-identical.

**Never** use `step3a_results.json`'s `memory_ms_per_frame` instead. It is timed on whatever device trained the arm,
which is the GPU here.

**`queue_freeze.py` is the three-seed freeze**, prepared and **not launched** -- it trains stage-2
seeds 1 and 2 (seed 0 already exists as `a69_no_aggregator_s0`), averages each, then runs the three stage-3 arms, about
13 h. `--list` shows what it would do without running anything. It deliberately contains **no latency job**: the CPU protocol's
protocol is a matched, interleaved sweep on an idle host, and a sequential queue runs each job in its own session,
which is how the wrong `gru_cpu` row (23.87 ms against a true 20.57) was produced.
It is **stored in the checkpoint**, so `evaluate.py` defaults to the partition the weights were trained under and refuses to score two differently-partitioned checkpoints in one pass.
`transferred` shares `official`'s train and val exactly, so one checkpoint serves both; `balanced` does not, and its val contains a recording the published baselines trained on.

`--detector` choices: `drow` (DROW3's cutout network, trainable since 2026-11-08 so DR-SPAAM's own recipe can be re-run as a known answer), `spacetime_cnn`, `li2former`, `li2former_official`.
**`li2former` and `li2former_official` are different architectures, and only the second one's numbers may go in a Li2Former
row**: the first is this project's reading of the paper's prose (4.70 M parameters), the second wraps the authors' released
network (16.85 M as trained here, 29.47 M as their `__init__` builds it), downloaded into the gitignored `include/` tree by
`library/setup.py` and never vendored because it is GPL-3.0 (`detector-architectures.md`).
`li2former_official` takes no `--dropout` or `--time-frame`: it is built from their configuration, with **three stated
departures from their `ros_li2former.yaml`, all required to reach the paper's model** -- `MODE: PARALLEL` instead of their
deployment setting `TEMPORAL` (which never calls the spatial encoder, leaving 22.07 M parameters without a gradient),
`add_bf=False`, because their `SERIAL`/`PARALLEL` branches cannot run the auxiliary stream they hardcode on, and
**`NUM_CTS: 720` instead of their robot's 90**, which is the cap on their position encoding and so on the number of beams
a scan may have: DROW has 450, JRDB 541, FROG 720, and under 90 the omni-dimension modes die on the first batch with
`The size of tensor a (450) must match the size of tensor b (90)`. It changes no parameter -- the encoding is a buffer,
closed-form in the position -- and `ConvBackbone` ignores the value entirely.
**It needs `--lr 1e-4`**, not `train.py`'s `1e-3` default: that default is tuned for this repo's small CNNs and killed the
regression head in two epochs on a 29.5 M pre-LN transformer.
(`fullscan_tcn` and `temporal_unet` were retired on 2026-10-31; their code last existed at commit `98b0716`.)
`--dataset {drow,frog,jrdb}`, `--dtime N` (temporal stride — **also stored in the checkpoint**, so `evaluate.py` picks it up automatically), `--no-align-scans` (disable odometry-based rotation correction), `--no-frame-cache` (trade time for ~2.6 GB less RAM on FROG's full train split).

**Resuming is safe, with one gotcha.** `.best.pth` is written atomically (temp + rename) on every wp-AUC improvement and carries weights, optimizer state, epoch and the `val_wp_auc` it was selected on — so a crashed run loses at most one epoch, and resuming will not overwrite a better checkpoint with a worse one.
The gotcha is arithmetic: `--epochs N` with `--resume` runs N *further* epochs, counted from the checkpoint's own epoch, not up to N in total.

**Early stopping and model selection run on val wp-AUC**, not `val_loss` (which swings 3x with batch composition — `interpreting-evaluation.md`).
`--patience` counts epochs without a wp-AUC improvement; `--auc-max-frames` (default 2000) caps the per-epoch gate to a strided subsample of the val split, while the reported number always uses all of it.
`--epochs 100 --patience 15` are the defaults, roughly matching LFE-Peaks/LFE-PPN's own recipe.
Run `python train.py --help` for the full, current flag list — it changes more often than this file does.

## Evaluation (`utils/evaluate.py`, run from `utils/`)

```bash
python evaluate.py --dataset drow --drow --drspaam                                   # published weights, no training needed
python evaluate.py --dataset frog --lfe-peaks --lfe-ppn                              # bundled ONNX weights
python evaluate.py --dataset frog --split test --spacetime-cnn ../checkpoints/spacetime_cnn.best.pth           # --eval-dtime now defaults to the checkpoint's own value
python evaluate.py --dataset drow --verify --no-bench                                # dataset FoV/annotation sanity stats only, no models
python evaluate.py --no-eval --n-beams 720 --time-frame 5                             # synthetic-data speed benchmark, no dataset needed
python evaluate.py --dataset drow --split test --eval-r 0.5 --upstream-grid --no-bench --li2former-official ../checkpoints_drow/li2former_official_parallel_resumed.best.pth
```

The benchmark runs by default; `--no-bench` skips it.
The zero-history ablation's flags (`evaluate.py --eval-zero-history`, `train.py --zero-history`) left with the superseded windowed detectors; `utils/ablation_zero_history.py` keeps the record of that measurement.

`--eval-batch-size N` (verified numerically equivalent to `batch_size=1`, much faster) and `--eval-stride N` (systematic frame subsample — see `interpreting-evaluation.md` before trusting a strided FROG number) both cut a full-test-split run from hours to minutes.
`evaluate.py` flags mirror the detector registry: `--drow [WEIGHTS]`, `--drspaam [WEIGHTS]`, `--spacetime-cnn WEIGHTS`, `--li2former WEIGHTS`, `--li2former-official WEIGHTS`, `--lfe-peaks [WEIGHTS]`, `--lfe-ppn [WEIGHTS]` (omit `WEIGHTS` to use bundled/published weights where available).
`--out FILE` also writes each detector's four AUCs as JSON, which is what lets a queue tell a finished evaluation from an interrupted one; with `--upstream-grid` the four cells go in beside them, under `upstream_grid`.
`--upstream-grid` runs inference **once** and scores that one pass four ways -- our decoder and Li2Former's, crossed with our wp-AUC and their `calPrecisionRecall` AP -- so a difference between the cells lands on a named half of the measurement rather than on "the harness". Li2Former's suppression is DR-SPAAM's `nms_predicted_center` line for line, so its "theirs/ours" cell is also DR-SPAAM's decoder under the metric DR-SPAAM and this project share. It needs the upstream tree in `include/`, costs one CPU pass per radius (~2 h on DROW test), and its baseline cell reproduces `--eval-r`'s own number to 1e-9. The 2026-11-03 answer: the whole decode-and-score path is worth **+0.1 pp at `d = 0.5` and +0.5 pp at `d = 0.3`** (`performance-log.md`).
Run `python evaluate.py --help` for the full, current flag list.

## Rendering

```bash
python render_video.py --dataset frog                                    # MP4, native annotation-rate playback
python render_video.py --dataset drow --split train --seq 0 --fps 5
python render_video.py --drow weights_drow.pth --max-frames 300
```

## Odometry (`utils/generate_frog_odometry.py`, run from `utils/`)

```bash
python generate_frog_odometry.py                                # writes <h5-stem>_odom.npz sidecars via ICP scan-matching, for any session that has no real official odometry file
python generate_frog_odometry.py --inlier-thresh 0.15 --min-inliers 10
```

Only needed as a fallback — `FROG_Dataset.download()` fetches the real, official per-session odometry first; see `data-model.md`.

## Dataset-property analysis (run from `utils/`)

The measurements behind [`dataset-properties.md`](dataset-properties.md). All model-free except `--phantoms`, all minutes rather than hours.

```bash
python motion_analysis.py --dataset frog --people        # how long people stay still (the horizon question)
python motion_analysis.py --dataset drow --people        # the same, in a care facility rather than a museum
python motion_analysis.py --people --gate-floor 1.0      # sensitivity: the conclusion must survive the gate
python motion_analysis.py --phantoms                     # the same measure on a detector's false positives (FROG only)
python phantom_analysis.py                               # phantom persistence + phantom-vs-duplicate split
python motion_analysis.py --headroom                     # of the people a static model misses, how many move?
python temporal_oracle.py                                # upper bound on what any trajectory reasoning could buy
python horizon_sweep.py --detector lfe-peaks            # how long a horizon each oracle half actually needs
python horizon_sweep.py --discrimination                # the role-C bound on POPULATED frames, where a filter can destroy people too
python horizon_sweep.py --discrimination --merge-radius 0.4   # the same at LFE-Peaks' pre-2026-09-10 merge radius, cached under its own key
python range_probe.py                                   # recall vs range, and the sub-threshold miss budget
python repr_probe.py                                    # scale vs capacity, 1-NN over four window parameterisations
python odometry_alignment.py --dataset jrdb              # do the scans and the odometry agree? static structure across moving pairs, against yaw / mirror / heading alternatives and clock shifts
python trajectory_predictability.py --dataset jrdb       # how predictable people's paths are: a constant-velocity oracle at 0.5 / 1 / 2 s, and how long each stays in view (JRDB's own identities; DROW, FROG linked greedily, Sixth-Sense's crop and circle too: --dataset sixth-sense --split train)
python enclose_check.py --shape corridor                 # the corridor draw against the enclosed test scans it imitates (loads DROW)
python nms_sweep.py --skip lfe_ppn         # range-aware merge radius r(d) = a + b*d
python nms_sweep.py --skip lfe_ppn --score-by operating-point   # the same radius, scored on recall/duplicates/close-pairs instead of AP
python persistence_map.py                               # role C: world-location persistence over detections
python persistence_map.py --background                  # role C: background model from raw scan returns
python slot_budget.py                                   # how many object-memory slots K stage 3 needs, per retire window
python slot_budget.py --memory                          # value-ranked slot eviction vs unlimited K and a person-aware oracle
```

**`nms_sweep.py --score-by` picks the question, and the two answers disagree.**
`ap` (the default) sweeps against average precision; `operating-point` sweeps against what Tier 0 measured — recall, duplicates, phantoms and close-pair misses at a fixed threshold.
AP prefers a *larger* merge radius than the operating-point view does, because a duplicate is a full false positive while a close-pair miss costs only one missed person (`rejected-ideas.md`).
Quote which one a radius came from.

**`range_probe.py` and `repr_probe.py` both cache** (`utils/.range_cache/`, `utils/.repr_cache/`), so only the first invocation per configuration pays for the detector pass or the window build.
`range_probe.py`'s recall figures are at a **single operating point** (`--thresh`, default 0.3), which is not AP — see `static-detector-diagnosis.md` before quoting one.

**`--gate-floor` is the knob to distrust.** Trajectory association needs a gate wide enough to absorb annotation jitter, and one sized from motion alone is far too tight at 26 Hz (2.5 m/s over 38 ms is 9.6 cm). Too tight and trajectories shatter into singletons, which biases every statistic *toward* stationary people — the direction that happens to flatter this project's hypothesis. Check any conclusion at 0.4, 0.6 and 1.0 before believing it.

**`--min-seq-seconds` filters by duration, not frame count**, because 1,000 frames is 38 s of FROG and 100 s of DROW, and DROW labels ~486 frames per 18-minute session.

## Informational-capacity proxy (`utils/informational_capacity.py`, run from `utils/`)

```bash
python informational_capacity.py   # full (T, dtime) grid, CPU-only, no training, ~a few minutes
```

No flags — edit `T_VALUES`/`DTIME_VALUES` at the top of the file to change the grid.
Methodology, citations and the current grid: `informational-capacity-proxy.md`.

## Checks

```bash
.venv/Scripts/python.exe -m pytest tests -q               # 1,218 tests, ~105 s, CPU-only, no GPU or dataset needed — run after every edit
python memory/scripts/machine_is_free.py && python -m pytest tests -q   # the guard first: the suite has killed two live training runs
python memory/scripts/verify_memory.py                    # docs: links, indexes, markdown rules
python memory/scripts/verify_memory.py --strict            # same, but style warnings fail the run too
.venv/Scripts/python.exe -I utils/check_upstream_convention.py   # their decoder against real DROW frames and oracle votes, not synthetic ones (rule 4)
```

There is no typecheck/parse step faster than the test suite itself — a minute already is the cheap check here.
The test suite runs by hand only; there is no CI job invoking `pytest` yet (`TODO.md`).

## Linting

```bash
ruff check library/ utils/                                  # the project's own Python: the bug-shaped rules, clean as of 2026-10-11
ruff check --config memory/scripts/ruff.toml memory/scripts/   # the automation scripts in memory/scripts/ only
actionlint                                                       # workflows, plus shellcheck on run: blocks
npx markdownlint-cli2 "**/*.md"                                  # markdown, if Node is available
```

No linter is configured yet for the C++, or for `entrypoint.sh` and the `Dockerfile` under `deploy/docker/` — see `coding-guidelines.md` and `TODO.md`.

## Commands whose output is easy to misread

- **`evaluate.py`'s AUC number without checking which regime produced it.** The same "DROW" column can mean a published-weights zero-shot transfer from FROG, a from-scratch DROW-native retrain, or a fine-tuned-from-FROG checkpoint — three different numbers that have all appeared for the same architecture.
  Check `interpreting-evaluation.md` before quoting one.
- **`train_all.py`'s printed summary table** — historically mislabeled the agnostic (any-class) AUC column as "Test AUC" instead of person-class `wp` AUC; confirm which column a number came from before repeating it (see `AGENTS.md` rule 2b).
- **A `--eval-stride N` run's timing** looks like a full-dataset evaluation but only touched `1/N` of the frames — real for a quick check, not directly comparable to a `stride=1` number without accounting for it.

## Platform notes

- Windows Git Bash: redirect long-running command output to a file and read the file, never `tail`/truncate it unread (`AGENTS.md` I2) — this project's training/evaluation logs are routinely tens of MB and hours long.
- `make` targets assume a POSIX shell (`SHELL = /bin/bash` in the Makefile) — run them from Git Bash, not PowerShell directly.

## Another dataset

The dataset is a flag, and it defaults to `frog`, so every command on this page is unchanged by its existence.

```bash
# DROW, natively, at its own sensor limit -- the two values the dataset sets, and nothing else.
# `--max-range-m` is **step2's flag alone**: it shapes the network, so `network_shape` restores it from the
# stage-2 checkpoint and `step3a` rejects it. Passing it there stopped a chain three times in nine seconds.
python train_takheliped.py step2  --dataset drow --max-range-m 29.99 --no-aggregator --label-sigma-m 0.3
python train_takheliped.py step3a --dataset drow --stage2 <averaged> --chunk-s 10

# JRDB, read DR-SPAAM's way (memory/data-model.md): the driver's 25 m and a 0.4 m label radius. --max-range-m
# defaults to FROG's 10 m whatever the dataset, so it is always passed. queue_jrdb.py runs this chain.
python train_takheliped.py step2  --dataset jrdb --max-range-m 25 --no-aggregator --label-sigma-m 0.3 --label-radius 0.4
python train_takheliped.py step3a --dataset jrdb --stage2 <stage-2 run>/step2_calibration.best.pth --chunk-s 10

# JRDB's cutout reference: DROW3 T=1 on DR-SPAAM's base_drow_jrdb_cfg.yaml (their DROW recipe, the rate held to
# epoch 10, 0.4 m) with their JRDB targets, which train.py applies to any cutout on --dataset jrdb (jrdb_targets).
# The chain trains (34-42 min an epoch, about a day), scores test and train with evaluate.py, and runs
# jrdb_visibility.py on the weights. Its training job passes --resumable, so the run can stop and continue:
python queue_jrdb_cutout.py --list
#   pause:    schtasks /end /tn lidar_jrdb_cutout, then stop its processes -- the end does not reach the trainer:
#             Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? { $_.CommandLine -match 'queue_jrdb_cutout|drow_t1_drspaam_jrdb' } | % { Stop-Process -Id $_.ProcessId -Force }
#   continue: schtasks /run /tn lidar_jrdb_cutout -- the gate reruns, then training continues from
#             checkpoints_jrdb/drow_t1_drspaam_jrdb.resume.pth; only the epoch in progress is lost
# How much of a JRDB false-positive count is people the visibility rule drops: the same detections scored DR-SPAAM's
# way, with the unseen labels ignored, and with every label; each side is merged into results/jrdb_visibility.json.
# Each side also carries DR-SPAAM's AP band by band, cut at --range-edges (1.5 m by default), labels and detections both cut ("by_range").
.venv/Scripts/python.exe -I utils/jrdb_visibility.py --stage2 <run>/step2_calibration.best.pth --memory <run>/step3a_object_memory.best.pth
.venv/Scripts/python.exe -I utils/jrdb_visibility.py --cutout checkpoints_jrdb/drow_t1_drspaam_jrdb.pth
# What the false positives on no one sit on, from the rosbags' stitched panorama and Velodyne clouds: each one's bearing
# against the 2D person boxes and the height of what stands there; refuses to sort if either map misses the labelled people.
# Writes results/jrdb_false_positives.json and a rendered sample beside it (results/jrdb_false_positives/):
cd utils && ../.venv/Scripts/python.exe jrdb_false_positives.py --stage2 <run>/step2_calibration.best.pth --memory <step3a best> --cutout ../checkpoints_jrdb/drow_t1_drspaam_jrdb.pth

# Sixth-Sense (memory/data-model.md): trained and tested on the head camera's 64-ray crop of the fused scan
# (--dataset sixth-sense), and scored again over the OptiTrack full circle (--dataset sixth-sense-circle, score only).
# queue_sixth_sense.py runs JRDB's recipe on it and both readings.
python queue_sixth_sense.py --list
python train_takheliped.py score --dataset sixth-sense-circle --stage2 <best> --memory <step3a best> --test-strides 1 5
# Their released model, run as released, scored by their own scorer and by this project's AP on both views:
python sixth_sense_baseline.py --out ../results/sixth_sense_baseline.json
# ... on val's crop (body-tracker labels, no OptiTrack), and timed under the CPU protocol (4 threads, batch 1):
python sixth_sense_baseline.py --split val --out ../results/sixth_sense_baseline_val.json
python sixth_sense_baseline.py --latency 2000 --threads 4 --out ../results/<dir>/latency_cpu_t4.json
# ... this project's readings without the test's stalled front laser (their own scorer stays on the released file):
python sixth_sense_baseline.py --partition official-sanitized --out ../results/sixth_sense_baseline_sanitized.json
# The full circle scored inside each frame's camera window, how their model's crop figure is read; it refuses to run
# if the window keeps a label count other than the crop view's. --window-only-input hands the memory only the
# window's candidates (the moving-field-of-view diagnosis):
python sixth_sense_window.py --stage2 <run>/step2_calibration.best.circular.pth --memory <step3a best> --out ../results/sixth_sense_window_s0.json
# The same inside-the-window AP straight from the scorer, and a memory trained that way: the full circle as input, the
# loss and val's AP inside each frame's window (2026-12-04). Stage 2 and its fold networks wrapped (stamp_circular.py):
python train_takheliped.py score --dataset sixth-sense-window --stage2 <run>/step2_calibration.best.circular.pth --memory <step3a best> --test-strides 1 5
python queue_sixth_sense_window_memory.py --list
# The memory reading stage 2's decoder features, on fold network 0, against fold 0 alone and the featureless memory:
python queue_sixth_sense_features.py --list
# Every Sixth-Sense test figure re-scored on its partition's two stall variants, no training (2026-12-05): each
# released score job with --frog-mode <partition>-sanitized (the stalled rows dropped) or -stall-unscored (read, not
# scored), plus the authors' model; files in results/sixth_sense_stall/, named after the figure they re-read:
python queue_sixth_sense_stall.py --list
# The full-circle memory finalised on seeds 0 and 2 (2026-12-07; seed 1 is queue_sixth_sense_window_memory.py, now one
# window_memory(seed) per seed): every reading on official-stall-unscored, filed in results/sixth_sense_stall/, the
# circle's stage-2 and phase-4 readings left to the stall queue, which read them for every seed; plus seed 1's ranking:
python queue_sixth_sense_window_seeds.py --list
# Why the memory loses on the crop (2026-12-04): both scores of every candidate, precision at the head of each ranking,
# what moves there and the AP gap split by person and by false positive (slot age, range, window, label gaps, the
# other label source). A replay writes its table beside --out as .npz; --from-table re-reads it in seconds.
# --dataset sixth-sense-circle is the control: the same room with nothing leaving view (test, no --other-labels).
# --dataset sixth-sense-window (-tracker) reads a memory fed the full circle inside the camera's window, where its
# labels are, with the wrapped stage 2 (no window column, no --other-labels: its candidates sit in the sensor's frame).
# Every replay also reads recording by recording the candidates at 1-3 m on slots of 5 s or more (2026-12-05); --split
# train replays the training recordings as the memory trained on them, out of fold from its own fold networks:
python memory_ranking.py --stage2 <run>/step2_calibration.best.circular.pth --memory <step3a best> --dataset sixth-sense-window --split train --out ../results/sixth_sense_by_recording_train_s1.json
python memory_ranking.py --stage2 <run>/step2_calibration.best.pth --memory <step3a best> --dataset sixth-sense --split test --other-labels sensor --out ../results/sixth_sense_ranking_test_optitrack_s0.json
python memory_ranking.py --from-table ../results/sixth_sense_ranking_test_optitrack_s0.npz --out ../results/sixth_sense_ranking_test_optitrack_s0.json
# The same reading on any dataset (2026-12-06; renamed from sixth_sense_ranking.py): a fixed laser has no window column
# and no --other-labels, and its recordings are named by their place in the split. Phase 4's seed 0 of DROW, JRDB and
# FROG, exactly as phase 4 scored them, one queue:
python memory_ranking.py --stage2 <run>/step2_calibration.val_chosen.pth --memory <step3a best> --dataset drow --frog-mode official-densified --split test --out ../results/memory_ranking_drow_test_s0.json
python queue_memory_ranking.py --list
# The labels against OptiTrack's markers, the one source with identity (test only): each source's support in the scan,
# OptiTrack's per-ray labels against its markers, the tracker against the markers in its own view, and the marked
# people's paths (loads every split's crop; no network):
python sixth_sense_labels.py --out ../results/sixth_sense_labels.json
# The interpolation bound and the candidate ceiling (--threshold 0) on any dataset, read off evaluate's own frames:
python takheliped_oracle.py --dataset sixth-sense --stage2 <run>/step2_calibration.best.pth --memory <step3a best> --threshold 0 0.3 --streams 32 --out ../results/oracle_sixth_sense_test_s0.json

# FROG read at DROW's 0.5 deg spacing: every second beam, 360 of them, 45 sectors. Unlike the range limit
# this one **is** every stage's flag, because `dataset_spec` reads it from the command line rather than
# from the checkpoint -- so a stage that omits it trains at 0.25 deg on 0.5 deg weights and nothing objects.
python train_takheliped.py step2  --beam-stride 2 ...
python train_takheliped.py step3a --beam-stride 2 --stage2 <averaged> ...

# Stop training the non-person classes as background: the beams a wheelchair or a walker covers leave the
# classification loss, neither positive nor negative. Stage 2's alone, and a no-op on a one-class dataset.
python train_takheliped.py step2 --dataset drow --max-range-m 29.99 --ignore-other-classes

# FROG's stage 2 with DROW's supervision: only the training frames in DROW's pattern keep their labels (bursts of 20 at
# every 5th scan, one per 400 scans of each recording, 5% of FROG's frames); val and test are untouched.
python train_takheliped.py step2 --annotation-pattern drow --checkpoint-every 0.25 --no-aggregator --label-sigma-m 0.3 --seed 0 --out-dir ../checkpoints_three_horizon/frog_drow_pattern_s0

# The cutout's depth tunnel on the ten beam features: every depth delta clipped to DROW3's 1 m.
python train_takheliped.py step2 --dataset drow --max-range-m 29.99 --input-features tunnel ...

# One label radius per class, in the spec's class order (DROW: pedestrian wheelchair walker); one value still means
# every class. These are DROW's and DR-SPAAM's own radii, and a beam inside two disks goes to the one it is deepest in.
python train_takheliped.py step2 --dataset drow --max-range-m 29.99 --head multiclass --label-radius 0.35 0.6 0.4

# Stage 2 alone on any split, through the pass step2 scores its own test split with -- train beside test is
# fit against generalisation. Without --memory, `score` takes no stage 3.
python train_takheliped.py score --dataset drow --stage2 ../checkpoints_three_horizon/drow_stage2_s0/step2_calibration.best.pth --split train --test-strides 1 --out ../results/fit_drow_stage2_s0_train.json

# Is the path every TAKHeLiPeD DROW number came through the same as evaluate.py's, on the real files? FrameSplit
# against DROW_Dataset on every split, then DROW3's own detections re-scored on FrameSplit's labels (CPU, ~30 min).
cd utils && ../.venv/Scripts/python.exe check_drow_scoring.py   # not -I: it imports its sibling scripts
# Which DROW property makes locality matter: scene novelty against the training scenes (DROW and FROG, at a 10 m and a
# 30 m clip, with byte-identical scans counted), look-alikes near people, the kind of training recording, and ranking
# inside each frame against pooled AP -- our stage 2 and the retrained cutout scored per bin of each -- and the same
# ranking readings for our FROG stage 2 on FROG test. Not -I: it imports its sibling scripts. ~35 min, 20 of them the
# cutout over DROW train on the CPU; --readings picks any of novelty, drow-test, drow-train, frog-ranking, score-level,
# geometry, val-geometry (the last three: what moves our score level, and DROW's scan geometry against its train split's).
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings drow-test frog-ranking --out ../results/drow_locality_frog_ranking.json
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings val-geometry --out ../results/drow_val_geometry.json
# DROW repartitioned by scan geometry, and its control: regenerate the tables -- library/takheliped/
# datasets/drow_partitions.py, never edited by hand -- then train two seeds on each and read the verdict (~1 h).
cd utils && ../.venv/Scripts/python.exe drow_geometry_partition.py
cd utils && ../.venv/Scripts/python.exe queue_drow_partitions.py --list   # then launch detached, memory/long-running-tasks.md
# Item 104's two DROW arms (scan-normalised range, local level), two seeds each beside the headline, then reading 11 (~1 h).
cd utils && ../.venv/Scripts/python.exe queue_drow_locality_arms.py --list   # then launch detached
# The geometry partition's second phase: DROW3's cutout on geometry-balanced, DR-SPAAM's recipe, then scored on its test and train (~5 h).
# train.py and evaluate.py read DROW's partitions through --frog-mode, as train_takheliped.py does.
cd utils && ../.venv/Scripts/python.exe queue_drow_partition_cutout.py --list   # then launch detached
# The per-beam norm at kernel 5 and its follow-ups, one queue: the DROW pair (geometry-balanced, and the softmax
# multi-class head, retrained once its person score was fixed), FROG end to end at the frozen stage-3 recipe (three
# stage-2 seeds averaged, then stage 3 on each: about a GPU-day), and the averaging reading. Done jobs are skipped.
cd utils && ../.venv/Scripts/python.exe queue_position_norm_k5.py --list   # then launch detached
# Its readings alone: FROG end to end against the frozen detector; the softmax head against the binary one, part by
# part; where weight averaging puts each stage 2 against its own best epoch (FROG and DROW, both norms, ~40 min GPU).
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings freeze --out ../results/frog_freeze_k5.json
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings multiclass --out ../results/drow_softmax_k5.json
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings averaging --out ../results/stage2_averaging.json
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings heads --out ../results/drow_heads_k5.json
cd utils && ../.venv/Scripts/python.exe drow_locality_property.py --readings drow-stage3 --out ../results/drow_stage3_k5.json
# Averaging by val's choice among the unaveraged best checkpoint, the standard windows and windows centred on the run's
# own peak, into step2_calibration.val_chosen.pth beside the recipe's average (which stage-3 runs name, so it stays).
cd utils && ../.venv/Scripts/python.exe average_checkpoints.py ../checkpoints_three_horizon/<run> --dataset drow --val-chosen
# The model-free properties of DROW official / geometry-balanced and FROG official / balanced, train against test:
# scan geometry, people per frame, empty frames, look-alikes, range, beams per person. CPU, about 10 minutes.
cd utils && ../.venv/Scripts/python.exe dataset_properties.py --out ../results/dataset_properties.json
# Where DROW's labels sit on its scans, what a 0.6 m and a 0.35 m person disk take in, and how often a walker or a
# wheelchair has a person on top of it. Model-free, minutes.
cd utils && ../.venv/Scripts/python.exe drow_label_geometry.py   # not -I: it imports its sibling scripts
# Where a multi-class stage 2's labels go and where its detections land, both ways: a confusion table at 0.3 and at
# val's peak-F1 thresholds, the softmax on each labelled object's beams, the walker by range and by the view it gives
# of its user, recording by recording, every class's AP within 2, 4 and 7 m, on test and on val. Read on the
# annotations (official / balanced), never a densified partition. Minutes.
cd utils && ../.venv/Scripts/python.exe class_confusion.py --stage2 ../checkpoints_three_horizon/<run>/step2_calibration.val_chosen.pth \
    --dataset drow --frog-mode balanced --decode 0.5 1.0 1.2 --out ../results/class_confusion_<run>.json
# No network: in which places, at what range and (not for persons) in which views one class's labels lie on each split
# of a DROW partition.
cd utils && ../.venv/Scripts/python.exe class_confusion.py --dataset drow --frog-mode balanced --places --out ../results/walker_places_balanced.json
# No network, any dataset: every class's labels on each split, band by band of range -- the range paste's condition.
# Minutes; JRDB's load is the slowest.
cd utils && ../.venv/Scripts/python.exe class_confusion.py --dataset jrdb --ranges --range-edges 2 4 7 10 --out ../results/label_ranges_jrdb.json
# Every phase-4 DROW stage 2 (five official seeds, the repartitions' seed 0) read that way on its annotated partition,
# with --train: each class's objects, beams, few-beam share and softmax mass by range band on test and on its own
# training split (objects_by_range). Minutes a job, no training; launch detached (long-running-tasks.md).
python queue_drow_walkers.py --list
# The range paste (step2 --paste 0.5) screened: one seed of DROW stage 2 on official and one on balanced, the adopted
# recipe otherwise, val-chosen and read as above; then official's seeds 1-4 the same way, each against the phase-4
# seed it repeats. About an hour a stage 2; launch detached (long-running-tasks.md).
python queue_drow_paste.py --list
# The paste carried on: DROW's seed-0 whole detector on the pasted stage 2 and its two pasted day folds, calibrated and
# scored as phase 4 read seed 0, and JRDB's seed-0 stage 2 with the paste. About 7 h; launch detached.
python queue_paste_drow_jrdb.py --list
# DROW's whole detector with the paste over seeds 1-4: each phase-4 seed's two day folds trained again with --paste 0.5,
# the memory on them, calibrated and scored as phase 4 read that seed. About 30 h; launch detached, on request.
python queue_drow_paste_whole.py --list
# TAKHeLiPeD's seeds on every sub-row of the comparison table: FROG `balanced` seeds 1-2 (each its own full stage 2
# first), DROW `balanced` with the paste at seeds 0-2, Sixth-Sense `balanced` and `geometry-balanced` at seeds 0-2 with
# the memory trained on the full circle, each read as its sub-row's seed 0 or its row was. No latency job: the speed
# session times them. About 50 h and 25 GB of caches; launch detached.
python queue_sub_row_seeds.py --list
# The paste screened on Sixth-Sense: phase 4's seed-0 stage 2 with --paste 0.5, scored by stage 2 alone on the OptiTrack
# crop, the wrapped circle and the tracker crop, band by band at 2 / 4 / 7 m, beside the reference re-scored the same
# way; then `geometry-balanced`'s seed-0 stage 2 with the paste, scored on its tracker crop the same way. About 30
# minutes an arm; launch detached.
python queue_sixth_sense_paste.py --list
# The paste screened on FROG: the adopted seed-0 stage 2 with --paste 0.5 and, as a control, retrained unchanged;
# averaged, then the stored reference, the control and the paste scored band by band. About 1.5 h; launch detached.
python queue_frog_paste.py --list
# LFE trained on DROW by its authors' own code, one seed: DROW's official splits written in their HDF5 layout, both heads
# trained by their scripts as released in `.venv-lfe` (Python 3.9, TensorFlow 2.15, CPU), their test scripts run on DROW
# test and train and scored here; the released FROG weights scored on FROG train and test. Hours; launch detached.
# Needs their repository cloned into library/takheliped/include/lfe_upstream and `.venv-lfe` made (below).
python queue_lfe_drow.py --list
python lfe_on_drow.py export                                # the three DROW files, into lfe_upstream/drow
python lfe_on_drow.py score <their npz> --split test        # one of their test scripts' outputs, scored at 0.5 m
python lfe_upstream.py train_segmentation.py --as drow_x.py --set DATASET_FILE=... MODEL_NAME=... --collect PATTERN TO
# The same on JRDB's two 2D lasers, test only. Their DataLoader knows no 1,091-beam scan, so every script of theirs reads
# it through a copy that does (`--scan`, lfe_upstream.JRDB_SCAN): 1,092 beams, one wrapped, 0.2-25 m, a 0.4 m person.
python queue_lfe_jrdb.py --list
python lfe_on_drow.py export --dataset jrdb                 # the three JRDB files, into lfe_upstream/jrdb
python lfe_on_drow.py score <their npz> --dataset jrdb --split test
# their environment, once, from the repo root (a Python 3.9 interpreter is needed: their AdamW is Keras 2's):
#   git clone --depth 1 https://github.com/robotics-upo/2DLaserPeopleBenchmark library/takheliped/include/lfe_upstream
#   py -3.9 -m venv .venv-lfe && .venv-lfe/Scripts/python.exe -m pip install "tensorflow==2.15.1" "numpy<2" h5py scikit-learn matplotlib tqdm
# JRDB's knee-height slice (the knee-slice partition, extract_jrdb_knee.py first): phase 4's JRDB seed 0 on it with
# nothing else changed, calibrated and scored as phase 4 reads JRDB. About 4 h; launch detached.
python queue_jrdb_knee.py --list
# DR-SPAAM retrained on DROW: DROW3's recipe with DR-SPAAM's network and ten scans, stopped after any epoch whose
# projection passes 30 h (--time-budget-h, resumable), last weights scored on test windowed and streaming (--stream).
# About 17 h of training uncached at ~25 min an epoch, then ~45 min windowed and ~2 h 10 min streaming on the CPU.
python queue_drspaam_drow.py --list
# the two above in one detached chain, the knee slice first; DR-SPAAM's runs whatever the first returned
python queue_knee_then_drspaam.py
# DROW3 (T=1) on FROG as the FROG authors trained it: DR-SPAAM's DROW recipe with FROG's data and their 5 epochs, the
# last weights scored on FROG's test. No time cap, the memory guard only; about 8 h. Launch detached.
python queue_drow3_frog.py --list
# DR-SPAAM on JRDB's two 2D lasers on its own JRDB file: DROW3's JRDB recipe with the network, ten scans, batch 4 for 20
# epochs, the rate held to epoch 5, and a 17-beam window wrapped round the circle (train.py --drspaam-window 17
# --panoramic); scored on test streaming. No time cap, the memory guard only; about 22 h, then the score.
python queue_drspaam_jrdb.py --list
# Sixth-Sense's cells in one queue: the two queues below, every job as each declares them, under one guard and the hard
# stop -- 21 jobs, 34 h at their estimates. This is the one to launch, detached; the two below are its parts.
python queue_sixth_sense_cells.py --list
# DROW3 (T=1), DR-SPAAM and LFE on Sixth-Sense: each on its own DROW recipe above with only the data changed, trained on
# official's 64-ray camera crop (train.py --dataset sixth-sense --frog-mode official), the last weights read on test's
# full circle against OptiTrack with the stalled laser's rows unscored (evaluate.py --dataset sixth-sense-circle
# --frog-mode official-stall-unscored), DR-SPAAM windowed and streaming. LFE by its own scripts on the crop widened to
# 66 rays, its test scripts on the circle, as on DROW and JRDB below. Every job under the resource guard and the hard
# stop. Unmeasured until the first epochs: ~4 h and ~12 h of training, ~5 h of reading on the CPU, ~3.5 h for LFE.
python queue_sixth_sense_third_party.py --list
python lfe_on_drow.py export --dataset sixth-sense    # sixth-sense_train_val.h5 and _train.h5 at 66 rays, _test.h5 at 360
# The same three trained the way TAKHeLiPeD's memory is (the cells since 2026-12-19): DROW3 and DR-SPAAM on
# train.py --dataset sixth-sense-window -- the window's 64 beams cut from the circle, DR-SPAAM 45 more either side for
# its attention, outside the loss -- and LFE on the circle with its loss masked to the 66-ray window; read as above.
# 12 jobs, 27 h at their estimates, ~20 h at the crop queue's pace. Launch detached.
python queue_sixth_sense_window.py --list
python lfe_on_drow.py export --dataset sixth-sense-window   # every split at 360 rays, turned three rays onto LFE's sectors
python lfe_upstream.py <their script> --window 144 66 ...   # their training script with its loss inside rays 144..209
# Why two third-party cells read low, one control each, on the CPU, ~3 h behind the suite; launch detached. LFE retrained
# with every training ray outside the window blanked to no return, its Peaks read inside and outside the window beside
# the crop- and window-trained ones (`score` splits any test-circle score there); and the authors' own JRDB-trained DROW3
# and DR-SPAAM, written as this project's checkpoints and scored by the retrains' own commands.
python queue_third_party_gaps.py --list
python lfe_on_drow.py export --dataset sixth-sense-window-blanked   # the window layout, training rays outside it at 10 m
python released_jrdb_weights.py      # fetches their two "ann" checkpoints if missing; writes checkpoints_jrdb/released_*
# Why the cutout family leads on JRDB: DROW3's JRDB retrain by its authors' decoder on train and test, TAKHeLiPeD's final
# seed 0 (stage 2 on train and test, the whole detector on test), all at stride 1, cut by range at 1/1.5/3/5/10 m;
# ~2 h behind the suite, the cutout on the CPU; launch detached. One reading by hand:
python queue_cutout_family.py --list
python cutout_range_split.py --cutout ../checkpoints_jrdb/drow_t1_drspaam_jrdb.pth --dataset jrdb --split test --decoder authors --out <scratch>.json
# Sixth-Sense's own network on DROW, JRDB and FROG by their train.py: each dataset's official splits written in their
# HDF5 layout (into sixth_sense_upstream/hdf5/<dataset>), their script run as released but for its loader in this
# process, no TensorBoard log and no orientation term, its best weights scored on test at 0.5 m. ~9 h; launch detached.
python queue_sixth_sense_model.py --list
python sixth_sense_retrain.py export --dataset drow                       # drow_train.h5, drow_val.h5, drow_test.h5
python sixth_sense_retrain.py train --dataset drow                        # into checkpoints_sixth_sense/sixth_sense_model_drow
python sixth_sense_retrain.py score --dataset drow --out ../results/sixth_sense_model_drow_test.json
# its speed, as the released model's is timed: one row of the test written in their layout at a time (the speed session's)
python sixth_sense_retrain.py latency --dataset drow --device cpu --threads 4 --frames 2000 --out <scratch>.json
# Every third-party detector's speed on its own dataset's scans, on the CPU and on the GPU: batch 1, 4 threads, the test
# split's longest recording (2,000 scans, JRDB's 900), against each laser's period (FROG 25, DROW 78.7, JRDB 66.7,
# Sixth-Sense 100 ms). DROW, JRDB and Sixth-Sense time the networks trained on them; Sixth-Sense's round its full circle.
# DR-SPAAM is its released ten-scan network, windowed (`drspaam`) and streamed as published (`drspaam_stream`); torch
# runs on the GPU through ROCm in .venv. Outputs go to results/latency/latency_<dataset>_<device>_t<threads>.json, which
# appears only once the table is whole (rows written mid-run go to a .partial.json beside it, and a relaunch resumes).
python cpu_latency.py --dataset drow --device gpu [--detectors drow drspaam_stream] [--frames 20 --out <scratch>.json]
# LFE on DROW, JRDB and Sixth-Sense is their Keras models trained there as ONNX graphs, with their sigmoid transforms
# inside as in their released FROG graphs; checked against Keras on 64 of the dataset's test scans and not written if
# they differ by more than 1e-4. Run once per dataset after its LFE queue, under their environment, with tf2onnx added:
# .venv-lfe/Scripts/python.exe -m pip install tf2onnx onnxruntime
../.venv-lfe/Scripts/python.exe lfe_to_onnx.py                          # DROW
../.venv-lfe/Scripts/python.exe lfe_to_onnx.py --dataset jrdb
../.venv-lfe/Scripts/python.exe lfe_to_onnx.py --dataset sixth-sense    # the circle's 360 rays
# LFE on the GPU runs on onnxruntime's DirectML provider, which .venv's onnxruntime lacks and cannot share a venv with.
# Its own venv, once, from the repo root (numpy pinned to the library's 1.x; torch on the CPU, for the imports):
#   py -3.12 -m venv .venv-ort-dml && .venv-ort-dml/Scripts/python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
#   .venv-ort-dml/Scripts/python.exe -m pip install numpy==1.26.4 scipy h5py tqdm scikit-learn opencv-python onnxruntime-directml pyyaml==6.0.3
# (pyyaml for Sixth-Sense's released model, which the speed session times on the stock wheel; added 2026-12-15)
../.venv-ort-dml/Scripts/python.exe cpu_latency.py --dataset drow --device gpu --detectors lfe_peaks lfe_ppn
# all of it as one detached queue on an idle host: the CPU's published forms, the GPU, Sixth-Sense's model on the GPU,
# then windowed DR-SPAAM on the CPU last. About 4-5 h; launch detached.
python queue_third_party_speed.py --list
# The comparison table's one matched speed session, by hand from a terminal on an idle host at the end of phase 5 --
# never from a queue (interpreting-evaluation.md, "The comparison table's speeds"). Every run in the table: every seed's
# memory on every row and sub-row and every third-party cell, CPU under .venv-ort-dml, GPU under .venv (LFE on DirectML).
# The smoke first; the session resumes where it stopped, a run whose file exists not run again. About 5-6 h.
python speed_session.py --list
python speed_session.py --smoke
python speed_session.py
python speed_session.py --report                                  # the cells -> results/speed_session/cells.json

# the published schedule on DROW's stage 2 (40 epochs on a fixed decay, last weights), two seeds; then the levers
# that need no code, two seeds each (DROW's person radius, LFE's input, DROW's three radii on the multi-class head)
python queue_drow_schedule.py --list
python queue_drow_levers.py --list
# drastic capacity: our stage 2 at 15x and 58x fewer parameters and an LFE-shaped proxy, each with its train/test ratio
python queue_drow_capacity.py --list
# DROW's person radius, 0.35 m against 0.6 m, seeds 2-4 of both, so each has five
python queue_drow_radius_seeds.py --list

# Score a finished run a second time against a restricted label set, without retraining or replaying twice.
# Prints and stores both readings: labels truncated alone, and labels with the far detections dropped too.
python train_takheliped.py score --dataset drow --stage2 <averaged> --memory <step3a best> \
    --eval-max-range-m 10 --test-strides 1 5 --out ../results/drow_within_10m.json
# Stage 3 on out-of-fold candidates: stage 2 on each half of the training recordings, then stage 3 on each
# recording's candidates from the fold that never saw it, tested on one of the fold networks (never the full one).
python train_takheliped.py step2 --dataset jrdb ... --fold 0 --folds 2 --out-dir ../checkpoints_three_horizon/<run>_fold0_s0
python train_takheliped.py step3a --dataset jrdb --stage2 <fold0 best> --fold-stage2 <fold0 best> <fold1 best> ...
#   --fold-by recording|day draws folds over FROG's physical recordings or DROW's file dates, whole groups balanced by
#   annotated frames; --hold-out trains each network on every fold but its own; step3a --no-candidate-features drops the
#   decoder features, so the full stage 2 can serve at test. The approved runs: python queue_out_of_fold.py --list
# Everything before phase 3 that needs no new code (decided 2026-11-19): python queue_pre_phase3.py --list
# The same memory scored as if the robot never moved (every pose zeroed): what its odometry is worth to it.
python train_takheliped.py score --dataset jrdb --stage2 <best> --memory <step3a best> --test-strides 1 --no-odometry \
    --out ../results/odometry_rescore_<run>_no_odometry.json
# The same memory scored on odometry that drifts (`perturb_poses`), slot_experiments.py odometry's sweep on any dataset:
python train_takheliped.py score --dataset jrdb --stage2 <best> --memory <step3a best> --test-strides 1 --eval-drift-m-per-s 0.05 --eval-heading-deg-per-s 0.5 --out ../results/<name>.json
# DROW's and JRDB's adopted memories retrained on drifting odometry, then both swept at 0-0.1 m/s: python queue_drift.py --list
#   (its sweep ran under the elapsed-time perturbation; the rate-true re-read of every drift reading: python queue_drift_rate.py --list)
# The person's merge radius widened near the robot, chosen on val after the per-class radius, read on test band by band:
python merge_radius_sweep.py --stage2 <best> --dataset jrdb --radii 0.5 --cross 0 --near-m 1 1.5 2 --near-radii 0.6 0.8 1 1.2 \
    --range-edges 1 1.5 3 5 10 --stamp <fold0 best> <fold1 best> --out ../results/<name>.json
#   (--apply 0.5 --apply-near 1.5 0.8 stamps a chosen near merge without sweeping; the sweeps, then the end-to-end reads
#    where val moved: python queue_near_merge.py --list, then python queue_near_merge_e2e.py --list)
# A rejected idea's reopen condition, read from one dataset's test candidates (floor coverage, people just past the match
# radius, close pairs, the robot's stationary time); the memory's slot coverage and recovery now take --dataset too:
python reopen_audit.py --dataset jrdb --stage2 <best> --out ../results/reopen_audit_jrdb.json
python memory_diagnosis.py --slot-rules --slots 64 --dataset jrdb --stage2 <best> --out ../results/slot_rules_jrdb.json
#   (all of them, and each whole detector's errors by cause at 1, 3 and 10 m: python queue_reopen_audit.py --list)
# Sixth-Sense's head-camera tracker against OptiTrack inside the camera window, and online adaptation on its labels:
python sixth_sense_camera.py --out ../results/sixth_sense_camera_agreement.json
python place_adaptation.py --memory <step3a best> --dataset sixth-sense-circle --stage2 <step2 best.circular> --adapt memory --labels camera --out <json>
#   (--labels oracle-window is the bound; the agreement, the scan checker and six arms: python queue_sixth_sense_camera.py --list)
python scan_anomalies.py --dataset sixth-sense      # the fused scan, the one dataset the checker had not read
# Any detector band by band of range (AP, and misses / duplicates / detections on no one at its peak F1), with or without --memory:
python train_takheliped.py score --dataset drow --frog-mode official-densified --stage2 <val_chosen> --test-strides 1 --eval-range-edges 1 1.5 3 5 10 --out ../results/<name>.json
# A train.py cutout read the same way on any dataset:
python cutout_range_split.py --cutout ../checkpoints_drow/drow_t1_drspaam_recipe.pth --dataset drow --edges 1 1.5 3 5 10 --out ../results/<name>.json
# The near range on every dataset, then the wide-median and near-oversampling stage-2 arms: python queue_near_range.py --list

# the whole DROW chain, with the two stage-2 arms that make its number readable
python queue_drow.py --list
python queue_drow.py

# the seed-and-sigmoid queue: the item-88 re-run, a second seed on the headline and on the sigmoid arm,
# then one capped stage 3 off the fixed arm (~5.5 h, of which 70 min is the candidate cache)
python queue_drow_seeds.py --list
python queue_drow_seeds.py

# the head queue: the FROG regression first, then DROW's classes as classes (softmax and sigmoid), the range
# span from both sides, the metric gather and the kernel arc -- and one stage 3 off the softmax arm (~9 h)
python queue_drow_heads.py --list
python queue_drow_heads.py

# a multi-class stage 2 on DROW: three columns plus the shared vote, scored on the person class as always
python train_takheliped.py step2 --dataset drow --max-range-m 29.99 --head multiclass --class-norm softmax \
    --checkpoint-every 0.25 --no-aggregator --label-sigma-m 0.3 --seed 0 --out-dir ../checkpoints_three_horizon/<name>

# the handling queue: the 10 m column, the ignore-region arm, and the FROG 0.5 deg chain beside them
python queue_drow_handling.py --list
python queue_drow_handling.py

# the resolution-cost queue: the CPU timing the resolution answer was missing, the three re-ranks, and DROW's
# first chunk length that spans a second annotation burst. The timing jobs run first because the protocol is an
# idle host, so nothing touching the GPU may precede them.
python queue_resolution_cost.py --list
python queue_resolution_cost.py

# the CPU sweep, told which sensor it is timing -- without --beam-stride it feeds a 360-beam network 720 beams
python tracking_baselines.py latency --device cpu --threads 4 --frames 2000 --beam-stride 2     --stage2 <0.5 deg averaged> --memory <0.5 deg step3a best> --out ../results/latency_resolution_half
```

Every run prints its dataset's parameter table before it loads anything, and stores `dataset` and
`beam_stride` in each checkpoint. A run whose range limit cannot represent some of its labels says so, with
the count and the furthest one -- which is the only warning that a forgotten `--max-range-m` on DROW is
training against 8% of its labels blind.

`evaluate.py --dataset drow` honours `--split` as of 2026-11-05; before that it always loaded the test set.
