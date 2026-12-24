# `utils/` — the scripts

Every script here is run from this directory: their relative paths (`../checkpoints`, `../results`) assume it.
Nearly every one's `--help` prints its docstring, and [`../memory/commands.md`](../memory/commands.md) has the flags actually used.
More than half of the files are `queue_*.py`, the declared job chains the experiments ran as; they are described last.

## Start here

| script | what it does |
| --- | --- |
| `train_takheliped.py` | trains and scores TAKHeLiPeD: `step2` trains stage 2, `step3a` the object memory on its candidates, `score` reads a trained pair on a split ([`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) section 7) |
| `evaluate.py` | scores the published detectors and the cutout detectors trained here on any dataset and split; `--upstream-grid` adds their authors' decoder and metric |
| `train.py` | trains the detectors of `DETECTOR_REGISTRY`, the cutout baselines DROW3 and DR-SPAAM among them |
| `render_video.py` | renders a dataset sequence and its detections to a video |
| `export_weights.py` | writes a trained pair as `safetensors` and a JSON config, loads it back with neither pickle nor dataset, and with `--restore` writes a release back as `.pth` checkpoints |
| `average_checkpoints.py`, `merge_radius_sweep.py`, `calibrate_rescore.py`, `stamp_circular.py` | steps of TAKHeLiPeD's recipe: stage 2's weight averaging and merge radius, the memory's score calibration, a stage 2 read round a full circle |

## Datasets: preparing them, and checking them against the real files

| script | what it does |
| --- | --- |
| `unpack_jrdb.py`, `extract_jrdb.py`, `extract_jrdb_knee.py` | JRDB from its downloaded archives into DROW's format: its two 2D lasers, and a knee-height slice of its 3D cloud |
| `generate_frog_odometry.py` | pseudo-odometry by scan matching, the fallback where a recording has no official odometry |
| `densify_bursts.py` | DROW's sparse annotation bursts densified by interpolating its own labels |
| `drow_geometry_partition.py`, `sixth_sense_partition.py` | the `geometry-balanced` partitions, chosen over scan geometry (DROW's by an integer program) |
| `check_balanced_partition.py`, `check_drow_scoring.py`, `check_upstream_convention.py`, `enclose_check.py`, `verify_oracle_prior.py` | dataset logic checked on real recorded frames, not only on synthetic tests |
| `scan_anomalies.py`, `dataset_properties.py`, `odometry_alignment.py`, `drow_label_geometry.py`, `sixth_sense_labels.py`, `sixth_sense_camera.py` | what a dataset's scans, odometry and labels actually contain, measured with no model |

## The comparison with the published detectors

| script | what it does |
| --- | --- |
| `speed_session.py`, `cpu_latency.py`, `_bench_manual.py` | every cell's speed in one matched session, scan in and detections out, on the CPU and the GPU |
| `upstream_scoring.py`, `released_jrdb_weights.py` | the authors' own decoder and metric; their JRDB networks as this project's checkpoints |
| `lfe_upstream.py`, `lfe_on_drow.py`, `lfe_to_onnx.py`, `lfe_window.py` | LFE trained and run by its authors' own code, in its own TensorFlow environment |
| `li2former_probe.py`, `diagnose_vote_head.py` | Li2Former's training measured before committing a run to it |
| `sixth_sense_baseline.py`, `sixth_sense_retrain.py` | Sixth-Sense's released network, scored both ways, and retrained by its authors' code on the other datasets |
| `tracking_baselines.py` | SORT, ByteTrack and CBMOT on the same candidates as the memory, and the latency sweep |
| `cutout_range_split.py` | a cutout detector's score band by band of range |

## Research analyses behind `docs/RESEARCH.md`

| script | what it does |
| --- | --- |
| `phantom_analysis.py`, `error_breakdown.py`, `empty_scene.py`, `nms_sweep.py` | the phantom finding: false positives on person-free frames, and what they are made of |
| `tracker_sweep.py`, `horizon_sweep.py`, `temporal_oracle.py`, `takheliped_oracle.py`, `drow_oracle.py` | what temporal association can buy, as measured sweeps and as oracle bounds |
| `motion_analysis.py`, `trajectory_predictability.py`, `persistence_map.py`, `persistence_jrdb.py`, `heading_ab.py` | how people and furniture behave over time, and the memory keyed by place that failed |
| `range_probe.py`, `repr_probe.py`, `stage2_probe.py`, `drow_locality_property.py`, `class_confusion.py` | where stage 2's errors lie: by range, by representation, by decoder, by class |
| `memory_diagnosis.py`, `memory_headroom.py`, `memory_ranking.py`, `measure_prior_share.py`, `score_memory.py`, `judge_arms.py`, `coarse_e2e.py`, `duration_curve.py` | the object memory: what it loses, what only it can do, and its design arms judged against a control |
| `slot_budget.py`, `slot_confirmation.py`, `slot_experiments.py` | the memory's slots: how many, and what creates and evicts one |
| `identity_replay.py`, `appearance_embedding.py`, `place_adaptation.py` | the identity layer, and two ideas tried and dropped |
| `jrdb_false_positives.py`, `jrdb_visibility.py`, `sixth_sense_flicker.py`, `sixth_sense_parts.py`, `sixth_sense_window.py`, `reopen_audit.py` | one dataset's gap read part by part, and the readings that decide whether a rejected idea reopens |

## Older lines of work, kept so their decisions stay reproducible

`ablation_zero_history.py`, `informational_capacity.py`, `finetune_on_drow.py` and `train_all.py` belong to the whole-scan architectures that preceded TAKHeLiPeD ([`../docs/RESEARCH.md`](../docs/RESEARCH.md) section 5.1).
Their accuracy numbers are retracted; `train_all.py`'s summary once labelled the any-class AUC as the person AUC, so read its output with [`../memory/interpreting-evaluation.md`](../memory/interpreting-evaluation.md).

## Long jobs: `run_queue.py` and the `queue_*.py` chains

`run_queue.py` runs a declared chain of jobs unattended, optionally under a guard on memory and disk, skipping any job whose outputs are already on disk ([`../memory/long-running-tasks.md`](../memory/long-running-tasks.md)); `run_tables.py` maps where each chain's runs live.
Each `queue_*.py` is one experiment's chain, kept as the record of how its numbers were produced, and named in the `CHANGELOG.md` entry that reports them.
The final numbers came from `queue_phase4.py`, the detector at several seeds on every dataset, and the comparison's from the `queue_third_party_*.py` chains.
