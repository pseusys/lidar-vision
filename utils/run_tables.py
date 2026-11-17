"""Where the readings' and the queues' runs live on disk, and the averaging files they read and write.

Paths and seeds only, and deliberately nothing that imports torch: a queue launcher imports these names and then
sits idle for the whole chain, and importing them through `drow_locality_property.py` held about 3.2 GB of commit
beside every training run (`memory/gotchas.md`). `drow_locality_property.py` reads the same tables from here.
"""

from pathlib import Path

_HERE = Path(__file__).parent
CHECKPOINTS = _HERE.parent / "checkpoints_three_horizon"
BEST_CHECKPOINT = "step2_calibration.best.pth"

#: The averaging files `average_checkpoints.py` writes beside a stage-2 run: the recipe's average and its ranking, the
#: ranking alone, and `--val-chosen`'s pick, which never overwrites the recipe's files that trained stage-3 runs name.
#: A `--rank-only` pass has its own file because `averaging.json` is the record of what a run's window **was** chosen
#: on -- for the three runs ranked on the wrong val split, the evidence that found the defect -- so a re-ranking pass
#: must not overwrite the thing it is being compared against.
AVERAGED_NAME = "step2_calibration.averaged.pth"
RANKING_NAME = "averaging.json"
RANK_ONLY_NAME = "averaging.rank_only.json"
VAL_CHOSEN_NAME = "step2_calibration.val_chosen.pth"
VAL_CHOSEN_RANKING_NAME = "averaging.val_chosen.json"

#: The headline stage 2's two seeds, and DROW3 retrained here on DR-SPAAM's recipe, on official DROW and on
#: `geometry-balanced`.
OURS = {"ours_s0": CHECKPOINTS / "drow_stage2_s0" / BEST_CHECKPOINT, "ours_s1": CHECKPOINTS / "drow_headline_s1" / BEST_CHECKPOINT}
CUTOUT = _HERE.parent / "checkpoints_drow" / "drow_t1_drspaam_recipe.pth"
CUTOUT_BALANCED = _HERE.parent / "checkpoints_drow" / "drow_t1_drspaam_recipe_geometry_balanced.pth"
#: Our FROG stage 2 whose train and test AP (93.66% / 80.89%) the train-against-test reading measured.
OURS_FROG = CHECKPOINTS / "a69_no_aggregator_s0" / BEST_CHECKPOINT


def _runs(names, seeds):
    return {name: [CHECKPOINTS / f"{name}_s{seed}" / BEST_CHECKPOINT for seed in seeds] for name in names}


#: The `residual` reading's runs (`queue_drow_residual.py`), each with the partition it trained on.
RESIDUAL_SEEDS = (0, 1)
RESIDUAL_RUNS = {name: (mode, [CHECKPOINTS / f"{name}_s{seed}" / BEST_CHECKPOINT for seed in RESIDUAL_SEEDS])
                 for name, mode in (("drow_default_radii", "official"), ("drow_context_dropout", "official"),
                                    ("drow_places_50", "official-places-50"), ("drow_places_25", "official-places-25"))}
#: The `norm` reading (`queue_drow_norm.py`): the per-beam norm against the scan-wide one.
NORM_SEEDS = (0, 1)
NORM_RUNS = _runs(("drow_default_radii", "drow_position_norm", "frog_scan_norm", "frog_position_norm"), NORM_SEEDS)
#: The `field` reading (`queue_drow_field.py`): the per-beam norm at receptive fields of 180 / 104 / 58 beams beside
#: the headline shape's 256.
FIELD_RUNS = _runs(("drow_position_norm", "drow_field_k5", "drow_field_k3", "drow_field_k3_small"), NORM_SEEDS)
#: The `parts` reading: the headline, the per-beam norm and its three smaller fields.
PARTS_RUNS = {"drow_default_radii": NORM_RUNS["drow_default_radii"], **FIELD_RUNS}
#: The `frog-field` reading (`queue_frog_field.py`): both norms on FROG, and the per-beam norm at two fields.
FROG_FIELD_RUNS = _runs(("frog_scan_norm", "frog_position_norm", "frog_field_k5", "frog_field_k3"), NORM_SEEDS)
#: The `followups` reading (`queue_position_norm_k5.py`): the per-beam norm at kernel 5 with the multi-class heads on
#: official DROW and on `geometry-balanced`, beside the binary head and the old stage 2 on the partition.
FOLLOWUP_RUNS = _runs(("drow_field_k5", "drow_multiclass_k5", "drow_geometry_balanced", "drow_balanced_k5",
                       "drow_multiclass_k5_long", "drow_softmax_k5"), NORM_SEEDS)
#: The `freeze` reading's stage-3 runs on FROG: the frozen detector's three seeds, and the same pipeline on the
#: per-beam norm at kernel 5, on the recipe's averages and on `--val-chosen` ones.
FREEZE_SEEDS = (0, 1, 2)
FREEZE_RUNS = {"frozen": [CHECKPOINTS / f"a71_freeze_s{s}" for s in FREEZE_SEEDS],
               "per_beam_norm_k5": [CHECKPOINTS / f"frog_k5_freeze_s{s}" for s in FREEZE_SEEDS],
               "per_beam_norm_k5_val_chosen": [CHECKPOINTS / f"frog_k5_val_chosen_freeze_s{s}" for s in FREEZE_SEEDS]}
#: The `drow-stage3` reading: stage 3 on DROW, each on its stage 2's `--val-chosen` checkpoint, keyed by the stage-2 run.
DROW_STAGE3_SOURCES = {"scan_norm": "drow_default_radii", "per_beam_norm_k5": "drow_field_k5",
                       "per_beam_norm_k5_softmax": "drow_softmax_k5"}
DROW_STAGE3_RUNS = {name: [CHECKPOINTS / f"{source}_stage3_s{s}" for s in NORM_SEEDS] for name, source in DROW_STAGE3_SOURCES.items()}
#: The `heads` reading: the per-beam stage 2's two heads, five seeds on official DROW and two on `geometry-balanced`.
HEAD_SEEDS = (0, 1, 2, 3, 4)
HEAD_RUNS = _runs(("drow_field_k5", "drow_softmax_k5"), HEAD_SEEDS)
BALANCED_HEAD_RUNS = _runs(("drow_balanced_k5", "drow_balanced_softmax_k5"), NORM_SEEDS)
#: The `averaging` reading's stage 2s, as run directories since averaging reads their periodic checkpoints: on FROG the
#: frozen detector's three and the per-beam norm at kernel 5, on DROW the per-beam norm against the old one.
AVERAGING_RUNS = {"frog": {"frozen": [CHECKPOINTS / n for n in ("a71_soft_label_s0", "a72_soft_s1", "a72_soft_s2")],
                           "per_beam_norm_k5": [CHECKPOINTS / f"frog_field_k5_s{s}" for s in FREEZE_SEEDS]},
                  "drow": {"old_norm": [CHECKPOINTS / f"drow_default_radii_s{s}" for s in NORM_SEEDS],
                           "per_beam_norm_k5": [CHECKPOINTS / f"drow_field_k5_s{s}" for s in NORM_SEEDS]}}
#: The `partitions` reading's stage-2 runs (`queue_drow_partitions.py`), one directory per geometry partition and seed.
PARTITION_SEEDS = (0, 1)
PARTITION_RUNS = {mode: [CHECKPOINTS / f"drow_{mode.replace('-', '_')}_s{seed}" / BEST_CHECKPOINT for seed in PARTITION_SEEDS]
                  for mode in ("geometry-balanced", "geometry-shifted")}
#: The `arms` reading (`queue_drow_locality_arms.py`): the scan-normalised range and the local level, beside the
#: headline at the same two seeds.
ARM_SEEDS = (0, 1)
ARM_RUNS = _runs(("drow_default_radii", "drow_scan_norm", "drow_local_level"), ARM_SEEDS)
