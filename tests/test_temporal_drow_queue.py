"""What `utils/queue_temporal_drow.py` runs: DROW's combined recipe with stage 2's temporal convolution, end to end in fold.

Each job must be the combined recipe's in-fold arm with `--temporal-span-s 2.5` and nothing else, so the reading is the
convolution's alone, against that arm's 75.06%.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as combined  # noqa: E402
import queue_position_norm_k5 as k5  # noqa: E402
import queue_temporal_drow as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir", "stage2")


def job(name, jobs):
    return next(j for j in jobs if j.name == name)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)}


def test_the_stage_2_is_the_combined_recipe_with_time():
    assert differences(q.JOBS[0], job(combined.COMBINED.name, combined.JOBS)) == {"temporal_span_s": 2.5}


def test_its_average_is_chosen_on_the_densified_partition():
    assert q.JOBS[1].cli == ("average_checkpoints.py", str(q.STAGE2), "--dataset", "drow", "--frog-mode", "official-densified", "--val-chosen")


def test_the_stage_3_is_the_combined_recipe_s_in_fold_arm_on_the_temporal_stage_2():
    arm = q.JOBS[2]
    assert differences(arm, job(combined.IN_FOLD, combined.JOBS)) == {}
    stage2 = parsed(arm.cli)["stage2"]
    assert (stage2.parent.name, stage2.name) == (q.STAGE2.name, k5.VAL_CHOSEN)
    assert arm.needs == (f"{q.STAGE2.name}_val_chosen",)
