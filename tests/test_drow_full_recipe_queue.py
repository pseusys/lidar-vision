"""What `utils/queue_drow_full_recipe.py` runs: DROW's whole proposed configuration once, before phase 3.

It is the combined recipe's out-of-fold arm (75.09%) with the two choices made since -- 64 slots and a stage-3 training
floor of 45 epochs -- and nothing else, on the stage 2s already trained.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as combined  # noqa: E402
import queue_drow_full_recipe as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir",)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def test_the_out_of_fold_arm_with_64_slots_and_the_training_floor():
    reference = next(j for j in combined.JOBS if j.name == combined.OUT_OF_FOLD)
    a, b = parsed(q.JOBS[0].cli), parsed(reference.cli)
    assert {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)} == {"slots": 64, "min_epochs": 45.0}


def test_it_trains_on_the_stage_2s_on_disk_and_needs_nothing_else():
    assert len(q.JOBS) == 1 and q.JOBS[0].needs == ()
    assert parsed(q.JOBS[0].cli)["out_dir"].name == q.JOBS[0].name
