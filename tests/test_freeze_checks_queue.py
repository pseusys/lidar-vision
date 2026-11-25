"""What `utils/queue_freeze_checks.py` runs: the two checks before freezing, each its reference plus one change.

JRDB's is its 64-slot memory (77.32%) on stage-2 copies stamped with the merge radius JRDB's val chose; DROW's is the
full configuration (75.48%) with `--inclusive`, on copies stamped with DROW's per-class radii, whose person rows are
the unstamped ones. Nothing else may differ, or the comparison measures two changes at once.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drow_full_recipe as full  # noqa: E402
import queue_freeze_checks as q  # noqa: E402
import queue_slots64 as slots64  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir",)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k for k in a if k not in IGNORED and a[k] != b.get(k)}


def job(name):
    return next(j for j in q.JOBS if j.name == name)


def test_jrdb_is_its_64_slot_memory_on_copies_stamped_with_its_val_radius():
    arm = job(q.JRDB_CHECK)
    assert differences(arm, slots64.JRDB) == {"stage2", "fold_stage2"}
    args = parsed(arm.cli)
    assert all(p.name.endswith(f".{q.JRDB_MERGE}.pth") for p in [args["stage2"], *args["fold_stage2"]])


def test_drow_is_the_full_configuration_made_inclusive_on_copies_stamped_with_its_class_radii():
    arm = job(q.DROW_CHECK)
    assert differences(arm, full.JOBS[0]) == {"stage2", "fold_stage2", "inclusive"}
    args = parsed(arm.cli)
    assert args["inclusive"] is True and args["candidate_features"] is False
    assert all(p.name.endswith(f".{q.DROW_MERGE}.pth") for p in [args["stage2"], *args["fold_stage2"]])


def test_each_writes_its_own_directory_and_needs_nothing_queued():
    assert all(parsed(j.cli)["out_dir"].name == j.name and j.needs == () for j in q.JOBS)
