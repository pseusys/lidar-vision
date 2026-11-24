"""What `utils/queue_slots64.py` runs: FROG's and JRDB's best memories at 64 slots, everything else as it was.

DROW's memory costs no accuracy at K = 64 and its memory phase runs 29% cheaper on the CPU; the two denser datasets
decide whether 64 can be the default. Each job must be its dataset's best run with `--slots 64` and nothing else.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_pre_phase3 as pre  # noqa: E402
import queue_slots64 as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir",)


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in IGNORED and a[k] != b.get(k)}


def test_jrdb_s_best_memory_at_64_slots():
    reference = next(j for j in pre.JOBS if j.name == "jrdb_field_k5_enclose_oof_nofeat_long_stage3_s0")
    assert differences(q.JRDB, reference) == {"slots": 64}


def test_frog_s_best_memory_at_64_slots():
    reference = next(j for j in pre.JOBS if j.name == "frog_freeze_rec_oof_nofeat_stage3_s0")
    assert differences(q.FROG, reference) == {"slots": 64}


def test_each_writes_its_own_run_and_jrdb_s_short_one_goes_first():
    assert [j.name for j in q.JOBS] == ["jrdb_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0", "frog_freeze_rec_oof_nofeat_slots64_stage3_s0"]
    for job in q.JOBS:
        assert parsed(job.cli)["out_dir"].name == job.name and job.outputs == (parsed(job.cli)["out_dir"] / "step3a_results.json",)
