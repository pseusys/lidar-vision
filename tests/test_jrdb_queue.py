"""What the JRDB queue runs, pinned: the owner's 2026-11-14 decisions are flags, and a flag left to its default
silently changes what the number means -- the dataset defaults to `frog` and the range limit to FROG's 10 m."""
import sys
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_jrdb  # noqa: E402
import train_takheliped as tak  # noqa: E402


def flags(name):
    job = next(j for j in queue_jrdb.JOBS if j.name == name)
    return job, list(job.cli)


@pytest.mark.parametrize("name", ["stage2", "stage3"])
def test_every_job_names_jrdb_and_parses_with_the_trainers_own_parser(name):
    cli = flags(name)[1]
    assert cli[cli.index("--dataset") + 1] == "jrdb"
    args = tak.build_parser().parse_args(cli[1:])
    assert args.dataset == "jrdb" and args.seed == 0


def test_stage_two_reads_to_the_drivers_25_m_with_jrdbs_label_radius():
    args = tak.build_parser().parse_args(flags("stage2")[1][1:])
    assert (args.max_range_m, args.label_radius, args.label_sigma_m, args.aggregator) == (25.0, [0.4], 0.3, False)


def test_stage_two_is_the_frozen_architecture_not_an_arm():
    """The norm, kernel and head arms wait until DROW is done (owner, 2026-11-14)."""
    args = tak.build_parser().parse_args(flags("stage2")[1][1:])
    assert (args.norm, args.head, args.block, args.dropout, args.channels) == ("scan", "binary", "convnext", 0.1, None)


def test_stage_three_is_the_frozen_memory_on_stage_twos_val_best_checkpoint():
    job, cli = flags("stage3")
    args = tak.build_parser().parse_args(cli[1:])
    assert job.needs == ("stage2",)
    assert Path(cli[cli.index("--stage2") + 1]).parts[-2:] == ("jrdb_stage2_s0", "step2_calibration.best.pth")
    assert {"--no-exchange", "--no-learned-match", "--no-coast"} <= set(cli)
    assert (args.chunk_s, args.slots, args.dim, args.heads, args.recurrence, args.room_frame) == ([10.0], 256, 64, 4, "mingru", True)
    assert "--max-range-m" not in cli, "a step2 flag: stage 3 reads the limit back from the checkpoint and rejects it"


def test_the_gate_is_the_test_suite():
    assert "pytest" in " ".join(queue_jrdb.GATE.cli)
