"""The range paste screened at one seed (owner, 2026-12-09): DROW's stage 2 on `official` and on `balanced`, each
phase 4's seed-0 command with `--paste 0.5` and nothing else changed, then val's checkpoint choice, then the walker
reading of the seed-0 stage 2 it is compared with -- the same tool, decode, cuts and training split."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as official  # noqa: E402
import queue_drow_balanced as balanced  # noqa: E402
import queue_drow_paste as q  # noqa: E402
import queue_drow_walkers as walkers  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

REFERENCES = {"official": official.STAGE2[0], "balanced": balanced.TRAINING[0]}


def _step2(job):
    assert job.cli[0] == "train_takheliped.py" and job.cli[1] == "step2"
    return vars(build_parser().parse_args(list(job.cli[1:])))


def _of(script):
    return [j for j in q.JOBS if j.cli[0] == script]


def test_each_stage_2_is_its_reference_with_the_paste_and_nothing_else():
    stage2 = _of("train_takheliped.py")
    assert len(stage2) == 2
    for partition, job in zip(q.PARTITIONS, stage2):
        mine, theirs = _step2(job), _step2(REFERENCES[partition])
        assert {k for k in mine if mine[k] != theirs[k]} == {"paste", "out_dir"}
        assert mine["paste"] == 0.5 and mine["seed"] == 0


def test_val_chooses_each_checkpoint_after_it_trains():
    for train, chosen in zip(_of("train_takheliped.py"), _of("average_checkpoints.py")):
        assert chosen.needs == (train.name,) and "--val-chosen" in chosen.cli
        assert Path(chosen.cli[1]) == Path(_step2(train)["out_dir"])


def test_each_is_read_as_its_seed_0_reference_was_after_val_chose():
    for partition, chosen, reading in zip(q.PARTITIONS, _of("average_checkpoints.py"), _of("class_confusion.py")):
        run = Path(chosen.cli[1]).name
        assert reading.needs == (chosen.name,)
        assert reading.cli == walkers.reading(run, partition).cli


def test_its_files_are_its_own():
    outputs = [out for j in q.JOBS for out in j.outputs]
    assert len(outputs) == len(set(outputs))
    taken = {out for j in [*walkers.JOBS, *official.JOBS, *balanced.JOBS] for out in j.outputs}
    assert not set(outputs) & taken
