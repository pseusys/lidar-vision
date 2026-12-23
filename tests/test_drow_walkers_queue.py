"""The walker per range band on every DROW stage 2 phase 4 trained (decided 2026-12-07): its five `official` seeds and
the two repartitions' seed 0, each read by `class_confusion.py` on its own partition with the per-class AP's decode,
the training split read too, so the readings say whether stage 2 fits walkers past 2 m at all."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drow_walkers as q  # noqa: E402
from class_confusion import build_parser  # noqa: E402


def parsed(job):
    assert job.cli[0] == "class_confusion.py"
    return build_parser().parse_args(list(job.cli[1:]))


def test_every_phase_4_drow_stage_2():
    runs = {Path(str(parsed(j).stage2)).parent.name for j in q.JOBS}
    assert runs == {*(f"drow_softmax_k5_transplant_roll30_densified_s{k}" for k in range(5)),
                    "drow_softmax_k5_transplant_roll30_densified_bal_s0", "drow_softmax_k5_transplant_roll30_densified_gb_s0"}
    assert all(Path(str(parsed(j).stage2)).name == "step2_calibration.val_chosen.pth" for j in q.JOBS)


def test_each_is_read_on_its_own_annotated_partition_with_the_training_split():
    for job in q.JOBS:
        args, run = parsed(job), Path(str(parsed(job).stage2)).parent.name
        expected = "balanced" if "_bal_" in run else "geometry-balanced" if "_gb_" in run else "official"
        assert args.frog_mode == expected and args.train and args.dataset == "drow"


def test_the_per_class_ap_decode_and_the_band_cuts():
    for job in q.JOBS:
        args = parsed(job)
        assert args.decode == [0.5, 1.0, 1.2] and args.within_m == [2.0, 4.0, 7.0]


def test_its_files_are_its_own():
    outs = [out for j in q.JOBS for out in j.outputs]
    assert len(outs) == len(set(outs)) == len(q.JOBS)
    assert all(out.name.startswith("walker_range_") and out.suffix == ".json" for out in outs)
    assert all(str(out) == str(parsed(j).out) for j in q.JOBS for out in j.outputs)
