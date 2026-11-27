"""What `utils/queue_near_range.py` runs: the band readings of every dataset, then one-change stage-2 arms.

The arms are read against their controls band by band, so an arm whose command differed from its control in anything but
its own flags and its directory would put a second change inside the reading.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_near_range as q  # noqa: E402
from queue_combined_drow import LEVERS, NAME as DROW_NAME  # noqa: E402
from queue_pre_phase3 import drow_stage2  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

PATHS = {"out_dir", "stage2", "fold_stage2", "memory", "out"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k not in PATHS and a[k] != b.get(k)}


def runs(prefix):
    return [j for j in q.ARMS if j.name.startswith(prefix) and j.cli[1] == "step2"]


class TestTheArms:
    def test_drow_s_differ_from_its_adopted_stage_2_in_the_windows_alone(self):
        control = drow_stage2(DROW_NAME, *LEVERS)
        found = {differences(j, control)["extra_median_deg"].__repr__() for j in runs("drow")}
        assert found == {"[33.0]", "[33.0, 66.0, 132.0]"}
        assert all(set(differences(j, control)) == {"extra_median_deg"} for j in runs("drow"))

    def test_jrdb_s_differ_from_its_circular_stage_2_in_their_one_change(self):
        changes = sorted(tuple(sorted(differences(j, q.JRDB_CONTROL).items())) for j in runs("jrdb"))
        assert changes == sorted([(("extra_median_deg", [33.0]),), (("extra_median_deg", [33.0, 66.0, 132.0]),),
                                  (("near_oversample", 4.0),)])
        assert all(parsed(j.cli)["circular"] for j in runs("jrdb"))

    def test_each_arm_writes_its_own_directory(self):
        for job in [*runs("drow"), *runs("jrdb")]:
            out = parsed(job.cli)["out_dir"]
            assert out.name == job.name and job.outputs == (out / "step2_results.json",)


class TestTheReadings:
    def test_every_score_reads_by_band_on_every_annotated_frame_but_frog_s(self):
        scores = [j for j in q.JOBS if j.cli[0] == "train_takheliped.py" and j.cli[1] == "score"]
        assert len(scores) == 10 + 5
        for job in scores:
            args = parsed(job.cli)
            assert args["eval_range_edges"] == [1.0, 1.5, 3.0, 5.0, 10.0]
            assert args["test_strides"] == ([5] if job.name == "near_range_frog_whole" else [1])
            assert args["out"] == job.outputs[0]

    def test_an_arm_s_reading_waits_for_its_weights(self):
        for job in q.ARMS:
            if job.cli[1] == "score":
                stage2 = parsed(job.cli)["stage2"]
                assert job.needs and stage2.parent.name in job.needs[0]

    def test_the_cutouts_read_the_same_bands(self):
        cutouts = [j for j in q.JOBS if j.cli[0] == "cutout_range_split.py"]
        assert {j.name for j in cutouts} == {"near_range_cutout_drow", "near_range_cutout_jrdb"}
        for job in cutouts:
            assert list(job.cli[job.cli.index("--edges") + 1:job.cli.index("--out")]) == ["1", "1.5", "3", "5", "10"]


def test_the_names_are_unique_and_the_queue_is_the_diagnosis_then_the_arms():
    assert q.JOBS == [*q.DIAGNOSIS, *q.ARMS]
    assert len({j.name for j in q.JOBS}) == len(q.JOBS)
