"""What `utils/queue_adaptation.py` runs: first the check on JRDB -- the annotation-reading label arms and slower steps --
then seven arms on each of four datasets' frozen seed-0 detectors -- the frozen one through the same live path, and three
adapting parts on two label arms -- with the place-unseen datasets first and Sixth-Sense, whose detector trains the same
night, last."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_adaptation as q  # noqa: E402


def _flag(job, name):
    return job.cli[job.cli.index(name) + 1]


SCREEN = [j for j in q.JOBS if "--optimizer" not in j.cli]


class TestTheCheck:
    """The check runs first, on JRDB: the oracle and the cleaned static labels, and slower steps than the screen's."""

    def test_twelve_check_arms_on_jrdb_run_before_the_screen(self):
        checks = q.JOBS[:12]
        assert all("--optimizer" in j.cli and j.name.startswith("adapt_jrdb_") for j in checks)
        assert all("--optimizer" not in j.cli for j in q.JOBS[12:])
        assert len({j.name for j in q.JOBS}) == len(q.JOBS) == 40

    def test_the_check_reads_the_annotation_and_slows_the_step(self):
        checks = q.JOBS[:12]
        assert {_flag(j, "--labels") for j in checks} == {"oracle", "static-clean", "static"}
        assert {_flag(j, "--optimizer") for j in checks} == {"adam", "sgd"}
        static_adam = [j for j in checks if _flag(j, "--labels") == "static" and _flag(j, "--optimizer") == "adam"]
        assert all(float(_flag(j, "--lr")) < 1e-4 or float(_flag(j, "--anchor")) > 0 for j in static_adam)

    def test_a_check_s_name_carries_its_step(self):
        assert q.check("jrdb", "stage2", "static", "sgd", 1e-2, 0.0).name == "adapt_jrdb_stage2_static_sgd0.01_s0"
        assert q.check("jrdb", "stage2", "static", "adam", 1e-4, 1.0).name == "adapt_jrdb_stage2_static_adam0.0001_anchor1_s0"


class TestTheArms:
    def test_seven_arms_on_each_of_four_datasets(self):
        assert len(SCREEN) == 28 and len({j.name for j in SCREEN}) == 28
        for dataset in ("jrdb", "drow", "frog", "sixth-sense"):
            arms = {(_flag(j, "--adapt"), _flag(j, "--labels")) for j in SCREEN if j.name.startswith(f"adapt_{dataset}_")}
            assert arms == {("none", "static")} | {(a, l) for a in ("stage2", "memory", "both") for l in ("static", "static+tracks")}

    def test_every_arm_of_a_dataset_reads_the_same_frozen_detector(self):
        for dataset, memory in q.DETECTORS.items():
            assert {_flag(j, "--memory") for j in q.JOBS if j.name.startswith(f"adapt_{dataset}_")} == {str(memory)}

    def test_the_screen_s_arms_keep_their_names_so_finished_results_stay_skipped(self):
        assert SCREEN[0].name == "adapt_jrdb_none_static_s0" and SCREEN[2].name == "adapt_jrdb_stage2_static_tracks_s0"

    def test_sixth_sense_comes_last(self):
        assert all(j.name.startswith("adapt_sixth-sense_") for j in q.JOBS[-7:])
