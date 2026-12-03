"""What `utils/queue_phase4.py` runs: the frozen recipe at its final seeds, each new seed its dataset's seed-0 run in
everything but the seed (and the paths that follow from it), then the readings the owner asked for.

The point of the tests is the comparison a mean over seeds rests on: a seed that differs from seed 0 in anything but
its seed would put a second change inside the spread the seeds are meant to measure.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as combined  # noqa: E402
import queue_drow_full_recipe as drow_reference  # noqa: E402
import queue_out_of_fold as out_of_fold  # noqa: E402
import queue_phase2 as phase2  # noqa: E402
import queue_phase4 as q  # noqa: E402
import queue_slots64 as slots64  # noqa: E402
from run_queue import ordered  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = ("out_dir",)
SEED_PATHS = {"seed", "stage2", "fold_stage2"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k for k in a if k not in IGNORED and a[k] != b.get(k)}


def job(name):
    return next(j for j in q.JOBS if j.name == name)


def stage3_jobs(prefix):
    return [j for j in q.JOBS if j.name.startswith(prefix) and j.name.endswith(tuple(f"stage3_s{s}" for s in range(5)))]


class TestTheSeeds:
    def test_three_frog_five_drow_three_jrdb_three_sixth_sense_with_jrdb_s_seed_0_retrained_for_circular_padding(self):
        assert q.SEEDS == {"frog": (1, 2), "drow": (1, 2, 3, 4), "jrdb": (0, 1, 2), "sixth-sense": (1, 2)}

    def test_every_frog_seed_is_seed_0s_memory_but_for_its_seed(self):
        reference = next(j for j in slots64.JOBS if j.name.startswith("frog"))
        for seed in q.SEEDS["frog"]:
            arm = job(q.frog_stage3_name(seed))
            assert differences(arm, reference) <= SEED_PATHS and parsed(arm.cli)["seed"] == seed

    def test_every_drow_seed_is_the_full_configuration_without_the_floor(self):
        for seed in q.SEEDS["drow"]:
            arm = job(q.drow_stage3_name(seed))
            assert differences(arm, drow_reference.JOBS[0]) <= SEED_PATHS | {"min_epochs", "inclusive"}
            assert parsed(arm.cli)["min_epochs"] == 5.0                     # the floor is dropped on DROW (owner)
            assert parsed(arm.cli)["inclusive"] is q.DROW_INCLUSIVE

    def test_every_jrdb_seed_is_seed_0s_memory_with_the_floor(self):
        for seed in q.SEEDS["jrdb"]:
            arm = job(q.jrdb_stage3_name(seed))
            assert differences(arm, slots64.JRDB) <= SEED_PATHS and parsed(arm.cli)["min_epochs"] == 45.0

    def test_every_stage2_and_fold_network_of_a_seed_is_seed_0s_but_for_its_seed(self):
        references = {f"{q.DROW_NAME}{part}_s0": j for part in ("", "_day0", "_day1") for j in combined.STAGE2 if j.name == f"{q.DROW_NAME}{part}_s0"}
        references.update({j.name: j for j in phase2.JOBS if j.name.startswith("jrdb_field_k5_enclose") and j.cli[1] == "step2"})
        references.update({j.name: j for j in out_of_fold.FROG_JOBS if j.cli[1:2] == ("step2",)})
        compared = 0
        for name0, reference in references.items():
            for seed in range(1, 5):
                mine = next((j for j in q.JOBS if j.name == name0[:-1] + str(seed)), None)
                if mine is not None:
                    assert differences(mine, reference) == {"seed"}, mine.name
                    compared += 1
        assert compared == 4 * 3 + 2 * 2                       # DROW: full + two folds; FROG: two folds

    def test_every_jrdb_stage2_and_fold_network_is_phase_2_s_seed_0_wrapped_round_the_circle(self):
        """Circular padding is adopted for full-circle scans (owner, 2026-11-26), so every JRDB network carries it,
        seed 0 included, and differs from the runs on file in that flag and its seed alone."""
        references = {j.name: j for j in phase2.JOBS if j.name.startswith("jrdb_field_k5_enclose") and j.cli[1] == "step2"}
        compared = 0
        for seed in q.SEEDS["jrdb"]:
            for part in ("", "_fold0", "_fold1"):
                mine = job(f"jrdb_field_k5_enclose_circular{part}_s{seed}")
                theirs = references[f"jrdb_field_k5_enclose{part}_s0"]
                assert differences(mine, theirs) == ({"circular"} if seed == 0 else {"circular", "seed"}), mine.name
                compared += 1
        assert compared == 3 * 3

    def test_jrdb_s_seed_0_stage2_is_the_circular_screen_s_run_so_it_is_not_trained_twice(self):
        import queue_stage2_screens as screens
        mine, screen = job("jrdb_field_k5_enclose_circular_s0"), next(j for j in screens.JOBS if j.name == "jrdb_field_k5_enclose_circular_s0")
        assert mine.outputs == screen.outputs and differences(mine, screen) == set()

    def test_the_readings_take_jrdb_s_seed_0_from_the_new_runs(self):
        names = [name for name, _, flags in q.FINALS if flags == q.JRDB]
        assert sorted(names) == sorted(q.jrdb_stage3_name(s) for s in (0, 1, 2))
        assert all("circular" in name for name in names)


class TestTheStampedDecode:
    def test_seeds_are_stamped_with_seed_0s_settings_exactly_when_the_recipe_has_them(self):
        stamps = [j for j in q.JOBS if j.cli[0] == "merge_radius_sweep.py" and "--apply" in j.cli]
        expected = len(q.SEEDS["jrdb"]) * bool(q.JRDB_DECODE) + len(q.SEEDS["drow"]) * bool(q.DROW_INCLUSIVE)
        assert len(stamps) == expected and all("--apply" in j.cli for j in stamps)


class TestTheSecondPartitions:
    def test_frog_balanced_and_drow_geometry_balanced_at_one_seed(self):
        a = parsed(job(q.BALANCED_FROG).cli)
        b = parsed(job(q.BALANCED_DROW).cli)
        assert (a["frog_mode"], a["seed"], a["slots"], a["candidate_features"]) == ("balanced", 0, 64, False)
        assert (b["frog_mode"], b["seed"], b["slots"], b["candidate_features"]) == ("geometry-balanced-densified", 0, 64, False)

    def test_drow_geometry_balanced_carries_the_official_recipe_densified_bursts_included(self):
        for name in (f"{q.DROW_NAME}_gb_s0", f"{q.DROW_NAME}_gb_day0_s0", f"{q.DROW_NAME}_gb_day1_s0"):
            mine, theirs = parsed(job(name).cli), parsed(next(j for j in combined.STAGE2 if j.name == name.replace("_gb", "")).cli)
            assert {k for k in mine if k not in IGNORED and mine[k] != theirs[k]} == {"frog_mode"}
            assert mine["frog_mode"] == "geometry-balanced-densified"


class TestTheReadings:
    MEMORIES = 3 + 5 + 3 + 2                      # every seed, and the two second partitions read alike

    def test_every_trained_memory_is_calibrated_on_val(self):
        calibrations = {j.name for j in q.JOBS if j.cli[0] == "calibrate_rescore.py"}
        assert len(calibrations) == self.MEMORIES + 3 and all("--split" not in job(n).cli for n in calibrations)

    def test_frog_counts_phantoms_on_every_memory_both_partitions(self):
        counted = [j for j in q.JOBS if j.cli[0] == "empty_scene.py"]
        assert len(counted) == 3 + 1 and sum("balanced" in j.cli for j in counted) == 1

    def test_every_memory_is_scored_once_after_its_calibration(self):
        scored = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score") and not sixth_sense(j)]
        assert len(scored) == self.MEMORIES and all(j.needs == (f"{j.name[:-len('_scored')]}_calibrated",) for j in scored)

    def test_every_drow_stage2_is_read_per_class_and_as_any_object_at_seed_0s_radii(self):
        read = [j for j in q.JOBS if j.cli[0] == "merge_radius_sweep.py" and "--score-at" in j.cli]
        assert len(read) == 1 + len(q.SEEDS["drow"]) + 1                   # seed 0, the new seeds, geometry-balanced
        for j in read:
            at = j.cli.index("--score-at")
            assert tuple(j.cli[at + 1:at + 1 + len(q.DROW_DECODE)]) == q.DROW_DECODE and "--stamp" not in j.cli

    def test_latency_is_timed_on_the_cpu_and_the_gpu_for_every_memory_last(self):
        timed = [j for j in q.JOBS if j.cli[:2] == ("tracking_baselines.py", "latency")]
        theirs = [j for j in q.JOBS if j.cli[0] == "sixth_sense_baseline.py"]
        assert len(timed) == 2 * q.ROUNDS * (self.MEMORIES + 3)          # Sixth-Sense's three seeds on the circle
        assert {j.cli[j.cli.index("--device") + 1] for j in timed} == {"cpu", "auto"}
        # Last in the order the runner runs them, which is by dependency, not declaration: a sweep that declared no
        # needs ran first (2026-11-30), before most of the memories it times were trained.
        run = ordered(q.JOBS)
        assert run[-len(timed) - len(theirs):] == [j for j in run if j in timed or j in theirs]   # nothing else beside them

    def test_the_sweep_waits_on_every_other_job(self):
        sweep = [j for j in q.JOBS if j.cli[:2] == ("tracking_baselines.py", "latency") or j.cli[0] == "sixth_sense_baseline.py"]
        others = {j.name for j in q.JOBS if j not in sweep}
        assert all(set(j.needs) == others for j in sweep)

    def test_sixth_sense_s_released_model_is_timed_on_the_cpu_in_every_cpu_round_beside_ours(self):
        theirs = [j for j in q.JOBS if j.cli[0] == "sixth_sense_baseline.py"]
        assert len(theirs) == q.ROUNDS and all("--latency" in j.cli and j.cli[j.cli.index("--threads") + 1] == "4" for j in theirs)
        cpu = [j for j in ordered(q.JOBS) if j in theirs or (j.cli[:2] == ("tracking_baselines.py", "latency") and "cpu" in j.cli)]
        rounds = [cpu[k * len(cpu) // q.ROUNDS:(k + 1) * len(cpu) // q.ROUNDS] for k in range(q.ROUNDS)]
        assert all(sum(j in theirs for j in r) == 1 for r in rounds)     # interleaved, one per round


def sixth_sense(j):
    return any(a in ("sixth-sense", "sixth-sense-circle") for a in j.cli)


class TestSixthSense:
    """Sixth-Sense joins phase 4 at three seeds (owner, 2026-11-27): seed 0 is the run on file, so seeds 1-2 train,
    each seed 0's recipe in everything but the seed, and every seed is read the way seed 0 was, with the full circle
    wrapped at inference (owner, 2026-11-27) and scored inside the camera's window as well."""

    def test_every_network_and_memory_of_a_seed_is_seed_0s_but_for_its_seed(self):
        import queue_sixth_sense as zero
        for seed in q.SEEDS["sixth-sense"]:
            jobs, memory = q.sixth_sense(seed)
            for mine, theirs in zip([*jobs, memory], [*zero.STAGE2, zero.MEMORY]):
                assert differences(mine, theirs) <= SEED_PATHS and parsed(mine.cli)["seed"] == seed, mine.name

    def test_seed_0_is_the_run_on_file(self):
        import queue_sixth_sense as zero
        assert zero.MEMORY.outputs == (q.CHECKPOINTS / "sixth_sense_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0" / "step3a_results.json",)
        assert {j.outputs[0].name for j in zero.SCORES} == {f"sixth_sense_score_{v}_{w}.json" for v in ("crop", "circle", "circle_wrapped")
                                                           for w in ("whole", "stage2")}

    def test_every_seed_is_calibrated_wrapped_and_scored_on_the_crop_and_the_wrapped_circle(self):
        assert len(q.SIXTH_SENSE_READINGS) == 3
        for calibration, stamp, scores, window in q.SIXTH_SENSE_READINGS:
            assert calibration in q.JOBS and stamp in q.JOBS and window in q.JOBS and all(j in q.JOBS for j in scores)
            seen = {(parsed(j.cli)["dataset"], "--memory" in j.cli, parsed(j.cli)["stage2"].name) for j in scores}
            wrapped = "step2_calibration.best.circular.pth"
            assert seen == {("sixth-sense", True, "step2_calibration.best.pth"), ("sixth-sense", False, "step2_calibration.best.pth"),
                            ("sixth-sense-circle", True, wrapped), ("sixth-sense-circle", False, wrapped)}
            assert all(calibration.name in j.needs for j in (*scores, window))

    def test_seed_0_s_readings_wait_on_nothing_this_queue_trains_and_the_new_seeds_on_their_training(self):
        (zero, stamp0, _, _), *rest = q.SIXTH_SENSE_READINGS
        assert zero.needs == () and stamp0.needs == ()
        assert all(calibration.needs == (calibration.name[:-len("_calibrated")],) and stamp.needs for calibration, stamp, _, _ in rest)

    def test_the_window_reads_the_wrapped_circle_with_the_seed_s_memory(self):
        for seed, (_, stamp, _, window) in zip((0, *q.SEEDS["sixth-sense"]), q.SIXTH_SENSE_READINGS):
            assert window.cli[0] == "sixth_sense_window.py" and stamp.outputs[0] == q.Path(window.cli[window.cli.index("--stage2") + 1])
            assert q.Path(window.cli[window.cli.index("--memory") + 1]).parent.name.endswith(f"stage3_s{seed}")


class TestTheIdentityReadings:
    """The identity gallery, adopted 2026-11-27, replayed on JRDB's three seeds so its IDF1 has a seed spread (owner,
    2026-11-27). Place only: the appearance embedding was dropped."""

    def replays(self):
        return [j for j in q.JOBS if j.cli[0] == "identity_replay.py"]

    def test_every_jrdb_memory_is_replayed_once_after_its_calibration(self):
        jrdb = [name for name, _, flags in q.READ if flags == q.JRDB]
        assert len(jrdb) == 3 and sorted(j.name for j in self.replays()) == sorted(f"{n}_identity" for n in jrdb)
        for j in self.replays():
            name = j.name[:-len("_identity")]
            assert j.needs == (f"{name}_calibrated",) and j.cli[j.cli.index("--memory") + 1] == str(q.memory_of(name))
            assert j.cli[j.cli.index("--dataset") + 1] == "jrdb" and "--appearance" not in j.cli

    def test_they_run_before_the_latency_sweep(self):
        run = ordered(q.JOBS)
        first_timed = min(i for i, j in enumerate(run) if j.cli[:2] == ("tracking_baselines.py", "latency"))
        assert all(run.index(j) < first_timed for j in self.replays())


def test_the_gate_leaves_out_the_one_flaky_gpu_test_as_every_other_queue_does():
    """Phase 4 is ~80 h behind one gate; the DR-SPAAM-on-JRDB training test segfaults on a busy GPU (2026-11-28), and a
    gate that failed on it would stop the whole phase before its first job."""
    from queue_stage2_screens import FLAKY_GPU_TEST
    assert "--deselect" in q.GATE.cli and q.GATE.cli[q.GATE.cli.index("--deselect") + 1] == FLAKY_GPU_TEST
