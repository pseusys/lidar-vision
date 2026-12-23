"""Li2Former's probe: a few hundred iterations of its authors' recipe on one dataset, measured, nothing kept.

The recipe has to be the paper's (Yang et al. 2024, Section IV-A3), the bars those agreed (2026-12-14, the commit bar
2026-12-17), and the measurement has to leave the ROCm warm-up out of its rate and stop before the host runs short.
"""
import subprocess
import sys
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import li2former_probe as probe  # noqa: E402


def _reading(**overrides) -> "probe.Reading":
    values = dict(steps=200, seconds_per_step=1.0, peak_gpu_gb=8.0, gpu_total_gb=16.0, min_free_ram_gb=5.0,
                  min_free_commit_gb=4.0, stopped=None)
    values.update(overrides)
    return probe.Reading(**values)


class TestTheRecipeIsThePapers:
    def test_adam_at_batch_16_for_40_epochs_from_1e_4_down_to_1e_6(self):
        assert probe.RECIPE == dict(detector="li2former_official", batch_size=16, epochs=40, lr=1e-4, min_lr=1e-6,
                                    lr_schedule="exponential", weight_decay=0.0, time_frame=5, frame_cache=False)

    def test_train_py_reads_the_recipes_flags_as_the_recipe(self):
        import train
        args = train.build_parser().parse_args(list(probe.recipe_cli()))
        for key, value in probe.RECIPE.items():
            assert getattr(args, key) == value, key

    def test_the_run_recomputes_its_activations_which_changes_none_of_the_recipe(self):
        """Batch 16 stored past one process's GPU memory (2026-12-18); recomputed, the arithmetic is the same."""
        import train
        assert train.build_parser().parse_args(list(probe.recipe_cli())).recompute_activations
        assert "recompute_activations" not in probe.RECIPE

    def test_the_rate_reaches_1e_6_at_the_last_iteration_of_epoch_40(self):
        import torch
        import train
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=probe.RECIPE["lr"])
        schedule, per_iteration = train.lr_scheduler(optimizer, probe.RECIPE["lr_schedule"], probe.RECIPE["epochs"], 10,
                                                     probe.RECIPE["lr"], probe.RECIPE["min_lr"])
        assert per_iteration
        for _ in range(probe.RECIPE["epochs"] * 10):
            optimizer.step()
            schedule.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(probe.RECIPE["min_lr"])


class TestTheBars:
    def test_a_reading_under_every_bar_fits(self):
        assert probe.verdict(_reading()) == []

    def test_a_gpu_peak_over_90_percent_of_the_card_fails(self):
        (failure,) = probe.verdict(_reading(peak_gpu_gb=14.5, gpu_total_gb=16.0))
        assert "90%" in failure

    def test_the_gpu_is_one_processs_share_of_the_card_not_the_whole_card(self):
        """A process here can hold ~10.75 GiB of the card's 15.92 (memory/gotchas.md); the bar is 90% of that."""
        assert probe.gpu_budget_gb(15.92) == pytest.approx(10.75)
        assert probe.gpu_budget_gb(8.0) == 8.0
        assert probe.verdict(_reading(peak_gpu_gb=9.9, gpu_total_gb=probe.gpu_budget_gb(15.92)))
        assert not probe.verdict(_reading(peak_gpu_gb=9.5, gpu_total_gb=probe.gpu_budget_gb(15.92)))

    def test_host_ram_under_2_gb_fails(self):
        (failure,) = probe.verdict(_reading(min_free_ram_gb=1.9))
        assert "RAM" in failure

    def test_free_commit_under_1_gb_fails(self):
        (failure,) = probe.verdict(_reading(min_free_commit_gb=0.9))
        assert "commit" in failure

    def test_a_probe_that_stopped_fails_with_its_reason(self):
        assert "out of GPU memory at step 3" in probe.verdict(_reading(stopped="out of GPU memory at step 3"))


class TestTheProjection:
    def test_an_epoch_is_its_frames_over_the_batch_rounded_up(self):
        assert probe.steps_per_epoch(17_501, 16) == 1094
        assert probe.steps_per_epoch(17_504, 16) == 1094

    def test_forty_epochs_of_training_and_evaluation_and_the_final_pass(self):
        hours = probe.projected_hours(seconds_per_step=0.5, steps=1000, epochs=40, eval_seconds_per_epoch=100,
                                      final_eval_seconds=360)
        assert hours == pytest.approx((40 * (0.5 * 1000 + 100) + 360) / 3600)

    def test_each_epoch_evaluates_as_train_py_does(self):
        """Val loss on up to 2,000 val frames, val AP on as many, and the train probe's AP on up to 2,000 train frames."""
        seconds = probe.eval_seconds_per_epoch(loss_s_per_frame=0.01, auc_s_per_frame=0.1, val_frames=5000,
                                               train_frames=1500, max_frames=2000)
        assert seconds == pytest.approx(0.01 * 2000 + 0.1 * 2000 + 0.1 * 1500)


class _Clock:
    """Steps take `durations` seconds in turn, as measured from just before each step to just after its sync."""

    def __init__(self, durations):
        self.durations, self.now, self.started = list(durations), 0.0, False

    def __call__(self):
        if self.started:
            self.now += self.durations.pop(0)
        self.started = not self.started
        return self.now


class _OutOfMemory(RuntimeError):
    pass


def _measure(step=lambda: None, n_steps=5, warmup=2, durations=None, ram=None, commit=None, peak=7.5):
    rams, commits = iter(ram or [5.0] * n_steps), iter(commit or [4.0] * n_steps)
    return probe.measure(step, n_steps, warmup, free_ram=lambda: next(rams), free_commit=lambda: next(commits),
                         peak_gpu=lambda: peak, gpu_total_gb=16.0, sync=lambda: None,
                         is_oom=lambda error: isinstance(error, _OutOfMemory),
                         clock=_Clock(durations or [1.0] * n_steps))


class TestTheMeasurement:
    def test_the_warm_up_steps_are_left_out_of_the_rate(self):
        """The first optimiser step compiles ROCm's kernels for minutes; a rate that counted it would be wrong."""
        reading = _measure(n_steps=5, warmup=2, durations=[300.0, 2.0, 1.0, 1.0, 1.0])
        assert reading.steps == 5
        assert reading.seconds_per_step == pytest.approx(1.0)

    def test_no_step_past_the_warm_up_gives_no_rate(self):
        assert _measure(n_steps=2, warmup=2).seconds_per_step is None

    def test_the_least_free_host_memory_is_kept(self):
        reading = _measure(n_steps=3, ram=[6.0, 4.0, 5.0], commit=[3.0, 2.5, 2.8])
        assert (reading.min_free_ram_gb, reading.min_free_commit_gb) == (4.0, 2.5)

    def test_the_gpu_peak_is_read_once_the_steps_are_done(self):
        assert _measure(peak=9.25).peak_gpu_gb == 9.25

    def test_it_stops_as_soon_as_host_ram_falls_under_the_bar(self):
        calls = []
        reading = _measure(step=lambda: calls.append(1), n_steps=6, ram=[5.0, 5.0, 1.5, 5.0, 5.0, 5.0])
        assert len(calls) == 3 and reading.steps == 3
        assert "host RAM" in reading.stopped

    def test_it_stops_as_soon_as_free_commit_falls_under_the_bar(self):
        reading = _measure(n_steps=6, commit=[4.0, 0.8, 4.0, 4.0, 4.0, 4.0])
        assert reading.steps == 2 and "commit" in reading.stopped

    def test_running_out_of_gpu_memory_stops_it_and_says_where(self):
        def step():
            raise _OutOfMemory("HIP out of memory")
        reading = _measure(step=step)
        assert reading.steps == 0
        assert reading.stopped.startswith("out of GPU memory at step 1")

    def test_running_out_of_gpu_memory_keeps_what_the_allocator_asked_for(self):
        """How far the batch is from fitting is the number the decision rests on; the allocator's message carries it."""
        def step():
            raise _OutOfMemory("HIP out of memory. Tried to allocate 7.03 GiB.")
        assert "Tried to allocate 7.03 GiB" in _measure(step=step).stopped

    def test_the_host_is_read_at_a_step_that_ran_out_of_gpu_memory(self):
        """A probe stopped at its first step still says what the host had left, not an unread infinity."""
        def step():
            raise _OutOfMemory("HIP out of memory")
        reading = _measure(step=step, ram=[5.5], commit=[4.5])
        assert (reading.min_free_ram_gb, reading.min_free_commit_gb) == (5.5, 4.5)

    def test_any_other_error_is_not_swallowed(self):
        def step():
            raise ValueError("a real bug")
        with pytest.raises(ValueError):
            _measure(step=step)


class TestTheCommandLine:
    def test_its_datasets_are_the_ones_train_py_trains_on(self):
        import train
        (dataset,) = [action for action in train.build_parser()._actions if action.dest == "dataset"]
        assert tuple(dataset.choices) == probe.DATASETS

    @pytest.mark.parametrize("dataset", ["drow", "frog", "jrdb", "sixth-sense"])
    def test_it_takes_each_dataset_train_py_trains_on(self, dataset):
        result = subprocess.run([sys.executable, "li2former_probe.py", "--dataset", dataset, "--help"], cwd=UTILS,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr

    def test_its_reading_goes_to_results_and_names_its_dataset_and_batch(self):
        assert probe.reading_path("drow", 16) == probe.RESULTS / "li2former_probe_drow_b16.json"

    def test_it_keeps_no_weights(self):
        """Nothing kept (decided 2026-12-14): the probe saves no checkpoint, so its source never calls a saver."""
        source = (UTILS / "li2former_probe.py").read_text(encoding="utf-8")
        assert "torch.save" not in source and "save_checkpoint" not in source and "save_resume" not in source
