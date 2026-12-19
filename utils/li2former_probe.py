#!/usr/bin/env python3
"""Li2Former's probe: a few hundred iterations of its authors' recipe on one dataset, measured, and nothing kept.

The recipe is the paper's (Yang et al. 2024, Section IV-A3): Adam at batch 16 for 40 epochs, the learning rate from
1e-4 decayed exponentially after every iteration to 1e-6. The steps are train.py's own (`train_step`), on the
frames train.py would read (`frame_dataset`), so the rate and the memory are the training run's.

The network recomputes its activations in the backward pass instead of storing them (`--recompute-activations`,
owner, 2026-12-18): stored, batch 16 passed what one process can hold on this GPU at its first step; recomputed, the
gradients and running statistics are the same, for one more forward of each layer.

It measures this process's peak GPU memory, the least free host RAM and commit seen, the seconds an iteration takes
once ROCm has compiled its kernels, and the seconds an epoch's evaluation takes, and projects the hours of the whole
40-epoch run. The verdict applies the bars agreed with the owner (2026-12-14): the peak under 90% of the GPU's memory
-- one process's ~10.75 GiB, not the card's 15.92 (2026-12-18, `memory/gotchas.md`) -- with 2 GB of host RAM left
free, and free commit above the resource guard's 1 GB, which would otherwise stop the run. A smaller batch is never
substituted: a batch that fails goes to the owner as measured.

The probe stops at once if host RAM or commit falls under its bar, and reports running out of GPU memory as a
reading rather than a crash. It writes one JSON reading to results/ and no weights.

    python li2former_probe.py --dataset drow
"""
import argparse
import dataclasses
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from run_queue import REPO

RESULTS = REPO / "results"
#: train.py's, so a probe can be asked for wherever a run could be; on `sixth-sense-window` Li2Former's own cutout, which
#: takes the whole scan, refuses the window's beams until it is given the circle with the loss in the window.
DATASETS = ("drow", "frog", "jrdb", "sixth-sense", "sixth-sense-window")

#: The authors' recipe. The paper names Adam and no weight decay, so Adam's own default, none, is theirs.
RECIPE = dict(detector="li2former_official", batch_size=16, epochs=40, lr=1e-4, min_lr=1e-6,
              lr_schedule="exponential", weight_decay=0.0, time_frame=5, frame_cache=False)

GPU_SHARE = 0.9            # the peak under 90% of the card's memory (owner, 2026-12-14)
PROCESS_CEILING_GB = 10.75  # what one process can hold on this card, whatever it reports free (memory/gotchas.md)
MIN_FREE_RAM_GB = 2.0      # with 2 GB of host RAM left free (owner, 2026-12-14)
MIN_FREE_COMMIT_GB = 1.0   # and above the guard's commit bar, or the guard stops the run (owner, 2026-12-17)


def recipe_cli() -> tuple:
    """The recipe as train.py's flags, for the training job that follows a probe that passes."""
    return ("--detector", RECIPE["detector"], "--batch-size", str(RECIPE["batch_size"]),
            "--epochs", str(RECIPE["epochs"]), "--lr", f"{RECIPE['lr']:g}", "--min-lr", f"{RECIPE['min_lr']:g}",
            "--lr-schedule", RECIPE["lr_schedule"], "--weight-decay", f"{RECIPE['weight_decay']:g}",
            "--time-frame", str(RECIPE["time_frame"]), "--no-frame-cache", "--recompute-activations")


def gpu_budget_gb(card_gb: float) -> float:
    """The memory the run can have: one process's share of the card, the bar's 100%."""
    return min(card_gb, PROCESS_CEILING_GB)


def reading_path(dataset: str, batch_size: int) -> Path:
    return RESULTS / f"li2former_probe_{dataset}_b{batch_size}.json"


@dataclass(frozen=True)
class Reading:
    steps: int                         # optimiser steps completed
    seconds_per_step: Optional[float]  # mean over the steps past the warm-up; None if there were none
    peak_gpu_gb: float
    gpu_total_gb: float
    min_free_ram_gb: float
    min_free_commit_gb: float
    stopped: Optional[str]             # why the probe stopped early, or None


def verdict(reading: Reading) -> list:
    """Every agreed bar the reading fails; empty when the recipe fits."""
    failures = [reading.stopped] if reading.stopped else []
    if reading.peak_gpu_gb > GPU_SHARE * reading.gpu_total_gb:
        failures.append(f"GPU peak {reading.peak_gpu_gb:.2f} GB, over 90% of the {reading.gpu_total_gb:.2f} GB "
                        f"one process can hold")
    if reading.min_free_ram_gb < MIN_FREE_RAM_GB:
        failures.append(f"host RAM fell to {reading.min_free_ram_gb:.2f} GB free, under {MIN_FREE_RAM_GB:g} GB")
    if reading.min_free_commit_gb < MIN_FREE_COMMIT_GB:
        failures.append(f"free commit fell to {reading.min_free_commit_gb:.2f} GB, under {MIN_FREE_COMMIT_GB:g} GB")
    return failures


def steps_per_epoch(frames: int, batch_size: int) -> int:
    return math.ceil(frames / batch_size)


def eval_seconds_per_epoch(loss_s_per_frame: float, auc_s_per_frame: float, val_frames: int, train_frames: int,
                           max_frames: int) -> float:
    """train.py's evaluation each epoch: val loss and val AP on a stride of val, and the train probe's AP on train."""
    val, train = min(val_frames, max_frames), min(train_frames, max_frames)
    return loss_s_per_frame * val + auc_s_per_frame * (val + train)


def projected_hours(seconds_per_step: float, steps: int, epochs: int, eval_seconds_per_epoch: float,
                    final_eval_seconds: float) -> float:
    return (epochs * (seconds_per_step * steps + eval_seconds_per_epoch) + final_eval_seconds) / 3600


def measure(step: Callable[[], None], n_steps: int, warmup: int, free_ram: Callable[[], float],
            free_commit: Callable[[], float], peak_gpu: Callable[[], float], gpu_total_gb: float,
            sync: Callable[[], None], is_oom: Callable[[BaseException], bool],
            clock: Callable[[], float] = time.perf_counter) -> Reading:
    """Take up to `n_steps` steps, timing each past the first `warmup`, and stop the moment the host runs short."""
    times, done, stopped = [], 0, None
    least_ram = least_commit = math.inf
    for index in range(1, n_steps + 1):
        started = clock()
        try:
            step()
        except Exception as error:
            if not is_oom(error):
                raise
            # The allocator's own message says how much the step asked for, which is how far the batch is from fitting.
            stopped = f"out of GPU memory at step {index}: {error}"
        else:
            sync()
            elapsed = clock() - started
            done = index
            if index > warmup:
                times.append(elapsed)
        ram, commit = free_ram(), free_commit()
        least_ram, least_commit = min(least_ram, ram), min(least_commit, commit)
        if stopped:
            break
        if ram < MIN_FREE_RAM_GB:
            stopped = f"host RAM under {MIN_FREE_RAM_GB:g} GB ({ram:.2f} GB) after step {index}"
            break
        if commit < MIN_FREE_COMMIT_GB:
            stopped = f"free commit under {MIN_FREE_COMMIT_GB:g} GB ({commit:.2f} GB) after step {index}"
            break
    return Reading(steps=done, seconds_per_step=sum(times) / len(times) if times else None, peak_gpu_gb=peak_gpu(),
                   gpu_total_gb=gpu_total_gb, min_free_ram_gb=least_ram, min_free_commit_gb=least_commit,
                   stopped=stopped)


def _endless(loader):
    while True:
        yield from loader


def run(dataset: str, batch_size: int, steps: int, warmup: int, eval_frames: int) -> dict:
    """Measure the recipe on `dataset` at `batch_size` on this host's GPU."""
    import torch
    from torch.utils.data import DataLoader

    import train
    from run_queue import host_free_commit_gb, host_free_ram_gb

    device, using_dml = train.detect_device()
    if using_dml or not str(device).startswith("cuda"):
        raise SystemExit(f"the probe measures the ROCm GPU, and the device here is {device}")
    args = train._default_args(**{**RECIPE, "batch_size": batch_size}, recompute_activations=True, dataset=dataset)
    train_ds, val_ds, cfg = train._setup_datasets(args)
    net = train._build_model(args).to(device)
    optimizer = train._make_optimizer(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, using_dml=False,
                                      amsgrad=args.amsgrad)
    train_frames = train.frame_dataset(train_ds, cfg, net, args, train=True)
    per_epoch = steps_per_epoch(len(train_frames), batch_size)
    schedule, _ = train.lr_scheduler(optimizer, args.lr_schedule, args.epochs, per_epoch, args.lr, args.min_lr)
    batches = _endless(DataLoader(train_frames, batch_size=batch_size, shuffle=True, num_workers=0))
    loss = dict(class_balance=args.class_balance, vote_loss=args.vote_loss)
    total_gb = gpu_budget_gb(torch.cuda.get_device_properties(0).total_memory / 2**30)
    device_peak = [0.0]   # the whole card's use, the desktop's included, reported beside the process's own

    def card_in_use() -> float:
        free, total = torch.cuda.mem_get_info()
        device_peak[0] = max(device_peak[0], (total - free) / 2**30)
        return device_peak[0]

    def peak() -> float:
        card_in_use()
        return torch.cuda.max_memory_reserved() / 2**30

    def step() -> None:
        train.train_step(net, next(batches), optimizer, device, args.vote_weight, **loss)
        schedule.step()
        card_in_use()

    def is_oom(error: BaseException) -> bool:
        return isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower()

    def timed(work: Callable[[], object]) -> float:
        torch.cuda.synchronize()
        started = time.perf_counter()
        work()
        torch.cuda.synchronize()
        return time.perf_counter() - started

    print(f"probing {RECIPE['detector']} on {dataset} at batch {batch_size}: {len(train_frames)} training frames, "
          f"{per_epoch} steps an epoch; {steps} steps, the first {warmup} not timed")
    torch.cuda.reset_peak_memory_stats()
    net.train()
    reading = measure(step, steps, warmup, free_ram=host_free_ram_gb, free_commit=host_free_commit_gb,
                      peak_gpu=peak, gpu_total_gb=total_gb, sync=torch.cuda.synchronize, is_oom=is_oom)
    evaluation = {}
    if reading.stopped is None and reading.seconds_per_step is not None:
        val_frames = train.frame_dataset(val_ds, cfg, net, args, train=False)
        n_val = sum(len(d) for d in val_ds.det_id)   # what train_model's evaluations stride, as it counts them
        n = min(eval_frames, len(val_frames))
        scored = dict(eval_r=args.eval_r, device=device, batch_size=batch_size, dtime=args.dtime,
                      align_scans=args.align_scans, history_mode=args.history_mode)
        # One small pass of each first, so ROCm compiling the evaluation's shapes is not timed either.
        train.evaluate_loss(net, train._bounded(val_frames, batch_size), args.vote_weight, device=device,
                            batch_size=batch_size, **loss)
        loss_s = timed(lambda: train.evaluate_loss(net, train._bounded(val_frames, n), args.vote_weight,
                                                   device=device, batch_size=batch_size, **loss))
        train.evaluate_auc(net, val_ds, cfg, max_frames=batch_size, **scored)
        auc_s = timed(lambda: train.evaluate_auc(net, val_ds, cfg, max_frames=n, **scored))
        each_epoch = eval_seconds_per_epoch(loss_s / n, auc_s / n, n_val, len(train_frames), args.auc_max_frames)
        final = auc_s / n * min(train.FINAL_AUC_MAX_FRAMES, n_val)
        reading = dataclasses.replace(reading, peak_gpu_gb=max(reading.peak_gpu_gb, peak()),
                                      min_free_ram_gb=min(reading.min_free_ram_gb, host_free_ram_gb()),
                                      min_free_commit_gb=min(reading.min_free_commit_gb, host_free_commit_gb()))
        evaluation = dict(val_frames=n_val, eval_frames_timed=n, eval_seconds_per_epoch=each_epoch,
                          final_eval_seconds=final,
                          projected_hours=projected_hours(reading.seconds_per_step, per_epoch, args.epochs,
                                                          each_epoch, final))
    failures = verdict(reading)
    return dict(dataset=dataset, recipe={**RECIPE, "batch_size": batch_size}, recompute_activations=True,
                card_peak_gb=device_peak[0], train_frames=len(train_frames),
                steps_per_epoch=per_epoch, warmup=warmup, **dataclasses.asdict(reading), **evaluation,
                failures=failures, fits=not failures)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--batch-size", type=int, default=RECIPE["batch_size"],
                        help="the recipe's 16 unless the owner asks for another; any other is a departure")
    parser.add_argument("--steps", type=int, default=300, help="optimiser steps to take (default: 300)")
    parser.add_argument("--warmup", type=int, default=5,
                        help="steps left out of the rate, for ROCm's kernel compilation (default: 5)")
    parser.add_argument("--eval-frames", type=int, default=320,
                        help="frames each evaluation is timed on (default: 320)")
    parser.add_argument("--out", type=Path, default=None, help="default: results/li2former_probe_<dataset>_b<batch>.json")
    args = parser.parse_args(argv)
    result = run(args.dataset, args.batch_size, args.steps, args.warmup, args.eval_frames)
    out = args.out or reading_path(args.dataset, args.batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    rate = result["seconds_per_step"]
    print(f"{result['steps']} steps, {rate:.3f} s a step" if rate else f"{result['steps']} steps, no timed step")
    print(f"GPU peak {result['peak_gpu_gb']:.2f} of {result['gpu_total_gb']:.2f} GB; least free host RAM "
          f"{result['min_free_ram_gb']:.2f} GB, commit {result['min_free_commit_gb']:.2f} GB")
    if "projected_hours" in result:
        print(f"40 epochs project to {result['projected_hours']:.1f} h, "
              f"{result['eval_seconds_per_epoch'] / 60:.1f} min of it evaluation each epoch")
    print("fits" if result["fits"] else "does not fit: " + "; ".join(result["failures"]))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as leaving:        # argparse's --help and its usage errors: pass their status through
        code = leaving.code if isinstance(leaving.code, int) else (0 if leaving.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)                          # a finished ROCm process can hang past a normal exit (memory/gotchas.md)
