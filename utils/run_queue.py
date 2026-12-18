#!/usr/bin/env python3
"""One queue runner for the project's long jobs, in place of a launcher script hand-copied per session.

A queue is a Python module that builds a list of `Job`s and calls `main`; it is committed, so the exact queue behind a result
stays readable after the session that ran it (two launchers were already lost that way). The runner owns the machine for the
length of the queue, which is what `memory/gotchas.md` requires -- nothing that imports torch may run beside a training job --
and it is the reason a job here states its dependencies instead of waiting for an idle machine: a chain that stops on failure
makes the machine idle, and the old launchers read that as permission to start the next step.

Launch it detached, as `memory/long-running-tasks.md` shows, so it outlives the session that started it:

    schtasks /create /tn "lidar_queue" /tr "<python> <queue module>" /sc once /st 23:59 /it /f
    schtasks /run /tn "lidar_queue"

Progress goes to `checkpoints_three_horizon/progress.txt` in the format the watchers already poll (`QUEUE <job> ... <stamp>`).

A queue may hand `main` a `Guard`: a job is then stopped when the host runs short of memory, disk or time, never retried, and
the queue carries on with whatever does not depend on it; a job that would end past the guard's hard stop never starts.
"""

from argparse import ArgumentParser
from contextlib import contextmanager
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import partial
from enum import StrEnum
from pathlib import Path
from re import MULTILINE, search
from shutil import disk_usage
from subprocess import STDOUT, Popen, TimeoutExpired
from sys import executable
from time import sleep as _sleep

MAX_ATTEMPTS = 3
POLL_SECONDS = 30
EXIT_GRACE_SECONDS = 600
#: Windows' `STATUS_DLL_INIT_FAILED`: the process died before it ran, because no commit memory was left to load its DLLs
#: -- seen at a job handover while the previous job was still giving its memory back (`memory/gotchas.md`). Such a job
#: has not been tried, so it is started again after a wait, without spending an attempt; a machine that still cannot
#: start processes after `START_RETRIES` waits stops the chain.
START_FAILURE = 0xC0000142
START_WAIT_SECONDS = 120
START_RETRIES = 10
UNSTARTABLE = "the machine could not start its process"
NUMBER_WORDS = {1: "one attempt", 2: "two attempts", 3: "three attempts"}
#: The line `spawn_process` appends to a job's log when the resource guard stops it.
GUARD_STOP = "stopped by the resource guard"
#: The phrases a run prints when it stops by design rather than by accident -- a diverged loss, a run over its time budget
#: (`train.py --time-budget-h`), or the resource guard -- so the job earns no further attempt and blocks what needs it.
TRAINING_GUARDS = ("not finite at chunk", "candidates' val AP moved", "the training loss is", "over its time budget", GUARD_STOP)
FINISH_MARKERS = (r"^wrote", "Traceback")
LOG_STAMP = "%Y%m%d-%H%M%S"
REPO = Path(__file__).resolve().parent.parent
UTILS = REPO / "utils"
CHECKPOINTS = REPO / "checkpoints_three_horizon"
PROGRESS = CHECKPOINTS / "progress.txt"
QUEUE_LOGS = CHECKPOINTS / "queue_logs"
#: Stage 3's defaults before 2026-11-25, when the adopted memory became the default (64 slots, no decoder features).
#: Every queue written before then places this right after `step3a`, so it still runs the command it ran; a flag the
#: queue gives later on the line still wins, since argparse keeps the last value.
OLD_STAGE3_DEFAULTS = ("--slots", "256", "--candidate-features")


@dataclass(frozen=True)
class Job:
    """One command the queue runs: what to run, which files prove it finished, and which jobs must finish before it starts.

    `python` is the interpreter it runs under, the runner's own unless named: a third party's environment (LFE's TensorFlow,
    onnxruntime's DirectML build) cannot share this project's venv. `estimate_h` is its expected wall time, which a `Guard`
    reads: the job may run to `time_factor` times it, and does not start if it would end past the hard stop.
    """

    name: str
    cli: tuple[str, ...]
    outputs: tuple[Path, ...] = ()
    needs: tuple[str, ...] = ()
    cwd: Path = UTILS
    python: Path | None = None
    estimate_h: float | None = None


def _memory_status_gb(field: str) -> float:
    """One field of Windows' memory status in GB; infinity where Windows cannot say, so the guard never fires blind."""
    try:
        from ctypes import Structure, byref, c_ulong, c_ulonglong, sizeof, windll
    except ImportError:                                              # pragma: no cover - not Windows
        return float("inf")

    class MemoryStatus(Structure):
        _fields_ = [("length", c_ulong), ("load", c_ulong), ("total", c_ulonglong), ("available", c_ulonglong),
                    ("total_page", c_ulonglong), ("available_page", c_ulonglong), ("total_virtual", c_ulonglong),
                    ("available_virtual", c_ulonglong), ("available_extended", c_ulonglong)]

    status = MemoryStatus()
    status.length = sizeof(MemoryStatus)
    return getattr(status, field) / 2**30 if windll.kernel32.GlobalMemoryStatusEx(byref(status)) else float("inf")


def host_free_ram_gb() -> float:
    """The host's available physical memory in GB."""
    return _memory_status_gb("available")


def parse_page_files(entries: Sequence[str]) -> list[tuple[str, float]]:
    """The drive and maximum size in GB of each page file Windows' `PagingFiles` setting sizes by hand, as
    `s:\\pagefile.sys 5000 15000` (MB); one Windows sizes itself (`?:`, or `0 0`) has no maximum to read, so none."""
    files = []
    for entry in entries:
        parts = entry.split()
        if len(parts) == 3 and not parts[0].startswith("?") and int(parts[2]) > 0:
            files.append((parts[0][:3], int(parts[2]) / 1024))
    return files


def page_file_growth_gb(files: Sequence[tuple[str, float]], current_gb: float,
                        free_disk_gb: Callable[[str], float]) -> float:
    """How far the page files can still grow: to their maximum, and no further than their drives have room for."""
    if not files:
        return 0.0
    room = sum(maximum for _, maximum in files) - current_gb
    disk = sum(free_disk_gb(drive) for drive in {drive for drive, _ in files})
    return max(0.0, min(room, disk))


def _configured_page_files() -> list[tuple[str, float]]:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management") as key:
            entries, _ = winreg.QueryValueEx(key, "PagingFiles")
    except (ImportError, OSError):                                   # pragma: no cover - not Windows
        return []
    return parse_page_files(entries)


def host_free_commit_gb() -> float:
    """How much more the host can commit, RAM and page file together, in GB: what an allocation fails against.

    The commit limit's headroom now, plus the room its page file still has to grow into: Windows trims an idle page
    file and regrows it on demand, and this host's had been trimmed from 12 GB to 7.9 GB by 2026-12-17's evening."""
    current = _memory_status_gb("total_page") - _memory_status_gb("total")
    growth = page_file_growth_gb(_configured_page_files(), current, lambda drive: disk_usage(drive).free / 2**30)
    return _memory_status_gb("available_page") + growth


def host_free_disk_gb() -> float:
    """Free space in GB on the disk holding the repository, where every checkpoint and cache is written."""
    return disk_usage(REPO).free / 2**30


#: Nothing runs past this (owner, 2026-12-16): the GPU's last evening before the speed session, the host moving 2026-12-24.
HARD_STOP = datetime(2026, 12, 22, 20, 0)


@dataclass(frozen=True)
class Guard:
    """The resource guard (owner, 2026-12-16): the limits past which a job is stopped rather than left to spend the night.

    Free memory under `min_free_ram_gb`, or free commit under `min_free_commit_gb`, for `memory_grace_s` each; the disk
    under `min_free_disk_gb` free, more than `max_written_gb` gone from it since the job started -- read off the free space,
    so another writer counts against it too -- or a job past `time_factor` times its estimate. `hard_stop` is the time
    after which nothing runs. The probes are seams for the tests. Commit is the bar a Windows process dies of -- an
    allocation past it fails with RAM still free -- and was added for that on 2026-12-17 (owner).
    """

    min_free_ram_gb: float = 2.0
    min_free_commit_gb: float = 1.0
    memory_grace_s: float = 120.0
    min_free_disk_gb: float = 60.0
    max_written_gb: float = 40.0
    time_factor: float = 1.5
    hard_stop: datetime | None = None
    free_ram_gb: Callable[[], float] = field(default=host_free_ram_gb, repr=False)
    free_commit_gb: Callable[[], float] = field(default=host_free_commit_gb, repr=False)
    free_disk_gb: Callable[[], float] = field(default=host_free_disk_gb, repr=False)
    now: Callable[[], datetime] = field(default=datetime.now, repr=False)

    def too_late(self, job: Job) -> str | None:
        """Why this job must not start, if the hard stop forbids it: it has passed, or the job's estimate runs past it."""
        if self.hard_stop is None:
            return None
        now = self.now()
        if now >= self.hard_stop:
            return f"the hard stop at {self.hard_stop:%Y-%m-%d %H:%M} has passed"
        if job.estimate_h is not None and now + timedelta(hours=job.estimate_h) > self.hard_stop:
            return f"its {job.estimate_h:g} h estimate would end past the hard stop at {self.hard_stop:%Y-%m-%d %H:%M}"
        return None


class Watch:
    """One running job's guard, sampled on every poll: the reason the job must stop, or None while it may go on."""

    def __init__(self, guard: Guard, job: Job) -> None:
        self.guard, self.job = guard, job
        self.started = guard.now()
        self.disk_at_start = guard.free_disk_gb()
        self.low_since: dict[str, datetime | None] = {"RAM": None, "commit": None}

    def _low_too_long(self, name: str, free: float, floor: float, now: datetime) -> bool:
        """Whether `free` has stayed under `floor` for the whole grace, each memory bar on its own clock."""
        if free >= floor:
            self.low_since[name] = None
            return False
        self.low_since[name] = self.low_since[name] or now
        return (now - self.low_since[name]).total_seconds() >= self.guard.memory_grace_s

    def verdict(self) -> str | None:
        guard, now = self.guard, self.guard.now()
        for name, free, floor in (("RAM", guard.free_ram_gb(), guard.min_free_ram_gb),
                                  ("commit", guard.free_commit_gb(), guard.min_free_commit_gb)):
            if self._low_too_long(name, free, floor, now):
                return f"free {name} under {floor:g} GB for {guard.memory_grace_s:g} s ({free:.1f} GB)"
        disk = guard.free_disk_gb()
        if disk < guard.min_free_disk_gb:
            return f"the disk under {guard.min_free_disk_gb:g} GB free ({disk:.1f} GB)"
        written = self.disk_at_start - disk
        if written > guard.max_written_gb:
            return f"the job wrote {written:.1f} GB, over its {guard.max_written_gb:g} GB"
        hours = (now - self.started).total_seconds() / 3600
        if self.job.estimate_h is not None and hours > guard.time_factor * self.job.estimate_h:
            return f"{hours:.1f} h, past {guard.time_factor:g}x its {self.job.estimate_h:g} h estimate"
        if guard.hard_stop is not None and now >= guard.hard_stop:
            return f"the hard stop at {guard.hard_stop:%Y-%m-%d %H:%M} passed"
        return None


class Outcome(StrEnum):
    """How a job ended. `BLOCKED` is the state the duplicated launchers had no word for, and the one that cost a wasted run."""

    DONE = "DONE"
    SKIPPED = "SKIP"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class Result:
    """What became of one job: its outcome, how many attempts it took, and why it stopped if it did."""

    outcome: Outcome
    attempts: int = 0
    reason: str = ""


Spawn = Callable[[Job, Path], int]
Note = Callable[[str], None]


def validate(jobs: Sequence[Job]) -> None:
    """Reject a queue that cannot run: a repeated name, a dependency naming no job, or a cycle."""
    names = [job.name for job in jobs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"two jobs share a name: {', '.join(repeated)}")
    for job in jobs:
        for need in job.needs:
            if need not in names:
                raise ValueError(f"job {job.name} needs {need}, which names no job in the queue")
    ordered(jobs)


def ordered(jobs: Sequence[Job]) -> list[Job]:
    """The jobs with every dependency ahead of what depends on it; declaration order decides between independent jobs."""
    remaining, satisfied, order = list(jobs), set(), []
    while remaining:
        ready = [job for job in remaining if satisfied.issuperset(job.needs)]
        if not ready:
            raise ValueError(f"the dependencies form a cycle among: {', '.join(job.name for job in remaining)}")
        order.extend(ready)
        satisfied.update(job.name for job in ready)
        remaining = [job for job in remaining if job.name not in satisfied]
    return order


def guard_fired(log: str) -> str | None:
    """The training guard this log reports, if any. A guard means the run diverged, so it earns no further attempt."""
    return next((guard for guard in TRAINING_GUARDS if guard in log), None)


def finished(job: Job) -> bool:
    """Has this job already written every file it is supposed to? A job with no outputs is judged by its exit code instead."""
    return bool(job.outputs) and all(output.exists() for output in job.outputs)


def report(results: Mapping[str, Result]) -> str:
    """Every job's outcome as a table, for the end of the run and for the report to the owner."""
    width = max((len(name) for name in results), default=3)
    rows = [f"{'job':<{width}}  {'outcome':<7}  attempts  reason", f"{'-' * width}  {'-' * 7}  --------  ------"]
    rows += [f"{name:<{width}}  {result.outcome:<7}  {result.attempts:>8}  {result.reason}".rstrip() for name, result in results.items()]
    return "\n".join(rows)


def spawn_process(job: Job, log: Path, guard: Guard | None = None) -> int:
    """Run one job as a child process writing to `log`, polling until it exits, writes its outputs, or prints a traceback.
    Under a `guard` it is killed as soon as the guard names a reason, and the reason is appended to its log."""
    with log.open("w", encoding="utf-8") as stream:
        process = Popen([str(job.python or executable), "-u", *job.cli], cwd=str(job.cwd), stdout=stream, stderr=STDOUT)
    watch = Watch(guard, job) if guard is not None else None
    while not _exited_within(process, POLL_SECONDS):
        if finished(job) or _printed_its_last(log):
            if not _exited_within(process, EXIT_GRACE_SECONDS):
                process.kill()
            break
        reason = watch.verdict() if watch is not None else None
        if reason is not None:
            process.kill()
            code = process.wait()
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"\n{GUARD_STOP}: {reason}\n")
            return code
    return process.wait()


def run(jobs: Sequence[Job], *, spawn: Spawn = spawn_process, progress: Path = PROGRESS, log_root: Path = QUEUE_LOGS,
        gate: Job | None = None, steps: Sequence[str] = (), sleep: Callable[[float], None] = _sleep,
        guard: Guard | None = None) -> dict[str, Result]:
    """Run every job whose dependencies are met and whose outputs are missing, in dependency order, and record each outcome."""
    validate(jobs)
    if guard is not None and spawn is spawn_process:
        spawn = partial(spawn_process, guard=guard)
    note = _notes(progress)
    note("chain START" + (f" steps {','.join(steps)}" if steps else ""))
    results: dict[str, Result] = {}
    halted: str | None = None
    if gate is not None:
        results[gate.name] = _attempt(gate, spawn, log_root, note, attempts=1, sleep=sleep)
        halted = gate.name if results[gate.name].reason == UNSTARTABLE else None
    for job in ordered(jobs):
        blocker = halted or _blocker(job, results, gate)
        if blocker is not None:
            results[job.name] = Result(Outcome.BLOCKED, reason=f"{blocker} did not finish")
            note(f"{job.name} BLOCKED, {blocker} did not finish")
        elif steps and job.name not in steps:
            results[job.name] = Result(Outcome.SKIPPED, reason="not among the steps asked for")
        elif finished(job):
            results[job.name] = Result(Outcome.SKIPPED, reason="already done")
            note(f"{job.name} SKIP, already done")
        elif guard is not None and (late := guard.too_late(job)) is not None:
            results[job.name] = Result(Outcome.FAILED, reason=late)
            note(f"{job.name} NOT STARTED, {late}")
        else:
            results[job.name] = _attempt(job, spawn, log_root, note, attempts=MAX_ATTEMPTS, sleep=sleep)
            halted = job.name if results[job.name].reason == UNSTARTABLE else None
    note(_closing_line(results))
    return results


ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


@contextmanager
def stay_awake(setter=None):
    """Ask the host not to sleep while the queue has work, and release that on the way out.

    Detaching the chain does not help here. On 2026-10-17 the queue was running correctly under the Task Scheduler and the
    **machine slept at 22:06:02** anyway, four seconds after a user-mode process asked to suspend -- the request comes from
    outside the process tree, so no amount of detachment sees it coming. `o1_rescore_limit` had printed its final evaluation
    and had not yet written its results file, so a finished 2.6-hour arm was lost between one line and the next.

    `SetThreadExecutionState` is the API for "I am doing work, do not sleep", the one a video player or an installer uses.
    The lock belongs to the process and dies with it however it dies, so a crashed queue cannot leave the host awake for
    good. A platform without the call, or a refusal from Windows, is not a reason to refuse to run a queue.
    """
    if setter is None:                                               # pragma: no cover - the real call, exercised by use
        try:
            from ctypes import windll
            setter = windll.kernel32.SetThreadExecutionState
        except (ImportError, AttributeError, OSError):
            setter = None
    held = False
    if setter is not None:
        try:
            held = bool(setter(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
        except OSError:
            held = False
    try:
        yield held
    finally:
        if setter is not None:
            try:
                setter(ES_CONTINUOUS)                                # release: back to the host's own power policy
            except OSError:
                pass


def main(jobs: Sequence[Job], *, gate: Job | None = None, argv: Sequence[str] | None = None, spawn: Spawn = spawn_process,
         guard: Guard | None = None) -> int:
    """The entry point a queue module calls: parse the options the PowerShell launchers took, run the queue, print the table."""
    parser = ArgumentParser(description="Run this queue's jobs, skipping the ones whose outputs already exist.")
    parser.add_argument("--steps", nargs="+", default=[], help="run only these jobs; the others count as satisfied")
    parser.add_argument("--progress", type=Path, default=PROGRESS, help="the file the watchers poll")
    parser.add_argument("--log-root", type=Path, default=QUEUE_LOGS, help="where each attempt's log goes")
    parser.add_argument("--list", action="store_true", help="print the queue in dependency order and run nothing")
    args = parser.parse_args(argv)
    if args.list:
        validate(jobs)
        for job in ordered([*([gate] if gate is not None else []), *jobs]):
            print(f"{job.name:<28} needs {','.join(job.needs) or '-':<28} {'done' if finished(job) else 'to run'}")
        return 0
    with stay_awake() as held:
        if not held:
            print("could not ask the host to stay awake; a sleep will kill this queue", flush=True)
        results = run(jobs, spawn=spawn, progress=args.progress, log_root=args.log_root, gate=gate, steps=args.steps,
                      guard=guard)
    print(report(results))
    return 0 if all(result.outcome in (Outcome.DONE, Outcome.SKIPPED) for result in results.values()) else 1


def _notes(progress: Path) -> Note:
    """Appends one timestamped `QUEUE` line per event, in the format `memory/long-running-tasks.md`'s watchers poll for."""
    progress.parent.mkdir(parents=True, exist_ok=True)

    def note(text: str) -> None:
        with progress.open("a", encoding="utf-8") as stream:
            stream.write(f"QUEUE {text} {datetime.now().isoformat(timespec='seconds')}\n")

    return note


def _attempt(job: Job, spawn: Spawn, log_root: Path, note: Note, *, attempts: int,
             sleep: Callable[[float], None] = _sleep) -> Result:
    """Run one job up to `attempts` times, stopping early when it succeeds or when a training guard fires. A process that
    could not start (`START_FAILURE`) is started again after a wait and spends no attempt; one that still cannot start
    after `START_RETRIES` waits ends the job as `UNSTARTABLE`, which stops the chain."""
    log_root.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        for start in range(START_RETRIES + 1):
            log = log_root / f"{job.name}.{datetime.now().strftime(LOG_STAMP)}.attempt{attempt}.log"
            note(f"{job.name} attempt {attempt} START")
            code = spawn(job, log)
            note(f"{job.name} attempt {attempt} END exit {code}")
            if code != START_FAILURE or (finished(job) if job.outputs else False):
                break
            if start == START_RETRIES:
                note(f"{job.name} STOPPED, the machine could not start it {START_RETRIES + 1} times")
                return Result(Outcome.FAILED, attempts=attempt, reason=UNSTARTABLE)
            note(f"{job.name} could not start (exit {code}), starting it again in {START_WAIT_SECONDS} s")
            sleep(START_WAIT_SECONDS)
        if finished(job) if job.outputs else code == 0:
            return Result(Outcome.DONE, attempts=attempt)
        guard = guard_fired(log.read_text(encoding="utf-8", errors="replace") if log.exists() else "")
        if guard is not None:
            note(f"{job.name} STOPPED, a training guard fired")
            return Result(Outcome.FAILED, attempts=attempt, reason=f"a training guard fired: {guard}")
        if attempt < attempts:
            note(f"{job.name} attempt {attempt} RETRY")
    note(f"{job.name} STOPPED after {NUMBER_WORDS[attempts]}")
    return Result(Outcome.FAILED, attempts=attempts, reason=f"produced none of its outputs in {NUMBER_WORDS[attempts]}")


def _blocker(job: Job, results: Mapping[str, Result], gate: Job | None) -> str | None:
    """The name of the job that stops this one from starting: the gate, or whichever dependency did not finish."""
    if gate is not None and results[gate.name].outcome is Outcome.FAILED:
        return gate.name
    unfinished = (need for need in job.needs if results[need].outcome in (Outcome.FAILED, Outcome.BLOCKED))
    return next(unfinished, None)


def _closing_line(results: Mapping[str, Result]) -> str:
    """The chain's last progress line: `DONE`, or `STOPPED` naming what failed and what that blocked."""
    stopped = [f"{name} {result.outcome.lower()}" for name, result in results.items() if result.outcome in (Outcome.FAILED, Outcome.BLOCKED)]
    return f"chain STOPPED: {', '.join(stopped)}" if stopped else "chain DONE"


def _exited_within(process: Popen, timeout: float) -> bool:
    """Did this process exit within `timeout` seconds? A job that has written its outputs and lingers is killed, not waited on."""
    try:
        process.wait(timeout=timeout)
    except TimeoutExpired:
        return False
    return True


def _printed_its_last(log: Path) -> bool:
    """Has the job printed the line it ends on -- its results file, or a traceback -- while its process is still alive?"""
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    return any(search(marker, text, MULTILINE) for marker in FINISH_MARKERS)
