#!/usr/bin/env python3
"""LFE trained on JRDB's two 2D lasers by its authors' own code, one seed, as on DROW (decided 2026-12-16).

The JRDB row's LFE cells are empty and nothing published fills them. Both heads are trained as their repository
trains them on FROG -- the segmentation network (LFE-Peaks), then the proposal network on its backbone (LFE-PPN) --
on JRDB's train split with its three val recordings for their early stopping, on the CPU, in `.venv-lfe`. Their
`DataLoader` does not know JRDB's scan, so every script of theirs reads it through a copy that does
(`lfe_upstream.py --scan`, the one change to their code). Their test scripts then run each head on JRDB test, and
`lfe_on_drow.py score --dataset jrdb` scores what they wrote as every JRDB cell is scored: DR-SPAAM's way, at 0.5 m.

    python queue_lfe_jrdb.py --list
    python queue_lfe_jrdb.py

On the CPU, so it can run beside a GPU job when the host has the memory. DROW's took about two hours; JRDB's scans
are 2.4x as wide, so expect several. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from lfe_upstream import JRDB_DATA, JRDB_SCAN
from queue_lfe_drow import lfe_jobs
from queue_phase4 import GATE
from run_queue import main

JOBS = lfe_jobs("jrdb", JRDB_DATA, ("test",), scan=JRDB_SCAN)


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
