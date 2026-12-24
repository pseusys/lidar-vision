"""The rule for a test that reads a finished run's files, which git does not hold.

A run never trained or restored on this machine has no directory, so its test skips rather than fail on a fresh clone.
A run whose directory is here and lacks the file still fails: that file was lost, not never made.
Where each kind of file comes back from is in `memory/commands.md`, "From a fresh clone".
"""
from pathlib import Path

import pytest


def skip_unless_here(*runs: Path) -> None:
    """Skip the calling test unless every run directory in `runs` exists."""
    absent = [Path(run) for run in runs if not Path(run).is_dir()]
    if absent:
        pytest.skip(f"{absent[0].name} was never trained or restored here, and its files are not in git "
                    f"(memory/commands.md, 'From a fresh clone')")
