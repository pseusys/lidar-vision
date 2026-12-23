"""DROW's densified bursts on `geometry-balanced` as on `official` (decided 2026-11-25): the second partition carries the
same recipe and reports the same numbers).

A densified partition is its source partition with the training split's bursts densified by `densify_bursts.densify`;
val and test are the source's own, so a score on one is a score on the annotations.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import densify_bursts  # noqa: E402
import train_takheliped  # noqa: E402
from train_takheliped import DROW, PARTITIONS, source_partition  # noqa: E402


@pytest.mark.parametrize("mode, source", [("official-densified", "official"), ("geometry-balanced-densified", "geometry-balanced"), ("balanced-densified", "balanced"),
                                          ("geometry-balanced", "geometry-balanced"), ("official", "official")])
def test_a_densified_partition_reads_its_sources_files(mode, source):
    assert source_partition(mode) == source


def test_both_densified_partitions_are_drows_and_trainable():
    assert {"official-densified", "geometry-balanced-densified", "balanced-densified", "balanced"} <= set(DROW.partitions) <= set(PARTITIONS)


@pytest.mark.parametrize("mode", ["official-densified", "geometry-balanced-densified", "balanced-densified"])
@pytest.mark.parametrize("split, densified", [("train", True), ("val", False), ("test", False)])
def test_only_the_training_split_is_densified(monkeypatch, mode, split, densified):
    opened, touched = [], []
    monkeypatch.setattr(train_takheliped, "DROW_Dataset", lambda split, verbose, mode: opened.append(mode) or SimpleNamespace())
    monkeypatch.setattr(densify_bursts, "densify", lambda ds: touched.append(ds) or dict(kept=0, intervals=0, scans_added=0))
    train_takheliped._drow_loader(split, None, mode)
    assert opened == [source_partition(mode)] and bool(touched) is densified
