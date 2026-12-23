"""DROW repartitioned by scan geometry: the solver that builds the partitions, the loader that reads them, and the
committed tables themselves.

DROW's official test recordings are enclosed and its training recordings open (`memory/dataset-properties.md`), and
our stage 2 breaks on enclosed scans it never trained on. `geometry-balanced` gives every split DROW's overall share of
enclosed scans; `geometry-shifted` is the control, built the same way and keeping the official test, so the two differ
in geometry alone. Both move as few annotated scans away from the official split as their constraints allow, and keep
the official composition: the staged, lunch and turning recordings in train, val and test driving runs.
"""
import itertools
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from drow_geometry_partition import CLASS_TOLERANCES, CLASSES, Group, place, places_for, solve_partition  # noqa: E402
from drow_locality_property import recording_type  # noqa: E402
from takheliped.datasets.drow_dataset import partition_files  # noqa: E402
from takheliped.datasets.drow_partitions import DROW_PARTITIONS, SUMMARY  # noqa: E402
from train_takheliped import DROW, FROG  # noqa: E402

SPLITS = ("train", "val", "test")


class TestAPlace:
    @pytest.mark.parametrize("stem,where", [("run_2015-11-25-10-34-20-d.bag", "run_2015-11-25-10-34-20"),
                                            ("run_t_2015-11-26-13-47-42.bag", "run_t_2015-11-26-13-47-42"),
                                            ("lunch_2015-11-26-12-04-23.bag", "lunch_2015-11-26-12-04-23")])
    def test_a_segment_s_place_is_its_recording_as_the_files_name_it(self, stem, where):
        """The stems are `<name>.bag`, as DROW's `<name>.bag.csv` files give them."""
        assert place(stem) == where

    def test_the_tables_have_sister_segments_to_group(self):
        """Guards the test below against passing on nothing: DROW has places of several segments."""
        stems = [s for split in SPLITS for s in DROW_PARTITIONS["official"][split]]
        assert len({place(s) for s in stems}) < len(stems)


class TestTheSolver:
    @staticmethod
    def brute_force(groups, allowed, targets, size_tol, share, share_tol):
        """Every assignment, kept if it meets the constraints, the cheapest returned: the reference `milp` must match."""
        best = None
        for choice in itertools.product(*(allowed[g.name] for g in groups)):
            sizes = {s: sum(g.annotated for g, c in zip(groups, choice) if c == s) for s in SPLITS}
            enclosed = {s: sum(g.enclosed for g, c in zip(groups, choice) if c == s) for s in SPLITS}
            if any(abs(sizes[s] - targets[s]) > size_tol * targets[s] for s in SPLITS):
                continue
            if share is not None and any(abs(enclosed[s] - share * sizes[s]) > share_tol * sizes[s] for s in SPLITS):
                continue
            cost = sum(g.annotated - g.official.get(c, 0) for g, c in zip(groups, choice))
            if best is None or cost < best:
                best = cost
        return best

    @staticmethod
    def toy(shut_b_official=None):
        """A small DROW: open groups in train, half-enclosed ones in test, one group split across train and val."""
        groups = [Group("open_a", "driving", 100, 0, {"train": 100}), Group("open_b", "driving", 100, 10, {"train": 100}),
                  Group("open_c", "driving", 50, 0, {"val": 50}), Group("open_d", "driving", 50, 5, {"train": 50}),
                  Group("shut_a", "driving", 50, 25, {"test": 50}),
                  Group("shut_b", "driving", 100, 60, shut_b_official or {"train": 60, "val": 40}),
                  Group("shut_c", "driving", 50, 30, {"test": 50}), Group("staged", "stationary", 100, 0, {"train": 100})]
        allowed = {g.name: ("train",) if g.kind != "driving" else SPLITS for g in groups}
        return groups, allowed, {"train": 400, "val": 100, "test": 100}

    def test_it_moves_nothing_when_the_official_split_already_fits(self):
        groups, allowed, _ = self.toy({"train": 100})
        targets = {"train": 450, "val": 50, "test": 100}
        assignment = solve_partition(groups, allowed, targets, size_tolerance=0.05, enclosed_share=None, share_tolerance=0.0)
        assert assignment == {g.name: max(g.official, key=g.official.get) for g in groups}

    def test_it_meets_the_share_at_the_fewest_scans_moved(self):
        groups, allowed, targets = self.toy()
        share = sum(g.enclosed for g in groups) / sum(g.annotated for g in groups)
        assignment = solve_partition(groups, allowed, targets, size_tolerance=0.1, enclosed_share=share, share_tolerance=0.1)
        sizes = {s: sum(g.annotated for g in groups if assignment[g.name] == s) for s in SPLITS}
        enclosed = {s: sum(g.enclosed for g in groups if assignment[g.name] == s) for s in SPLITS}
        assert all(abs(enclosed[s] - share * sizes[s]) <= 0.1 * sizes[s] + 1e-9 for s in SPLITS)
        moved = sum(g.annotated - g.official.get(assignment[g.name], 0) for g in groups)
        reference = self.brute_force(groups, allowed, targets, 0.1, share, 0.1)
        assert reference is not None and moved == reference

    def test_a_group_goes_only_where_it_is_allowed(self):
        groups, allowed, targets = self.toy()
        share = sum(g.enclosed for g in groups) / sum(g.annotated for g in groups)
        assignment = solve_partition(groups, allowed, targets, size_tolerance=0.1, enclosed_share=share, share_tolerance=0.1)
        assert assignment["staged"] == "train"

    def test_an_impossible_partition_is_refused(self):
        groups, allowed, targets = self.toy()
        with pytest.raises(ValueError):
            solve_partition(groups, allowed, targets, size_tolerance=0.0, enclosed_share=0.5, share_tolerance=0.0)


class TestTheClassBounds:
    """`balanced` (decided 2026-12-04): every split's share of each class held near DROW's overall share, as its share of
    enclosed scans is. `geometry-balanced` left walkers at 1.0% of val's labels and 3.3% of test's against 5.3% overall."""

    TOLERANCES = {"person": 0.05, "wheelchair": 0.05, "walker": 0.005}

    @staticmethod
    def toy():
        """The solver's toy with labels: a person per scan, a wheelchair per two, and walkers in three places only --
        none in the place the cheapest unconstrained answer moves into val, so the walker bound has to bite."""
        groups, allowed, targets = TestTheSolver.toy()
        walkers = {"open_b": 2, "shut_a": 2, "staged": 6}
        labelled = [replace(g, labels=dict(person=g.annotated, wheelchair=g.annotated // 2, walker=walkers.get(g.name, 0)))
                    for g in groups]
        totals = {c: sum(g.labels[c] for g in labelled) for c in CLASSES}
        shares = {c: totals[c] / sum(totals.values()) for c in CLASSES}
        return labelled, allowed, targets, shares

    @staticmethod
    def split_shares(groups, assignment):
        out = {}
        for s in SPLITS:
            counts = {c: sum(g.labels[c] for g in groups if assignment[g.name] == s) for c in CLASSES}
            out[s] = {c: counts[c] / sum(counts.values()) for c in CLASSES}
        return out

    def brute_force(self, groups, allowed, targets, shares):
        best = None
        for choice in itertools.product(*(allowed[g.name] for g in groups)):
            assignment = {g.name: c for g, c in zip(groups, choice)}
            sizes = {s: sum(g.annotated for g in groups if assignment[g.name] == s) for s in SPLITS}
            if any(abs(sizes[s] - targets[s]) > 0.1 * targets[s] for s in SPLITS) or any(sizes[s] == 0 for s in SPLITS):
                continue
            got = self.split_shares(groups, assignment)
            if any(abs(got[s][c] - shares[c]) > self.TOLERANCES[c] for s in SPLITS for c in CLASSES):
                continue
            cost = sum(g.annotated - g.official.get(assignment[g.name], 0) for g in groups)
            best = cost if best is None else min(best, cost)
        return best

    def test_the_bounds_are_the_owner_s(self):
        assert CLASS_TOLERANCES == {"person": 0.03, "wheelchair": 0.03, "walker": 0.02}

    def test_every_split_holds_every_class_within_its_bound_at_the_fewest_scans_moved(self):
        groups, allowed, targets, shares = self.toy()
        assignment = solve_partition(groups, allowed, targets, size_tolerance=0.1, enclosed_share=None, share_tolerance=0.0,
                                     class_shares=shares, class_tolerances=self.TOLERANCES)
        got = self.split_shares(groups, assignment)
        assert all(abs(got[s][c] - shares[c]) <= self.TOLERANCES[c] + 1e-9 for s in SPLITS for c in CLASSES)
        moved = sum(g.annotated - g.official.get(assignment[g.name], 0) for g in groups)
        reference = self.brute_force(groups, allowed, targets, shares)
        assert reference is not None and moved == reference

    def test_the_bound_bites_where_the_unconstrained_answer_breaks_it(self):
        groups, allowed, targets, shares = self.toy()
        free = solve_partition(groups, allowed, targets, size_tolerance=0.1, enclosed_share=None, share_tolerance=0.0)
        assert self.split_shares(groups, free)["val"]["walker"] < shares["walker"] - self.TOLERANCES["walker"]

    def test_class_bounds_nothing_can_meet_are_refused(self):
        groups, allowed, targets, shares = self.toy()
        with pytest.raises(ValueError):
            solve_partition(groups, allowed, targets, size_tolerance=0.1, enclosed_share=None, share_tolerance=0.0,
                            class_shares=shares, class_tolerances={c: 0.0 for c in CLASSES})


class TestTheLoader:
    @staticmethod
    def tree(root: Path) -> Path:
        for split, stems in (("train", ("run_x-b", "lunch_y")), ("val", ("run_x-a",)), ("test", ("run_z",))):
            (root / split).mkdir(parents=True)
            for stem in stems:
                (root / split / f"{stem}.csv").write_text("")
        return root

    def test_the_official_partition_is_each_split_s_own_directory(self, tmp_path):
        root = self.tree(tmp_path)
        assert sorted(Path(f).name for f in partition_files(root, "train", "official")) == ["lunch_y", "run_x-b"]

    def test_a_partition_finds_its_recordings_in_whichever_directory_holds_them(self, tmp_path):
        root = self.tree(tmp_path)
        table = {"mine": {"train": ["run_z", "lunch_y"], "val": [], "test": ["run_x-a", "run_x-b"]}}
        files = partition_files(root, "test", "mine", partitions=table)
        assert [Path(f).parent.name + "/" + Path(f).name for f in files] == ["val/run_x-a", "train/run_x-b"]
        assert [Path(f).name for f in partition_files(root, "train", "mine", partitions=table)] == ["run_z", "lunch_y"]

    def test_a_recording_the_table_names_and_the_disk_lacks_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            partition_files(self.tree(tmp_path), "train", "mine", partitions={"mine": {"train": ["gone"], "val": [], "test": []}})

    def test_an_unknown_partition_is_an_error(self, tmp_path):
        with pytest.raises(ValueError):
            partition_files(self.tree(tmp_path), "train", "nonsense")


class TestTheCommittedTables:
    @pytest.mark.parametrize("mode", ["geometry-balanced", "geometry-shifted", "balanced"])
    def test_every_recording_is_in_exactly_one_split_and_none_is_lost(self, mode):
        table = DROW_PARTITIONS[mode]
        stems = [s for split in SPLITS for s in table[split]]
        assert len(stems) == len(set(stems))
        assert set(stems) == {s for split in SPLITS for s in DROW_PARTITIONS["official"][split]}

    @pytest.mark.parametrize("mode", ["geometry-balanced", "geometry-shifted", "balanced"])
    def test_no_place_is_in_two_splits(self, mode):
        """Sister segments of one recording stay together -- the official val's leak is not carried over."""
        home = {}
        for split in SPLITS:
            for stem in DROW_PARTITIONS[mode][split]:
                assert home.setdefault(place(stem), split) == split, stem

    @pytest.mark.parametrize("mode", ["geometry-balanced", "geometry-shifted", "balanced"])
    def test_the_official_composition_is_kept(self, mode):
        table = DROW_PARTITIONS[mode]
        assert all(s in table["train"] for s in DROW_PARTITIONS["official"]["train"] if recording_type(s) != "driving")
        assert all(recording_type(s) == "driving" for split in ("val", "test") for s in table[split])

    def test_the_control_keeps_the_official_test(self):
        assert sorted(DROW_PARTITIONS["geometry-shifted"]["test"]) == sorted(DROW_PARTITIONS["official"]["test"])

    @pytest.mark.parametrize("mode", ["geometry-balanced", "geometry-shifted", "balanced"])
    def test_every_split_is_within_five_percent_of_the_official_size(self, mode):
        for split in SPLITS:
            official = SUMMARY["official"][split]["annotated"]
            assert abs(SUMMARY[mode][split]["annotated"] - official) <= 0.05 * official

    @pytest.mark.parametrize("mode", ["geometry-balanced", "balanced"])
    def test_the_balanced_splits_carry_the_overall_enclosed_share(self, mode):
        overall = sum(SUMMARY["official"][s]["enclosed"] for s in SPLITS) / sum(SUMMARY["official"][s]["annotated"] for s in SPLITS)
        for split in SPLITS:
            row = SUMMARY[mode][split]
            assert abs(row["enclosed"] / row["annotated"] - overall) <= 0.02 + 1e-9

    def test_balanced_carries_every_class_within_the_owner_s_bounds(self):
        overall = {c: sum(SUMMARY["official"][s]["labels"][c] for s in SPLITS) for c in CLASSES}
        shares = {c: overall[c] / sum(overall.values()) for c in CLASSES}
        for split in SPLITS:
            labels = SUMMARY["balanced"][split]["labels"]
            for c in CLASSES:
                assert abs(labels[c] / sum(labels.values()) - shares[c]) <= CLASS_TOLERANCES[c] + 1e-9, (split, c)

    def test_the_label_counts_are_drows_own(self):
        """Measured from the `.wp` / `.wc` / `.wa` files on 2026-12-04: 28,988 people, 22,020 wheelchairs, 2,847 walkers."""
        assert {c: sum(SUMMARY["official"][s]["labels"][c] for s in SPLITS) for c in CLASSES} == \
            {"person": 28988, "wheelchair": 22020, "walker": 2847}

    def test_the_control_stays_shifted(self):
        rows = SUMMARY["geometry-shifted"]
        assert rows["test"]["enclosed"] / rows["test"]["annotated"] > 0.6 > 0.2 > rows["train"]["enclosed"] / rows["train"]["annotated"]


class TestFewerPlaces:
    """Item 107's learning curve: official DROW with its training recordings cut to a share of their places, val and test
    untouched, so the curve says what the number of training places is worth and nothing else changes."""

    MODES = {"official-places-50": 0.50, "official-places-25": 0.25}

    @pytest.mark.parametrize("mode", list(MODES))
    def test_only_the_training_split_shrinks(self, mode):
        table, official = DROW_PARTITIONS[mode], DROW_PARTITIONS["official"]
        assert set(table["train"]) < set(official["train"])
        assert table["val"] == official["val"] and table["test"] == official["test"]

    @pytest.mark.parametrize("mode", list(MODES))
    def test_a_place_is_kept_whole_or_not_at_all(self, mode):
        kept = {place(s) for s in DROW_PARTITIONS[mode]["train"]}
        assert all(s in DROW_PARTITIONS[mode]["train"] for s in DROW_PARTITIONS["official"]["train"] if place(s) in kept)

    @pytest.mark.parametrize("mode,share", list(MODES.items()))
    def test_the_training_split_holds_about_its_share_of_the_annotated_scans(self, mode, share):
        """Somewhat under the share, by design: the lunch room is one place holding 15% of official train's scans, so
        kind by kind it is kept whole or dropped, and at half or a quarter of one place it is dropped."""
        kept = SUMMARY[mode]["train"]["annotated"] / SUMMARY["official"]["train"]["annotated"]
        assert 0.8 * share <= kept <= 1.1 * share

    def test_the_smaller_split_is_inside_the_larger(self):
        """Nested, so the curve compares a training set with a subset of itself rather than two different draws."""
        assert set(DROW_PARTITIONS["official-places-25"]["train"]) <= set(DROW_PARTITIONS["official-places-50"]["train"])

    def test_the_solver_s_prefix_rule(self):
        groups = [Group("a", "driving", 40, 0, {"train": 40}), Group("b", "driving", 30, 0, {"train": 30}),
                  Group("c", "driving", 30, 0, {"train": 30}), Group("big", "lunch", 100, 0, {"train": 100})]
        half = places_for(groups, 0.5, order={"driving": ["a", "b", "c"], "lunch": ["big"]})
        assert half == {"a"}, "a alone is 40 of 100 driving scans; adding b would overshoot 50 by more"
        assert places_for(groups, 0.75, order={"driving": ["a", "b", "c"], "lunch": ["big"]}) == {"a", "b", "big"}


class TestTheCutoutPathReadsThePartition:
    """Phase 2 trains DROW3's cutout through `train.py` and scores it through `evaluate.py`, so both have to load the
    partition they are given -- each used to read DROW's three directories whatever `--frog-mode` said."""

    class Stop(Exception):
        """Raised once the loader has asked for what the test checks, so nothing real loads."""

    @classmethod
    def fake(cls, calls, stop_after):
        def build(**kwargs):
            calls.append(kwargs)
            if len(calls) == stop_after:
                raise cls.Stop
            return SimpleNamespace()
        return build

    def test_train_py_loads_its_train_and_val_from_the_partition(self, monkeypatch):
        import takheliped.datasets
        import train
        calls = []
        monkeypatch.setattr(takheliped.datasets, "DROW_Dataset", self.fake(calls, stop_after=2))
        with pytest.raises(self.Stop):
            train._setup_datasets(SimpleNamespace(dataset="drow", frog_mode="geometry-balanced", train_split="train", val_split="val",
                                                  time_frame=1))
        assert [(c["split"], c["mode"]) for c in calls] == [("train", "geometry-balanced"), ("val", "geometry-balanced")]

    def test_evaluate_py_scores_the_partition_it_is_given(self, monkeypatch):
        import evaluate
        import takheliped.datasets
        calls = []
        monkeypatch.setattr(takheliped.datasets, "DROW_Dataset", self.fake(calls, stop_after=1))
        with pytest.raises(self.Stop):
            evaluate._load_dataset(SimpleNamespace(dataset="drow", split="test", frog_mode="geometry-balanced"))
        assert (calls[0]["split"], calls[0]["mode"]) == ("test", "geometry-balanced")

    def test_without_a_partition_both_read_the_official_one(self, monkeypatch):
        import evaluate
        import takheliped.datasets
        calls = []
        monkeypatch.setattr(takheliped.datasets, "DROW_Dataset", self.fake(calls, stop_after=1))
        with pytest.raises(self.Stop):
            evaluate._load_dataset(SimpleNamespace(dataset="drow", split="test"))
        assert calls[0]["mode"] == "official"

    def test_the_flag_offers_every_dataset_s_partitions(self):
        """Every partition the dataset classes read from disk. The densified partitions are not: TAKHeLiPeD's trainer
        builds each from its source by interpolating labels into the training split (`utils/densify_bursts.py`)."""
        import train
        from train_takheliped import DENSIFIED_FROM, SIXTH_SENSE
        assert (set(DROW.partitions) | set(FROG.partitions) | set(SIXTH_SENSE.partitions)) - set(DENSIFIED_FROM) == set(train.PARTITIONS)


class TestEachDatasetRefusesTheOther_sPartitions:
    def test_drow_refuses_a_frog_partition(self):
        with pytest.raises(ValueError):
            DROW.load("train", None, "transferred")

    def test_frog_refuses_a_drow_partition(self):
        with pytest.raises(ValueError):
            FROG.load("train", None, "geometry-balanced")
