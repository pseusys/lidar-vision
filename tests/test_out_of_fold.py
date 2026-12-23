"""Out-of-fold candidates for stage 3: `step2 --fold k --folds N` and `step3a --fold-stage2`.

Stage 3 learns from stage 2's candidates over the training split. Where stage 2 has memorised those recordings (JRDB:
95.60% AP on train, 71.11% on test) the memory trains against errors it never meets at test. With folds, each training
recording's candidates come from a stage 2 that never saw it. The memory also reads stage 2's decoder features, so the
network it is tested on must be one of the fold networks it trained on -- which these tests pin, along with the fold
bookkeeping that makes "never saw it" true.
"""
import ast
import gc
import inspect
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train_takheliped import (  # noqa: E402
    DATASETS, FrameSplit, SequenceCandidates, Split, assign_folds, build_parser, fold_groups, fold_order_problem, fold_recordings,
    out_of_fold_sequences, out_of_fold_train, recording_bounds, train_memory, training_days, without_features,
)

LENGTHS = (3, 5, 2, 4)


def _split():
    """Four recordings of `LENGTHS` frames; frame `f`'s scan is filled with `f`, so a frame can be traced after filtering."""
    starts = np.concatenate([np.full(n, sum(LENGTHS[:i])) for i, n in enumerate(LENGTHS)])
    frames = len(starts)
    annotated = np.array([0, 2, 3, 7, 8, 10, 13])
    return FrameSplit(scans=np.repeat(np.arange(frames, dtype=np.float32)[:, None], 6, axis=1), poses=np.zeros((frames, 3), np.float32),
                      start=starts, annotated=annotated, people_polar=[np.array([[float(a), 0.0]]) for a in annotated],
                      people_xy=[np.array([[0.0, float(a)]]) for a in annotated], other_by_class=[() for _ in annotated],
                      time=np.arange(frames, dtype=np.float64))


class TestFoldRecordings:
    def test_fold_0_of_2_keeps_the_first_and_third_recordings(self):
        out = fold_recordings(_split(), 0, 2)
        np.testing.assert_array_equal(out.scans[:, 0], [0, 1, 2, 8, 9])            # recording 0 (frames 0-2), recording 2 (8-9)
        offsets, lengths = recording_bounds(out.start)
        np.testing.assert_array_equal(offsets, [0, 3])
        np.testing.assert_array_equal(lengths, [3, 2])

    def test_the_annotations_follow_their_frames(self):
        out = fold_recordings(_split(), 0, 2)
        np.testing.assert_array_equal(out.annotated, [0, 2, 3])                     # old frames 0, 2, 8 at their new places
        assert [float(p[0, 0]) for p in out.people_polar] == [0.0, 2.0, 8.0]
        assert [float(p[0, 1]) for p in out.people_xy] == [0.0, 2.0, 8.0]
        np.testing.assert_array_equal(out.scans[out.annotated, 0], [0, 2, 8])
        np.testing.assert_array_equal(out.time, [0, 1, 2, 8, 9])

    def test_the_folds_cover_every_recording_exactly_once(self):
        split = _split()
        kept = np.concatenate([fold_recordings(split, k, 2).scans[:, 0] for k in range(2)])
        np.testing.assert_array_equal(np.sort(kept), np.arange(len(split.scans)))
        annotated = np.concatenate([fold_recordings(split, k, 2).scans[fold_recordings(split, k, 2).annotated, 0] for k in range(2)])
        np.testing.assert_array_equal(np.sort(annotated), split.annotated)

    @pytest.mark.parametrize("fold, folds", [(2, 2), (-1, 2), (0, 1)])
    def test_an_impossible_fold_is_refused(self, fold, folds):
        with pytest.raises(ValueError):
            fold_recordings(_split(), fold, folds)


class _Recordings(list):
    """A list that can be watched with a weak reference, as a plain list cannot."""


def _loaders(*per_network):
    return [lambda seqs=seqs: _Recordings(seqs) for seqs in per_network]


class TestOutOfFoldSequences:
    def test_each_recording_takes_the_network_that_never_saw_it(self):
        a, b = ["a0", "a1", "a2", "a3"], ["b0", "b1", "b2", "b3"]       # a trained on recordings 0, 2; b on 1, 3
        assert out_of_fold_sequences(_loaders(a, b)) == ["b0", "a1", "b2", "a3"]

    def test_three_folds_still_never_use_the_recording_s_own_network(self):
        out = out_of_fold_sequences(_loaders(*([f"{k}{i}" for i in range(6)] for k in range(3))))
        assert all(not name.startswith(str(i % 3)) for i, name in enumerate(out))

    def test_networks_that_saw_different_recordings_are_refused(self):
        with pytest.raises(ValueError, match="recordings"):
            out_of_fold_sequences(_loaders(["a0", "a1"], ["b0", "b1", "b2"]))

    def test_one_network_s_candidates_are_alive_at_a_time(self):
        """DROW's training candidates are 1.7 GB a copy: the next network's load only once the last's are dropped."""
        alive = []

        def loader(prefix):
            def load():
                gc.collect()
                assert all(ref() is None for ref in alive), "the previous network's candidates are still alive"
                out = _Recordings(f"{prefix}{i}" for i in range(4))
                alive.append(weakref.ref(out))
                return out
            return load

        assert out_of_fold_sequences([loader("a"), loader("b")]) == ["b0", "a1", "b2", "a3"]


class TestTheFoldCheckpoints:
    def test_folds_given_in_order_pass(self):
        assert fold_order_problem([{"fold": "0", "folds": "2"}, {"fold": "1", "folds": "2"}]) is None

    def test_folds_given_out_of_order_are_named(self):
        assert "fold" in fold_order_problem([{"fold": "1", "folds": "2"}, {"fold": "0", "folds": "2"}])

    def test_a_checkpoint_trained_on_every_recording_is_named(self):
        assert fold_order_problem([{"fold": "0", "folds": "2"}, {"folds": "0"}]) is not None

    def test_a_count_that_disagrees_with_the_checkpoints_given_is_named(self):
        assert fold_order_problem([{"fold": "0", "folds": "3"}, {"fold": "1", "folds": "3"}]) is not None


class TestTheFlags:
    def test_step2_trains_on_every_recording_unless_asked(self):
        args = build_parser().parse_args(["step2"])
        assert args.fold == 0 and args.folds == 0

    def test_step3a_takes_the_fold_checkpoints_in_order(self):
        args = build_parser().parse_args(["step3a", "--stage2", "a.pth", "--fold-stage2", "a.pth", "b.pth"])
        assert [p.name for p in args.fold_stage2] == ["a.pth", "b.pth"]

    def test_step3a_refuses_a_test_network_it_never_trained_on_before_loading_anything(self, tmp_path):
        args = build_parser().parse_args(["step3a", "--stage2", "full.pth", "--fold-stage2", "a.pth", "b.pth",
                                          "--candidate-features", "--out-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="--fold-stage2"):
            train_memory(args)

    def test_step2_folds_by_index_and_trains_on_its_fold_unless_asked(self):
        args = build_parser().parse_args(["step2"])
        assert args.fold_by == "index" and args.hold_out is False

    def test_step3a_reads_the_decoder_features_only_when_asked(self):
        assert build_parser().parse_args(["step3a", "--stage2", "a.pth"]).candidate_features is False


class TestFoldGroups:
    """What a fold is drawn over: each recording alone, a physical recording (FROG's two training recordings are 54
    sequences), or a calendar day (DROW's staged scenarios, recorded minutes apart on one day)."""

    def test_by_index_every_recording_is_its_own(self):
        np.testing.assert_array_equal(fold_groups([np.zeros(2)] * 3, "index"), [0, 1, 2])

    def test_sequences_closer_than_the_recording_gap_are_one_recording(self):
        times = [np.array([0.0, 10.0]), np.array([12.0, 20.0]), np.array([5000.0, 5010.0]), np.array([5011.0, 5020.0])]
        np.testing.assert_array_equal(fold_groups(times, "recording"), [0, 0, 1, 1])

    def test_a_clock_that_restarts_starts_a_new_recording(self):
        """JRDB's and DROW's times count from each recording's first scan."""
        np.testing.assert_array_equal(fold_groups([np.array([0.0, 5.0]), np.array([0.0, 7.0])], "recording"), [0, 1])

    def test_by_day_the_dates_group_in_order(self):
        days = ["2015-11-24", "2015-11-24", "2015-11-25", "2015-11-26"]
        np.testing.assert_array_equal(fold_groups([np.zeros(1)] * 4, "day", days=days), [0, 0, 1, 2])

    def test_only_drow_has_dated_recordings(self):
        with pytest.raises(ValueError, match="DROW"):
            training_days(DATASETS["jrdb"], "official")

    def test_the_densified_partition_reads_official_s_days(self, monkeypatch):
        """`official-densified` is built in the loader from `official`, so it has no file table of its own: day folds
        on it must read official's recordings, in official's order, which densifying leaves as they are."""
        import train_takheliped
        asked = []
        monkeypatch.setattr(train_takheliped, "partition_files",
                            lambda path, split, mode: asked.append(mode) or ["x/2015-11-24-10-00-00.bag"])
        assert training_days(DATASETS["drow"], "official-densified") == ["2015-11-24"]
        assert asked == ["official"]


class TestAssignFolds:
    def test_by_index_the_recordings_alternate_as_the_first_jrdb_folds_did(self):
        np.testing.assert_array_equal(assign_folds(np.arange(5), 2, "index"), [0, 1, 0, 1, 0])

    def test_drow_s_days_balance_by_annotated_frames(self):
        """The split (2026-11-18): 2015-11-25 (8,962 annotated frames) against 11-24 and 11-26 together (3,384 and
        5,319) -- cutting the days in date order would have left 11-24's short staged files a fold of their own, 11% of
        the labelled people."""
        groups = np.repeat([0, 1, 2], [40, 15, 23])
        out = assign_folds(groups, 2, "day", weights=np.repeat([3384 / 40, 8962 / 15, 5319 / 23], [40, 15, 23]))
        assert len(set(out[groups == 1])) == 1 and set(out[groups == 0]) == set(out[groups == 2]) != set(out[groups == 1])

    def test_frog_s_two_recordings_one_fold_each(self):
        groups = np.repeat([0, 1], [29, 25])
        out = assign_folds(groups, 2, "recording", weights=np.repeat([50299 / 29, 56101 / 25], [29, 25]))
        assert len(set(out[:29])) == 1 and len(set(out[29:])) == 1 and set(out) == {0, 1}

    def test_a_group_never_straddles_two_folds(self):
        groups = np.repeat(np.arange(7), [3, 9, 1, 4, 4, 8, 2])
        out = assign_folds(groups, 3, "day", weights=np.ones(len(groups)))
        assert all(len(np.unique(out[groups == g])) == 1 for g in range(7)) and set(out) == {0, 1, 2}

    def test_groups_need_their_weights(self):
        with pytest.raises(ValueError, match="annotated"):
            assign_folds(np.repeat([0, 1], [5, 5]), 2, "day")

    def test_more_folds_than_groups_is_refused(self):
        with pytest.raises(ValueError, match="fold"):
            assign_folds(np.repeat([0, 1], [5, 5]), 3, "day", weights=np.ones(10))


class TestHoldOut:
    def test_holding_fold_0_of_2_out_trains_on_fold_1(self):
        np.testing.assert_array_equal(fold_recordings(_split(), 0, 2, hold_out=True).scans, fold_recordings(_split(), 1, 2).scans)

    def test_holding_one_of_four_out_keeps_the_other_three(self):
        out = fold_recordings(_split(), 1, 4, hold_out=True)                       # recording 1 is frames 3-7
        np.testing.assert_array_equal(out.scans[:, 0], [0, 1, 2, 8, 9, 10, 11, 12, 13])

    def test_each_recording_takes_the_network_that_held_its_fold_out(self):
        out = out_of_fold_sequences(_loaders(*([f"{k}{i}" for i in range(8)] for k in range(4))), hold_out=True)
        assert out == [f"{i % 4}{i}" for i in range(8)]

    def test_the_assignment_can_come_from_the_recordings_themselves(self):
        out = out_of_fold_sequences(_loaders(list("abcd"), list("ABCD")), assign=lambda seqs: np.array([0, 0, 1, 1]))
        assert out == ["A", "B", "c", "d"]

    def test_mixed_hold_out_readings_are_named(self):
        assert fold_order_problem([{"fold": "0", "folds": "2", "hold_out": "True"}, {"fold": "1", "folds": "2"}]) is not None

    def test_mixed_fold_units_are_named(self):
        assert fold_order_problem([{"fold": "0", "folds": "2", "fold_by": "day"}, {"fold": "1", "folds": "2"}]) is not None

    def test_checkpoints_from_before_the_flags_read_as_by_index_on_their_own_fold(self):
        assert fold_order_problem([{"fold": "0", "folds": "2"}, {"fold": "1", "folds": "2", "fold_by": "index", "hold_out": "False"}]) is None


def _candidates(frames=3, dim=5):
    rng = np.random.default_rng(0)
    data = SequenceCandidates(
        xy=rng.normal(size=(frames, 2, 2)), score=rng.random((frames, 2)), valid=np.ones((frames, 2), bool),
        target=np.zeros((frames, 2), bool), pose=np.zeros((frames, 3)), time=np.arange(frames, dtype=float),
        annotated=np.ones(frames, bool), gt_xy=np.zeros((frames, 1, 2)), gt_valid=np.ones((frames, 1), bool),
        gt_covered=np.zeros((frames, 1), bool), features=rng.normal(size=(frames, 2, dim)), free_range=np.ones((frames, 2)))
    return Split(data, np.array([0]), np.array([frames]), np.full(frames, 0.1))


class TestTheTrainingSplitOutOfFold:
    """The training split as the memory trains on it, loaded by one function, so a reading of what the memory saw in
    training (`memory_ranking.py --split train`) loads the same candidates training did."""

    @staticmethod
    def _checkpoints(tmp_path, order=(0, 1)):
        import torch
        paths = []
        for k in order:
            paths.append(tmp_path / f"fold{k}.pth")
            torch.save({"args": {"folds": "2", "fold": str(k)}}, paths[-1])
        return paths

    def test_each_recording_comes_from_the_network_that_never_saw_it(self, tmp_path, monkeypatch):
        def load(split, limit, stage2, *rest):
            return [SimpleNamespace(name=f"{Path(stage2).stem}.{i}", time=np.arange(3.0) + 100 * i, annotated=np.ones(3, bool))
                    for i in range(4)]

        monkeypatch.setattr(train_takheliped, "load_sequences", load)
        monkeypatch.setattr(train_takheliped, "pack", lambda seqs, spec: [s.name for s in seqs])
        split, by, hold_out = out_of_fold_train(self._checkpoints(tmp_path), 0, "cpu", "official", DATASETS["sixth-sense"], False)
        assert split == ["fold1.0", "fold0.1", "fold1.2", "fold0.3"] and (by, hold_out) == ("index", False)

    def test_fold_checkpoints_out_of_order_are_refused(self, tmp_path):
        with pytest.raises(SystemExit, match="fold order"):
            out_of_fold_train(self._checkpoints(tmp_path, (1, 0)), 0, "cpu", "official", DATASETS["sixth-sense"], False)

    def test_training_loads_its_split_this_way(self):
        assert "out_of_fold_train(" in inspect.getsource(train_memory)


class TestWithoutFeatures:
    """The memory read only each candidate's score and place, so any stage 2 can serve at test (`CHANGELOG.md`, 2026-11-20)."""

    def test_the_features_go_and_nothing_else_moves(self):
        split = _candidates()
        out = without_features(split)
        assert out.data.features.shape == (3, 2, 0)
        for name in ("xy", "score", "valid", "pose", "time", "gt_xy"):
            np.testing.assert_array_equal(getattr(out.data, name), getattr(split.data, name))
        assert split.data.features.shape == (3, 2, 5)

    def test_without_them_the_test_network_need_not_be_a_fold_network(self, tmp_path):
        args = build_parser().parse_args(["step3a", "--stage2", str(tmp_path / "full.pth"), "--fold-stage2", "a.pth", "b.pth",
                                          "--no-candidate-features", "--out-dir", str(tmp_path)])
        with pytest.raises(FileNotFoundError):                                     # past the refusal, at the first file read
            train_memory(args)

    @pytest.mark.parametrize("fn", ["train_memory", "score_checkpoint"])
    def test_every_path_that_builds_the_memory_strips_them_under_the_flag(self, fn):
        tree = ast.parse(inspect.getsource(getattr(train_takheliped, fn)))
        guarded = [n for n in ast.walk(tree) if isinstance(n, (ast.If, ast.IfExp, ast.DictComp)) and "candidate_features" in ast.unparse(n)
                   and "without_features" in ast.unparse(n)]
        assert guarded, f"{fn} does not strip the features of a featureless memory"
