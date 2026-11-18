"""Out-of-fold candidates for stage 3: `step2 --fold k --folds N` and `step3a --fold-stage2`.

Stage 3 learns from stage 2's candidates over the training split. Where stage 2 has memorised those recordings (JRDB:
95.60% AP on train, 71.11% on test) the memory trains against errors it never meets at test. With folds, each training
recording's candidates come from a stage 2 that never saw it. The memory also reads stage 2's decoder features, so the
network it is tested on must be one of the fold networks it trained on -- which these tests pin, along with the fold
bookkeeping that makes "never saw it" true.
"""
import gc
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from train_takheliped import (  # noqa: E402
    FrameSplit, build_parser, fold_order_problem, fold_recordings, out_of_fold_sequences, recording_bounds, train_memory,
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
                                          "--out-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="--fold-stage2"):
            train_memory(args)
