"""`utils/memory_ranking.py`: where the memory's ranking goes wrong -- first on Sixth-Sense's crop, then on any dataset.

The rules it must keep: a candidate is on a person by a one-to-one pairing within the match radius that ignores scores,
so both rankings are judged against the same truth; the head of a ranking is its top k, ties kept in candidate order;
a label gap needs the same source to have labelled someone at that room position both before and after, within the
motion gate, in the same recording; and a profile counts each candidate once in every category it is read by.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import memory_ranking  # noqa: E402
from memory_ranking import (band, by_category, columns, gap_split, head, head_precision, label_gap, load_table,  # noqa: E402
                                 match_candidates, moved, person_precision, profile, ranked_ap, room_cells, save_table,
                                 share_k, window_bearing_deg)


class TestMatchCandidates:
    def test_a_label_takes_its_nearest_candidate_and_the_other_is_beside_it(self):
        matched, beside = match_candidates(np.array([[0.0, 2.0], [0.0, 2.6]]), np.array([[0.0, 2.05]]))
        assert matched.tolist() == [True, False] and beside.tolist() == [False, True]

    def test_a_candidate_far_from_every_label_is_on_no_one(self):
        matched, beside = match_candidates(np.array([[3.0, 3.0]]), np.array([[0.0, 2.0]]))
        assert matched.tolist() == [False] and beside.tolist() == [False]

    def test_no_labels(self):
        matched, beside = match_candidates(np.array([[0.0, 2.0]]), np.zeros((0, 2)))
        assert matched.tolist() == [False] and beside.tolist() == [False]


class TestHead:
    def test_a_share_of_the_labels_is_a_whole_number_of_candidates(self):
        assert [share_k(s, 2902) for s in (0.1, 0.25, 1.0)] == [290, 726, 2902]

    def test_the_top_k_by_score_ties_in_candidate_order(self):
        assert head(np.array([0.2, 0.9, 0.5, 0.5]), 2).tolist() == [False, True, True, False]

    def test_precision_among_the_top_share_of_the_labels(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        matched = np.array([True, False, True, True])
        assert head_precision(scores, matched, n_labels=4, shares=(0.5, 1.0)) == {0.5: 0.5, 1.0: 0.75}

    def test_what_moves_between_two_heads(self):
        before, after = np.array([0.9, 0.8, 0.1, 0.2]), np.array([0.1, 0.8, 0.9, 0.2])
        matched = np.array([True, True, False, False])
        lifted_fp, dropped_tp = moved(before, after, matched, k=2)
        assert lifted_fp.tolist() == [False, False, True, False] and dropped_tp.tolist() == [True, False, False, False]


class TestLabelGap:
    PERIOD = 0.1

    def gap(self, label_frames, label_xy, frame=10, xy=(0.0, 2.0), recordings=None, window=10):
        labels_rec = np.zeros(len(label_frames), int) if recordings is None else np.asarray(recordings)
        return label_gap(np.array([xy]), np.array([frame]), np.array([0]), np.asarray(label_xy, float).reshape(-1, 2),
                         np.asarray(label_frames), labels_rec, window, self.PERIOD)[0]

    def test_labelled_before_and_after_is_a_gap(self):
        assert self.gap([8, 12], [(0.0, 2.0), (0.1, 2.0)])

    def test_labelled_only_before_is_not(self):
        assert not self.gap([7, 8], [(0.0, 2.0), (0.0, 2.0)])

    def test_a_label_beyond_the_motion_gate_does_not_count(self):
        # One frame away at 0.1 s: the gate is 0.5 m plus 1.5 m/s over 0.1 s, 0.65 m.
        assert not self.gap([9, 11], [(0.0, 2.0), (0.0, 3.0)])

    def test_the_gate_widens_with_the_frames_between(self):
        # Ten frames, 1 s: the gate is 2.0 m.
        assert self.gap([0, 20], [(0.0, 2.0), (0.0, 3.8)], window=10)

    def test_another_recording_does_not_bracket(self):
        assert not self.gap([8, 12], [(0.0, 2.0), (0.0, 2.0)], recordings=[0, 1])

    def test_outside_the_window_does_not_bracket(self):
        assert not self.gap([8, 25], [(0.0, 2.0), (0.0, 2.0)], window=10)


class TestBands:
    def test_bands_by_edges(self):
        assert [band(v, (1.0, 3.0)) for v in (0.5, 1.0, 2.0, 7.0)] == ["<1", "1-3", "1-3", ">=3"]

    def test_window_bearing_is_the_angle_off_the_crop_axis(self):
        np.testing.assert_allclose(window_bearing_deg(np.array([[0.0, 2.0], [-2.0, 2.0], [2.0, 2.0]])), [0.0, 45.0, 45.0])


class TestRoomCells:
    def test_points_are_counted_by_room_cell_largest_first_per_recording(self):
        world = np.array([[0.1, 0.1], [0.2, 0.3], [2.1, 2.2], [0.1, 0.1]])
        out = room_cells(world, np.array([0, 0, 0, 1]), cell_m=0.5, top=2)
        assert out["cells"] == 3 and out["top"][0] == dict(recording=0, x=0.25, y=0.25, n=2)
        assert out["top_share"] == 0.75


class TestProfile:
    def test_each_category_is_a_share_of_the_set_beside_the_base_rate(self):
        table = {"window": np.array(["edge", "centre", "edge", "centre"]), "range": np.array(["<1", "<1", ">=3", ">=3"])}
        chosen, base = np.array([True, True, False, False]), np.ones(4, bool)
        out = profile(table, chosen, base)
        assert out["n"] == 2 and out["base_n"] == 4
        assert out["window"]["edge"] == {"share": 0.5, "base": 0.5}
        assert out["range"]["<1"] == {"share": 1.0, "base": 0.5} and out["range"][">=3"] == {"share": 0.0, "base": 0.5}

    def test_an_empty_set_has_no_shares(self):
        out = profile({"window": np.array(["edge"])}, np.array([False]), np.array([True]))
        assert out["n"] == 0 and np.isnan(out["window"]["edge"]["share"])


class TestByCategory:
    def test_each_category_gets_its_precision_and_each_ranking_s_mean_score_of_its_people_and_false_positives(self):
        values = np.array(["old", "old", "young", "young", "young"])
        matched = np.array([True, False, False, True, True])
        out = by_category(values, matched, dict(stage2=np.array([0.9, 0.7, 0.2, 0.4, 0.6]),
                                                whole=np.array([0.5, 0.8, 0.1, 0.3, 0.3])))
        assert out["old"]["n"] == 2 and out["old"]["precision"] == 0.5
        assert out["old"]["stage2"] == dict(person=0.9, false_positive=0.7)
        assert out["old"]["whole"] == dict(person=0.5, false_positive=0.8)
        assert out["young"]["n"] == 3 and out["young"]["precision"] == pytest.approx(2 / 3)
        assert out["young"]["stage2"]["person"] == pytest.approx(0.5)

    def test_a_category_without_false_positives_has_no_mean_for_them(self):
        out = by_category(np.array(["a"]), np.array([True]), dict(stage2=np.array([0.4])))
        assert out["a"]["stage2"]["person"] == 0.4 and np.isnan(out["a"]["stage2"]["false_positive"])


class TestGapSplit:
    S2 = np.array([0.9, 0.8, 0.7, 0.6])
    SM = np.array([0.85, 0.9, 0.8, 0.7])
    MATCHED = np.array([True, False, True, False])

    def test_each_person_s_precision_at_its_own_rank(self):
        prec = person_precision(np.array([0.9, 0.8, 0.7]), np.array([True, False, True]))
        np.testing.assert_allclose(prec[[0, 2]], [1.0, 2 / 3])
        assert ranked_ap(np.array([0.9, 0.8, 0.7]), np.array([True, False, True]), n_labels=3) == pytest.approx((1 + 2 / 3) / 3)

    def test_the_people_s_parts_add_up_to_the_gap(self):
        table = {"slot_age": np.array(["old", "old", "young", "young"])}
        out = gap_split(self.S2, self.SM, self.MATCHED, 2, table)
        total = ranked_ap(self.SM, self.MATCHED, 2) - ranked_ap(self.S2, self.MATCHED, 2)
        assert out["gap"] == pytest.approx(total)
        assert sum(v["gap"] for v in out["people"]["slot_age"].values()) == pytest.approx(total)

    def test_without_the_false_positive_the_memory_lifted_the_gap_closes(self):
        # The memory lifts candidate 1, a false positive, above both people; without it the two rankings agree on order.
        table = {"slot_age": np.array(["old", "old", "young", "young"])}
        out = gap_split(self.S2, self.SM, self.MATCHED, 2, table)
        assert out["without_false_positives"]["slot_age"]["old"]["gap"] == pytest.approx(0.0)
        assert out["without_false_positives"]["slot_age"]["old"]["n"] == 1


class TestColumns:
    def cand(self):
        return dict(xy=np.array([[0.0, 2.0], [-2.0, 2.0]]), matched=np.array([True, False]), beside=np.array([False, False]),
                    age=np.array([0.5, np.nan]), gap=np.array([False, True]))

    def test_the_crop_is_read_by_its_window(self):
        table = columns(self.cand(), dict(dataset="sixth-sense"))
        assert table["window"].tolist() == ["<16", ">=24"] and table["label_gap"].tolist() == ["n/a", "in a gap"]

    def test_the_circle_has_no_window(self):
        assert "window" not in columns(self.cand(), dict(dataset="sixth-sense-circle"))

    @pytest.mark.parametrize("dataset", ["sixth-sense-window", "sixth-sense-window-tracker"])
    def test_the_window_view_is_read_inside_it_and_its_candidates_have_no_crop_bearing(self, dataset):
        """Its candidates sit in the sensor's frame, not the crop's, so a bearing off the crop's axis means nothing."""
        assert "window" not in columns(self.cand(), dict(dataset=dataset))


class TestTheWindowView:
    """The memory trained on the full circle is read inside the camera's window by `evaluate`, so the same ranking
    split reads it there -- where it loses -- on both label sources."""

    ARGS = ["--stage2", "s.pth", "--memory", "m.pth", "--out", "x.json"]

    @pytest.mark.parametrize("dataset", ["sixth-sense-window", "sixth-sense-window-tracker"])
    def test_it_replays_the_window_view(self, monkeypatch, dataset):
        seen = {}

        def replay(args):
            seen["dataset"] = args.dataset
            raise RuntimeError("stop")

        monkeypatch.setattr(memory_ranking, "replay", replay)
        with pytest.raises(RuntimeError, match="stop"):
            memory_ranking.main([*self.ARGS, "--dataset", dataset])
        assert seen["dataset"] == dataset

    def test_the_other_source_is_refused_there(self, capsys):
        """The other source's labels are placed from the crop, in the crop's frame; the window view's sit in the sensor's."""
        with pytest.raises(SystemExit):
            memory_ranking.main([*self.ARGS, "--dataset", "sixth-sense-window", "--other-labels", "sensor"])
        assert "crop's frame" in capsys.readouterr().err


class TestTheTrainingSplit:
    """Whether training ever shows the memory what loses it at test is read on the training recordings themselves."""

    ARGS = ["--stage2", "s.pth", "--memory", "m.pth", "--out", "x.json"]

    def test_it_replays_the_training_split(self, monkeypatch):
        seen = {}

        def replay(args):
            seen["split"] = args.split
            raise RuntimeError("stop")

        monkeypatch.setattr(memory_ranking, "replay", replay)
        with pytest.raises(RuntimeError, match="stop"):
            memory_ranking.main([*self.ARGS, "--dataset", "sixth-sense-window", "--split", "train"])
        assert seen["split"] == "train"

    def test_the_fold_networks_are_read_back_from_the_memory_s_stored_arguments(self):
        """A checkpoint stores its arguments as strings: the list of paths comes back as its repr."""
        stored = {"fold_stage2": "[WindowsPath('C:/r/fold0_s1/step2.pth'), WindowsPath('C:/r/fold1_s1/step2.pth')]"}
        assert memory_ranking.fold_networks(stored) == [Path("C:/r/fold0_s1/step2.pth"), Path("C:/r/fold1_s1/step2.pth")]
        assert memory_ranking.fold_networks({"fold_stage2": "[PosixPath('/r/fold0/s.pth')]"}) == [Path("/r/fold0/s.pth")]

    @pytest.mark.parametrize("stored", [{}, {"fold_stage2": None}, {"fold_stage2": "None"}])
    def test_a_memory_trained_without_folds_has_none(self, stored):
        assert memory_ranking.fold_networks(stored) == []


class TestByRecording:
    """Recording by recording, the candidates the memory scores at 1-3 m on slots of 5 s or more: their share on a
    person, and the false positives on no one that stage 2 scores as a person -- per 1,000 frames, so a long recording
    and a short one compare -- with both rankings' scores of them, and the memory's ranked-AP gap per recording."""

    def table(self):
        cand = dict(recording=np.array([0, 0, 0, 0, 1, 1]),
                    xy=np.array([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0], [0.0, 0.5], [0.0, 2.0], [0.0, 4.0]]),
                    age=np.array([6.0, 6.0, 6.0, 6.0, 2.0, 6.0]),
                    matched=np.array([True, False, False, False, False, False]),
                    beside=np.array([False, False, True, False, False, False]),
                    s2=np.array([0.9, 0.8, 0.7, 0.9, 0.9, 0.9]),
                    sm=np.array([0.8, 0.85, 0.5, 0.1, 0.9, 0.9]))
        meta = dict(recordings=["a", "b"], frames_by_recording=[2000, 500], labels_by_recording=[1, 0])
        return cand, meta

    def test_the_old_slots_near_the_sensor_by_recording(self):
        a = memory_ranking.by_recording(*self.table())[0]
        assert (a["recording"], a["frames"], a["labels"]) == ("a", 2000, 1)
        assert a["old_slot"]["n"] == 3 and a["old_slot"]["precision"] == pytest.approx(1 / 3)
        assert a["old_slot"]["person"] == dict(n=1, stage2=pytest.approx(0.9), whole=pytest.approx(0.8))

    def test_a_false_positive_beside_a_person_is_not_a_fixed_object(self):
        fp = memory_ranking.by_recording(*self.table())[0]["old_slot"]["fp_on_no_one"]
        assert fp["n"] == 1 and fp["stage2"] == pytest.approx(0.8) and fp["whole"] == pytest.approx(0.85)

    def test_person_like_false_positives_are_counted_per_thousand_frames(self):
        rows = memory_ranking.by_recording(*self.table())
        assert rows[0]["old_slot"]["person_like"] == dict(n=1, per_1000_frames=pytest.approx(0.5), stage2=pytest.approx(0.8),
                                                          whole=pytest.approx(0.85))
        assert rows[1]["old_slot"]["person_like"]["n"] == 0 and rows[1]["old_slot"]["person_like"]["per_1000_frames"] == 0.0

    def test_the_memory_s_gap_is_read_per_recording(self):
        rows = memory_ranking.by_recording(*self.table())
        assert rows[0]["ranked_ap"] == dict(stage2=pytest.approx(1.0), whole=pytest.approx(0.5), gap=pytest.approx(-0.5))

    def test_a_recording_without_labels_has_no_ap(self):
        rows = memory_ranking.by_recording(*self.table())
        assert np.isnan(rows[1]["ranked_ap"]["stage2"]) and rows[1]["old_slot"]["n"] == 0

    def test_the_whole_split_closes_the_list(self):
        whole = memory_ranking.by_recording(*self.table())[-1]
        assert (whole["recording"], whole["frames"], whole["labels"]) == ("all", 2500, 1)
        assert whole["old_slot"]["person_like"]["per_1000_frames"] == pytest.approx(0.4)

    def test_a_table_without_recordings_is_read_without_it(self):
        cand, meta = self.table()
        del meta["recordings"]
        assert memory_ranking.by_recording(cand, meta) is None


class TestTable:
    def test_the_candidate_table_and_its_reading_s_facts_round_trip(self, tmp_path):
        cand = dict(s2=np.array([0.1, 0.2]), world=np.zeros((2, 2)), matched=np.array([True, False]))
        meta = dict(labels=3, ap=dict(stage2=0.4, whole=0.3), other_labels=None)
        save_table(tmp_path / "t.npz", cand, meta)
        back, meta_back = load_table(tmp_path / "t.npz")
        assert set(back) == set(cand) and meta_back == meta
        for name in cand:
            np.testing.assert_array_equal(back[name], cand[name])
            assert back[name].dtype == cand[name].dtype


@pytest.mark.parametrize("k", [0, 3])
def test_head_handles_the_edges(k):
    assert head(np.array([0.1, 0.2, 0.3]), k).sum() == k


class TestAnyDataset:
    """The same reading on DROW, FROG and JRDB (decided 2026-12-04): whether their memories also read an old slot as a
    person): their lasers do not pan, so there is no camera window to place a candidate in, no second label source, and
    their recordings are named by their place in the split."""

    ARGS = ["--stage2", "s.pth", "--memory", "m.pth", "--out", "x.json"]

    @pytest.mark.parametrize("dataset", ["drow", "frog", "jrdb"])
    def test_it_replays_any_dataset(self, monkeypatch, dataset):
        seen = {}

        def replay(args):
            seen["dataset"], seen["partition"] = args.dataset, args.frog_mode
            raise RuntimeError("stop")

        monkeypatch.setattr(memory_ranking, "replay", replay)
        with pytest.raises(RuntimeError, match="stop"):
            memory_ranking.main([*self.ARGS, "--dataset", dataset, "--frog-mode", "official-densified" if dataset == "drow" else "official"])
        assert seen["dataset"] == dataset

    @pytest.mark.parametrize("dataset", ["drow", "frog", "jrdb"])
    def test_a_fixed_laser_has_no_window(self, dataset):
        table = columns(TestColumns().cand(), dict(dataset=dataset))
        assert "window" not in table and {"range", "slot_age", "where", "label_gap"} <= set(table)

    @pytest.mark.parametrize("dataset", ["drow", "frog", "jrdb"])
    def test_the_other_label_source_is_sixth_sense_s_alone(self, capsys, dataset):
        with pytest.raises(SystemExit):
            memory_ranking.main([*self.ARGS, "--dataset", dataset, "--other-labels", "sensor"])
        assert "Sixth-Sense" in capsys.readouterr().err

    def test_recordings_elsewhere_are_named_by_their_place_in_the_split(self):
        assert memory_ranking.recording_names("drow", "official-densified", "test", 3) == ["recording 0", "recording 1", "recording 2"]

    @pytest.mark.parametrize("dataset, partition", [("sixth-sense", "official"), ("sixth-sense-circle", "official-stall-unscored"),
                                                    ("sixth-sense-window", "balanced")])
    def test_sixth_sense_s_recordings_keep_their_names(self, dataset, partition):
        from takheliped.datasets.sixth_sense_dataset import recordings_of
        names = list(recordings_of(partition, "test"))
        assert memory_ranking.recording_names(dataset, partition, "test", len(names)) == names

    def test_a_sixth_sense_split_holding_other_recordings_is_refused(self):
        with pytest.raises(SystemExit, match="recordings"):
            memory_ranking.recording_names("sixth-sense", "official", "test", 2)
