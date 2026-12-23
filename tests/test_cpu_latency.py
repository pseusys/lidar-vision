"""The statistics and the choices behind `utils/cpu_latency.py`.

`AGENTS.md` rule 2b makes speed half of every accuracy answer, and the speed table in `memory/performance-log.md` could not
honour it: its CPU rows were taken around 2026-09-10 by a different script than the one that timed this detector, at an unstated
thread count and with no percentile. It satisfied its own stated rule -- one machine -- while breaking the one it needed, one
protocol. So every row is re-timed together, and what gets reported is what a deployment feels: the median, the tail, and the
share of the frame period each consumes.

The timing loop itself is exercised against real processes by the script's own smoke run on each dataset's scans; what is
pinned here is the arithmetic that turns a list of per-frame durations into a row, and the choices of which network, which
clock and which file -- because that is where a wrong answer would be quiet. One already was: the FROG sweep of 2026-10-11
built DR-SPAAM through its default constructor, five scans and untrained weights, while its write-up said ten.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))
sys.path.insert(0, str(Path(__file__).parent.parent / "library"))

import cpu_latency  # noqa: E402
from cpu_latency import (FRAMES, PERIOD_MS, TABLES, WARMUP, build, default_out, load_rows, markdown, merge,  # noqa: E402
                         network_input, partial_of, pending, per_frame_total, refuse, run, save, streaming_step, summarise,
                         takheliped_row, total_of)

FROG = PERIOD_MS["frog"]


class TestSummarise:
    def test_the_median_is_the_middle_not_the_mean(self):
        row = summarise([1.0, 1.0, 1.0, 1.0, 100.0], FROG)

        assert row["median"] == 1.0
        assert row["mean"] == pytest.approx(20.8)

    def test_the_tail_is_reported_because_the_median_hides_it(self):
        durations = [10.0] * 95 + [40.0] * 5

        row = summarise(durations, FROG)

        assert row["median"] == 10.0
        assert row["p99"] == 40.0

    def test_p99_is_the_value_99_percent_of_frames_come_in_under(self):
        """So a single slow frame in a hundred is the maximum, not the 99th percentile -- it must not set the tail alone."""
        assert summarise([10.0] * 99 + [40.0], FROG)["p99"] == 10.0
        assert summarise([10.0] * 90 + [40.0] * 10, FROG)["p99"] == 40.0

    def test_the_budget_share_is_against_the_frame_period_it_is_handed(self):
        row = summarise([FROG / 2] * 10, FROG)

        assert row["budget_median"] == pytest.approx(0.5)
        assert row["budget_p99"] == pytest.approx(0.5)

    def test_a_detector_over_budget_is_reported_as_over_rather_than_clipped(self):
        row = summarise([FROG * 3] * 10, FROG)

        assert row["budget_median"] == pytest.approx(3.0)

    def test_the_frame_count_travels_with_the_row(self):
        assert summarise([1.0, 2.0, 3.0], FROG)["frames"] == 3

    def test_no_timings_is_an_empty_row_rather_than_a_crash(self):
        row = summarise([], FROG)

        assert row["frames"] == 0
        assert row["median"] is None
        assert row["budget_median"] is None


class TestEachDatasetsOwnClock:
    """The budget is each laser's real period: a DROW frame has three times FROG's to spend."""

    def test_frogs_period_is_its_real_one_not_the_stamped_median(self):
        """40 Hz, settled by measurement: the median stamped interval said 26.2 Hz and made every budget 1.53x too generous."""
        assert PERIOD_MS["frog"] == pytest.approx(25.0, abs=0.1)

    def test_drow_and_jrdb_read_their_lasers_rates(self):
        assert PERIOD_MS["drow"] == pytest.approx(78.74, abs=0.01)
        assert PERIOD_MS["jrdb"] == pytest.approx(66.71, abs=0.01)

    def test_the_rates_are_the_ones_the_training_specs_measured(self):
        from train_takheliped import DROW, FROG as FROG_SPEC, JRDB, SIXTH_SENSE

        for spec in (FROG_SPEC, DROW, JRDB, SIXTH_SENSE):
            assert PERIOD_MS[spec.name] == pytest.approx(1000.0 / spec.rate_hz)

    def test_sixth_sense_reads_its_fused_scans_10_hz(self):
        assert PERIOD_MS["sixth-sense"] == pytest.approx(100.0)

    def test_jrdb_times_the_900_scans_its_longest_test_recording_holds(self):
        """901 scans, as this project's own sweep read it; the others have 2,000 to spare -- Sixth-Sense's one test
        recording 8,335."""
        assert FRAMES == {"frog": 2000, "drow": 2000, "jrdb": 900, "sixth-sense": 2000}

    def test_a_drow_row_is_charged_against_drows_period(self):
        assert summarise([PERIOD_MS["drow"]] * 4, PERIOD_MS["drow"])["budget_p99"] == pytest.approx(1.0)


class TestTheGpuIsWarmedLonger:
    def test_the_gpu_warms_up_longer_than_the_cpu(self):
        """ROCm compiles its kernels on first use, so the first frames on the GPU time the compiler, not the detector."""
        assert WARMUP["gpu"] >= 20 > WARMUP["cpu"]

    def test_the_cpu_warm_up_is_the_published_tables_five(self):
        assert WARMUP["cpu"] == 5


class TestEveryRunHasItsOwnFile:
    """`tracking_baselines.py latency` names its file from the device and threads alone and silently overwrote a sweep."""

    def test_dataset_device_and_threads_are_all_in_the_name(self):
        assert default_out("drow", "gpu", 4).name == "latency_drow_gpu_t4.json"

    def test_no_two_runs_share_a_file(self):
        names = {default_out(d, v, t) for d in PERIOD_MS for v in ("cpu", "gpu") for t in (1, 4)}

        assert len(names) == len(PERIOD_MS) * 2 * 2

    def test_the_published_frog_table_is_not_overwritten(self):
        assert default_out("frog", "cpu", 4).name != "cpu_latency.json"


class TestOurRowJoinsOnlyTheTableItWasTimedFor:
    def test_frog_on_the_cpu_takes_it(self, monkeypatch, tmp_path):
        source = tmp_path / "latency_cpu_t4.json"
        source.write_text('{"frames": 2000, "stage2": {"median": 8.0, "p99": 9.0, "mean": 8.1}, '
                          '"total": {"median": 15.9, "p99": 18.7, "mean": 16.0}}')
        monkeypatch.setattr(cpu_latency, "TAKHELIPED_LATENCY", source)

        assert takheliped_row("frog", "cpu")["total"]["median"] == 15.9

    @pytest.mark.parametrize("dataset, device", [("frog", "gpu"), ("drow", "cpu"), ("jrdb", "cpu"), ("drow", "gpu")])
    def test_no_other_table_takes_a_frog_cpu_row(self, dataset, device):
        assert takheliped_row(dataset, device) is None

    def test_a_measurement_named_for_this_run_replaces_the_published_one(self, monkeypatch, tmp_path):
        published, fresh = tmp_path / "published.json", tmp_path / "fresh.json"
        row = '{"frames": 2000, "total": {"median": %s, "p99": 22.0, "mean": 19.3}}'
        published.write_text(row % 19.15)
        fresh.write_text(row % 12.23)
        monkeypatch.setattr(cpu_latency, "TAKHELIPED_LATENCY", published)

        assert takheliped_row("frog", "cpu", fresh)["total"]["median"] == 12.23

    def test_a_named_measurement_that_is_missing_fails_instead_of_dropping_the_row(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            takheliped_row("frog", "cpu", tmp_path / "never_written.json")


class TestWhatEachTableTimes:
    """A dataset's table times the detectors with an accuracy cell on it, and a CPU-only one is refused on the GPU."""

    def test_drow_times_its_third_party_cells(self):
        assert set(TABLES["drow"]) == {"lfe_peaks", "lfe_ppn", "drow", "drspaam_stream", "drspaam"}

    def test_jrdb_times_the_cutout_detectors_and_lfe_trained_on_it(self):
        assert set(TABLES["jrdb"]) == {"lfe_peaks", "lfe_ppn", "drow", "drspaam_stream", "drspaam"}

    def test_sixth_sense_times_every_third_party_trained_on_it(self):
        assert set(TABLES["sixth-sense"]) == {"lfe_peaks", "lfe_ppn", "drow", "drspaam_stream", "drspaam"}

    def test_every_table_times_dr_spaam_as_published_and_as_windowed(self):
        assert all({"drspaam", "drspaam_stream"} <= set(detectors) for detectors in TABLES.values())

    def test_a_detector_with_no_cell_on_a_dataset_is_refused_before_anything_runs(self):
        with pytest.raises(ValueError, match="spacetime_cnn"):
            refuse(["drow", "spacetime_cnn"], "jrdb")

    def test_a_valid_request_passes(self):
        refuse(["drow", "drspaam_stream", "lfe_ppn"], "drow")


class TestWhichNetworkIsTimed:
    """Each key builds the network whose accuracy sits in the cell, not a default-constructed stand-in."""

    @pytest.fixture
    def calls(self, monkeypatch):
        from takheliped.detectors import architectures

        seen = []

        class Published:
            num_scans = 10

            def to(self, device):
                seen.append(("to", str(device)))
                return self

            def eval(self):
                return self

        monkeypatch.setattr(architectures.DrSpaamDetector, "load_published",
                            classmethod(lambda cls, *a, **k: seen.append("load_published") or Published()))
        return seen

    @pytest.mark.parametrize("name", ["drspaam", "drspaam_stream"])
    def test_dr_spaam_is_the_released_ten_scan_network(self, calls, name):
        net = build(name, "frog", "cpu")

        assert "load_published" in calls
        assert net.num_scans == 10

    def test_jrdb_times_the_drow3_retrained_on_it(self, monkeypatch):
        import evaluate

        seen = {}

        class Retrained:
            def to(self, device):
                return self

            def eval(self):
                return self

        monkeypatch.setattr(evaluate, "load_network",
                            lambda name, path, dataset: seen.update(name=name, path=path, dataset=dataset) or (Retrained(), 1))
        build("drow", "jrdb", "cpu")

        assert seen == dict(name="drow", path=cpu_latency.JRDB_DROW3, dataset="jrdb")
        assert cpu_latency.JRDB_DROW3.name == "drow_t1_drspaam_jrdb.pth"

    @staticmethod
    def _loads(monkeypatch):
        """What `build` asked `evaluate.load_network` for, with a stand-in network that moves and evaluates."""
        import evaluate

        seen = {}

        class Retrained:
            def to(self, device):
                return self

            def eval(self):
                return self

        monkeypatch.setattr(evaluate, "load_network",
                            lambda name, path, dataset: seen.update(name=name, path=path, dataset=dataset) or (Retrained(), 1))
        return seen

    def test_frog_times_the_drow3_retrained_on_it_by_the_frog_authors_protocol(self, monkeypatch):
        """FROG's DROW3 cell holds the one-scan network trained here as the FROG authors trained theirs, not the
        released five-scan DROW network."""
        seen = self._loads(monkeypatch)
        build("drow", "frog", "cpu")

        assert seen == dict(name="drow", path=cpu_latency.TRAINED["frog", "drow"], dataset="frog")
        assert cpu_latency.TRAINED["frog", "drow"].name == "drow_t1_drspaam_frog.pth"

    @pytest.mark.parametrize("name", ["drspaam", "drspaam_stream"])
    def test_jrdb_dr_spaam_is_the_network_retrained_on_its_own_jrdb_recipe(self, monkeypatch, name):
        """Both of DR-SPAAM's forms on JRDB read the network trained here on its authors' JRDB recipe."""
        seen = self._loads(monkeypatch)
        build(name, "jrdb", "cpu")

        assert seen == dict(name="drspaam", path=cpu_latency.TRAINED["jrdb", "drspaam"], dataset="jrdb")
        assert cpu_latency.TRAINED["jrdb", "drspaam"].name == "drspaam_jrdb_recipe.pth"

    @pytest.mark.parametrize("device, provider", [("cpu", "CPUExecutionProvider"), ("gpu", "DmlExecutionProvider")])
    def test_lfe_on_drow_is_their_drow_trained_graph_on_their_grid(self, monkeypatch, device, provider):
        from takheliped.detectors import lfe_detector

        seen = {}
        monkeypatch.setattr(lfe_detector, "LFEPPNDetector", lambda **kw: seen.update(kw) or object())
        build("lfe_ppn", "drow", device)

        assert seen["onnx_path"] == cpu_latency.LFE_GRAPHS["drow"]["lfe_ppn"]
        assert len(seen["trained_angles"]) == 450
        assert np.degrees(seen["trained_angles"][-1] - seen["trained_angles"][0]) == pytest.approx(225 * 449 / 450)
        assert seen["scan_far"] == 15.0
        assert seen["providers"] == [provider]

    @pytest.mark.parametrize("dataset, beams, first, far", [("jrdb", 1092, -np.pi - 2 * np.pi / 1090, 25.0),
                                                            ("sixth-sense", 360, -np.pi, 10.0)])
    def test_lfe_on_jrdb_and_sixth_sense_is_their_graph_trained_there_on_the_grid_it_tests_on(self, monkeypatch, dataset,
                                                                                               beams, first, far):
        """JRDB's widened 1,092 beams; Sixth-Sense's full 360-ray circle, which its test reads after a 66-ray crop."""
        from takheliped.detectors import lfe_detector

        seen = {}
        monkeypatch.setattr(lfe_detector, "LFEPeaksDetector", lambda **kw: seen.update(kw) or object())
        build("lfe_peaks", dataset, "cpu")

        assert seen["onnx_path"] == cpu_latency.LFE_GRAPHS[dataset]["lfe_peaks"]
        assert len(seen["trained_angles"]) == beams and seen["trained_angles"][0] == pytest.approx(first)
        assert seen["scan_far"] == far

    @pytest.mark.parametrize("name, detector", [("drow", "drow"), ("drspaam", "drspaam"), ("drspaam_stream", "drspaam")])
    def test_sixth_sense_times_the_networks_its_cells_hold(self, monkeypatch, name, detector):
        """The weights its cells were read from -- trained on the circle with the loss in the window since 2026-12-20,
        the crop-trained ones in a footnote -- read as the cells are: on the full circle."""
        import evaluate
        import queue_sixth_sense_window as queue

        seen = {}

        class Trained:
            def to(self, device):
                return self

            def eval(self):
                return self

        monkeypatch.setattr(evaluate, "load_network",
                            lambda det, path, dataset: seen.update(det=det, path=path, dataset=dataset) or (Trained(), 1))
        build(name, "sixth-sense", "cpu")

        trained = {"drow": queue.DROW3, "drspaam": queue.DR_SPAAM}[detector]
        assert seen == dict(det=detector, path=trained.outputs[0], dataset="sixth-sense-circle")

    def test_sixth_senses_scans_are_its_test_recordings_full_circle(self, monkeypatch):
        import evaluate

        asked = {}

        class Stop(Exception):
            pass

        def load(args):
            asked.update(vars(args))
            raise Stop

        monkeypatch.setattr(cpu_latency, "build", lambda *a, **k: type("Net", (), {"num_scans": 1})())
        monkeypatch.setattr(evaluate, "_load_dataset", load)
        with pytest.raises(Stop):
            cpu_latency.time_detector("drow", "sixth-sense", "cpu", 20, 4)
        assert asked["dataset"] == "sixth-sense-circle" and asked["split"] == "test"

    def test_lfe_on_frog_is_the_released_graph(self, monkeypatch):
        from takheliped.detectors import lfe_detector

        seen = {}
        monkeypatch.setattr(lfe_detector, "LFEPeaksDetector", lambda **kw: seen.update(kw) or object())
        build("lfe_peaks", "frog", "gpu")

        assert "onnx_path" not in seen and "trained_angles" not in seen
        assert seen["providers"] == ["DmlExecutionProvider"]


class TestEachCellIsTimedWithTheDecoderItsAccuracyWasReadWith:
    """JRDB's DROW3 and DR-SPAAM cells are read by their authors' suppression (2026-12-23), since this project's vote grid
    cannot see 13% of JRDB's people; every other vote-head cell keeps the grid. A cell's speed is scan in, detections out,
    so it has to be timed with the decoder that produced its accuracy."""

    N = 6

    @pytest.mark.parametrize("name", ["drow", "drspaam", "drspaam_stream"])
    def test_jrdbs_cutout_cells_take_their_authors_decoder(self, name):
        assert cpu_latency.decoder_of(name, "jrdb") == "authors"

    @pytest.mark.parametrize("dataset", ["frog", "drow", "sixth-sense"])
    @pytest.mark.parametrize("name", ["drow", "drspaam", "drspaam_stream"])
    def test_every_other_cutout_cell_keeps_the_vote_grid(self, dataset, name):
        assert cpu_latency.decoder_of(name, dataset) == "vote-grid"

    def _frame(self):
        confs = np.zeros((self.N, 4), np.float32)
        confs[:, 3] = np.linspace(0.1, 0.6, self.N)
        return np.full(self.N, 3.0), np.linspace(-0.5, 0.5, self.N), confs, np.zeros((self.N, 2), np.float32)

    def test_the_authors_decoder_is_the_suppression_their_ap_was_read_with(self, monkeypatch):
        import upstream_scoring

        seen = {}

        def nms(scan, phi, pred_cls, pred_reg, min_dist):
            seen.update(scan=scan, cls=pred_cls, min_dist=min_dist)
            return np.zeros((0, 2)), np.zeros(0)

        monkeypatch.setattr(upstream_scoring, "nms_detections", nms)
        scan, angles, confs, votes = self._frame()
        cpu_latency.decode(None, scan, angles, confs, votes, decoder="authors")

        assert seen["min_dist"] == 0.5 and seen["scan"].shape == (1, self.N)
        assert np.allclose(seen["cls"], confs[:, 3])                    # the person's column, as their AP was read

    def test_the_authors_decoder_runs_their_own_code_on_a_frame(self):
        cpu_latency.decode(None, *self._frame(), decoder="authors")

    def test_the_vote_grid_is_still_the_default(self, monkeypatch):
        from takheliped.utils import drow_utils

        seen = []
        monkeypatch.setattr(drow_utils, "votes_to_detections", lambda *a, **k: seen.append(k) or [[]])
        cpu_latency.decode(None, *self._frame())

        assert seen and seen[0]["vote_collect_radius"] == cpu_latency.V2D["vote_collect_radius"]

    def _timed(self, monkeypatch, name, dataset, scores=None):
        """`time_detector` over a fake network and dataset: what each frame handed `decode`, as (decoder, confs)."""
        import torch

        import evaluate
        import train

        n = self.N
        scores = np.zeros((n, 4), np.float32) if scores is None else scores

        class Net:
            num_scans = 1

            def forward_one(self, x):
                return scores, np.zeros((n, 2), np.float32)

            def stream(self, x, state):
                return torch.zeros(n, 1), torch.zeros(n, 2), state

        class Dataset:
            scans = [np.full((8, n), 3.0, np.float32)]

            def get_scan(self, sequence, index, size, dtime=1):
                return self.scans[sequence][[index] * size], None

        cfg = type("Cfg", (), {"angles_fn": staticmethod(lambda count: np.linspace(-0.5, 0.5, count))})()
        decoded = []
        monkeypatch.setattr(cpu_latency, "build", lambda *a, **k: Net())
        monkeypatch.setattr(evaluate, "_load_dataset", lambda args: (Dataset(), cfg))
        monkeypatch.setattr(train, "_extract_input", lambda *a, **k: torch.zeros(n, 1, 8))
        monkeypatch.setattr(cpu_latency, "decode", lambda net, scan, angles, confs, votes, **k:
                            decoded.append((k.get("decoder", "vote-grid"), np.asarray(confs))))
        cpu_latency.time_detector(name, dataset, "cpu", 2, 4)          # the thread count the other tests leave set
        return decoded

    @pytest.mark.parametrize("name, dataset, decoder", [("drow", "jrdb", "authors"), ("drspaam_stream", "jrdb", "authors"),
                                                        ("drow", "frog", "vote-grid")])
    def test_the_timed_frame_hands_its_outputs_to_the_cells_decoder(self, monkeypatch, name, dataset, decoder):
        decoded = self._timed(monkeypatch, name, dataset)

        assert decoded and {d for d, _ in decoded} == {decoder}

    @pytest.mark.parametrize("dataset", ["frog", "jrdb", "sixth-sense"])
    def test_a_one_column_head_is_decoded_from_the_persons_slot(self, monkeypatch, dataset):
        """DROW3 retrained here has DR-SPAAM's one person logit, and its `forward_one` returns that one sigmoid column. The
        vote grid reads classes from column 1 on, so handed it as it comes the grid saw no voter at all and the decode
        timed nothing (2026-12-23); `evaluate_auc` widens it into the person's slot first, and so must the timing."""
        decoded = self._timed(monkeypatch, "drow", dataset, scores=np.full((self.N, 1), 0.7, np.float32))

        for _, confs in decoded:
            assert confs.shape == (self.N, 4)
            assert np.allclose(confs[:, 3], 0.7) and not confs[:, :3].any()


class TestTheStreamedFrame:
    """DR-SPAAM as its authors published it: one scan encoded a frame, the attention template carried to the next."""

    class Net:
        pedestrian_only = True

        def __init__(self):
            self.templates = []

        def stream(self, x, template):
            import torch

            self.templates.append(template)
            return torch.zeros(x.shape[0], 1), torch.zeros(x.shape[0], 2), torch.full((1,), float(len(self.templates)))

    def test_the_template_each_frame_returns_is_handed_to_the_next(self):
        import torch

        net = self.Net()
        step = streaming_step(net, prepare=lambda i: torch.zeros(5, 8), finish=lambda confs, votes, i: None, device="cpu")
        for index in range(3):
            step(index)

        assert net.templates[0] is None
        assert [float(t) for t in net.templates[1:]] == [1.0, 2.0]

    def test_a_streamed_frame_reports_the_three_phases(self):
        import torch

        step = streaming_step(self.Net(), prepare=lambda i: torch.zeros(5, 8), finish=lambda confs, votes, i: None, device="cpu")

        assert set(step(0)) == {"preprocess", "network", "decode"}

    def test_the_decoder_sees_four_class_scores_with_the_person_in_its_slot(self):
        import torch

        seen = {}
        step = streaming_step(self.Net(), prepare=lambda i: torch.zeros(5, 8), finish=lambda confs, votes, i: seen.update(c=confs),
                              device="cpu")
        step(0)

        assert seen["c"].shape == (5, 4)
        assert np.allclose(seen["c"][:, 3], 0.5) and np.allclose(seen["c"][:, :3], 0.0)


class TestTheTimedRun:
    def test_warm_up_frames_are_run_and_not_recorded(self):
        calls = []

        row = run(lambda i: calls.append(i) or dict(network=1.0), count=8, warmup=3, period_ms=FROG)

        assert calls == list(range(8))
        assert row["total"]["frames"] == 5

    def test_the_row_is_charged_against_the_period_it_is_handed(self):
        row = run(lambda i: dict(network=PERIOD_MS["jrdb"]), count=4, warmup=0, period_ms=PERIOD_MS["jrdb"])

        assert row["total"]["budget_p99"] == pytest.approx(1.0)


class TestWhatTheNetworkIsHanded:
    """Li2Former's `forward_one` is the one that takes a tensor; every other detector's takes numpy.

    The first sweep lost Li2Former's whole row to this -- `AttributeError: 'numpy.ndarray' object has no attribute
    'unsqueeze'`, 2,000 frames into the run and after the other eight had already been timed. The rule is small and the
    failure is silent-ish (one row goes blank), so it is pinned here rather than left to the next person to rediscover.
    """

    def test_li2former_is_handed_the_tensor_it_asks_for(self):
        import torch

        x = torch.zeros(4, 5, 48)

        assert network_input("li2former", x) is x

    def test_every_other_detector_is_handed_numpy(self):
        import torch

        handed = network_input("drow", torch.zeros(4, 5, 48))

        assert isinstance(handed, np.ndarray)
        assert handed.shape == (4, 5, 48)


class TestTheTotalIsAFramesCost:
    """A deployment pays all the phases on the *same* frame, so the total's tail is a percentile of per-frame sums.

    Summing each phase's own p99 answers a different question -- how bad could a frame be if every phase had its worst
    frame at once -- and overstates the tail, because the slow preprocess frame and the slow network frame are rarely
    the same frame. On this host that mistake read TAKHeLiPeD's tail as 27.90 ms (112% of the 25 ms budget) where the
    measurement says 25.32 (101%): the difference between 'misses the budget badly' and 'misses it barely'.
    """

    def test_the_tail_is_over_frames_not_over_phases(self):
        # Two frames, and the phases take turns being the slow one: no frame ever costs 10 + 10.
        phases = dict(network=[10.0, 1.0], decode=[1.0, 10.0])

        row = per_frame_total(phases, FROG)

        assert row["median"] == 11.0
        assert row["p99"] == 11.0

    def test_the_median_still_adds_when_the_phases_peak_together(self):
        phases = dict(network=[4.0, 4.0, 4.0], decode=[1.0, 1.0, 1.0])

        assert per_frame_total(phases, FROG)["median"] == 5.0

    def test_the_budget_share_comes_along(self):
        phases = dict(network=[FROG] * 4)

        assert per_frame_total(phases, FROG)["budget_median"] == pytest.approx(1.0)

    def test_phases_of_unequal_length_are_refused_rather_than_zipped_short(self):
        """Truncating would silently drop the frames one phase recorded and the other did not."""
        with pytest.raises(ValueError):
            per_frame_total(dict(network=[1.0, 2.0], decode=[1.0]), FROG)

    def test_no_phases_is_an_empty_row(self):
        assert per_frame_total({}, FROG)["median"] is None


class TestAMeasuredTotalIsNotRecomputed:
    def test_a_row_that_carries_its_own_total_keeps_it(self):
        """TAKHeLiPeD's stages are merged from a run that timed the whole frame end to end; that total is the real one."""
        row = dict(phases=dict(network=dict(median=8.71, p99=11.0)), total=dict(median=20.98, p99=25.32))

        assert total_of(row)["p99"] == 25.32


class TestTheMarkdownTable:
    """The table goes into `memory/performance-log.md` and will be regenerated after the thread sweep.

    Transcribing seventy cells by hand once is tedious; twice is how a digit changes without anyone deciding it should.
    """

    @staticmethod
    def rows():
        return {
            "drow": dict(phases=dict(preprocess=dict(median=2.26), network=dict(median=318.22), decode=dict(median=1.36)),
                         total=dict(median=321.84, p99=346.92, budget_p99=13.88)),
            "lfe_peaks": dict(phases=dict(network=dict(median=1.11)), total=dict(median=1.11, p99=1.67, budget_p99=0.067)),
            "li2former": dict(phases={}, total=dict(median=None, p99=None, budget_p99=None), failed="AttributeError: no unsqueeze"),
        }

    @classmethod
    def table(cls, dataset="frog", device="cpu"):
        return markdown(cls.rows(), threads=4, dataset=dataset, device=device, frames=2000)

    def test_the_cheapest_detector_comes_first(self):
        lines = [line for line in self.table().splitlines() if line.startswith("| ")]

        assert "LFE-Peaks" in lines[2]

    def test_a_phase_a_detector_does_not_have_is_blank_not_zero(self):
        peaks = next(line for line in self.table().splitlines() if "LFE-Peaks" in line)

        assert "0.00" not in peaks
        assert peaks.count("--") >= 2        # no preprocess of its own, no separate decode

    def test_a_detector_that_could_not_be_timed_says_so_in_its_row(self):
        row = next(line for line in self.table().splitlines() if "Li2Former" in line)

        assert "AttributeError" in row

    def test_the_budget_column_is_the_tails_share_of_the_frame_period(self):
        drow = next(line for line in self.table().splitlines() if "DROW" in line)

        assert "1388%" in drow

    def test_the_thread_count_is_stated_because_it_changes_the_answer(self):
        assert "4 threads" in self.table()

    def test_the_heading_names_the_scans_the_device_and_the_period(self):
        heading = self.table("drow", "gpu").splitlines()[0]

        assert "DROW" in heading and "GPU" in heading and "78.7 ms" in heading and "2,000" in heading

    def test_rows_carry_the_published_names_not_the_command_line_keys(self):
        table = self.table()

        assert "DR-SPAAM" not in table        # it was not among these rows
        assert "lfe_peaks" not in table and "LFE-Peaks" in table

    def test_the_streamed_dr_spaam_is_named_as_the_published_form(self):
        rows = dict(drspaam_stream=dict(phases={}, total=dict(median=50.0, p99=60.0, budget_p99=2.4)))

        line = next(line for line in markdown(rows, 4, "frog", "cpu", 2000).splitlines() if "DR-SPAAM" in line)

        assert "streaming" in line


class TestARunThatCanBeResumed:
    """A sweep of nine detectors takes ~110 minutes and used to write nothing until the last one finished.

    Killing it at minute 90 therefore discarded seven completed rows -- which is exactly what happened on 2026-10-11,
    to check a thread-pool anomaly that turned out not to matter. Rows are now written as each detector finishes, and a
    relaunch times only what is missing.
    """

    DONE = {"drow": dict(phases={}, total=dict(median=321.84, p99=346.92)),
            "li2former": dict(phases={}, total=dict(median=None, p99=None), failed="AttributeError")}

    def test_an_empty_output_means_everything_is_pending(self):
        assert pending(["drow", "drspaam"], {}) == ["drow", "drspaam"]

    def test_a_finished_detector_is_not_timed_again(self):
        assert pending(["drow", "drspaam"], self.DONE) == ["drspaam"]

    def test_a_detector_that_failed_is_retried_rather_than_counted_as_done(self):
        """Its row exists but holds no timing, and a harness bug fixed since is the likeliest reason it is there."""
        assert "li2former" in pending(["li2former", "drow"], self.DONE)

    def test_redo_times_everything_again(self):
        assert pending(["drow"], self.DONE, redo=True) == ["drow"]

    def test_the_requested_order_is_kept(self):
        assert pending(["drspaam", "lfe_ppn", "drow"], self.DONE) == ["drspaam", "lfe_ppn"]

    def test_rows_from_an_earlier_run_survive_a_narrower_one(self):
        """Re-timing one detector must not delete the other eight: the output is the table, not this invocation's slice."""
        merged = merge(self.DONE, {"drspaam": dict(phases={}, total=dict(median=1197.72))})

        assert set(merged) == {"drow", "drspaam", "li2former"}
        assert merged["drow"]["total"]["median"] == 321.84

    def test_a_fresh_row_replaces_the_stale_one_it_re_times(self):
        merged = merge(self.DONE, {"drow": dict(phases={}, total=dict(median=319.55))})

        assert merged["drow"]["total"]["median"] == 319.55


class TestTheOutputMeansTheTableIsWhole:
    """`run_queue` reads an output that exists as a job that finished, and kills it ten minutes later.

    Rows written to the output after each detector would therefore end a five-detector job after its first: the rows go
    to a partial file as they come, and the output appears once, when every requested detector has been tried.
    """

    def test_the_partial_file_is_beside_the_output_and_is_not_it(self, tmp_path):
        out = tmp_path / "latency_drow_cpu_t4.json"

        assert partial_of(out) == tmp_path / "latency_drow_cpu_t4.partial.json"

    def test_a_row_saved_mid_run_does_not_create_the_output(self, tmp_path):
        out = tmp_path / "latency_drow_cpu_t4.json"

        save(out, dict(rows={"drow": {}}), "| table |", final=False)

        assert not out.exists() and partial_of(out).exists()

    def test_the_last_save_writes_the_output_and_its_table_and_drops_the_partial(self, tmp_path):
        out = tmp_path / "latency_drow_cpu_t4.json"
        save(out, dict(rows={"drow": {}}), "| table |", final=False)

        save(out, dict(rows={"drow": {}}), "| table |", final=True)

        assert out.exists() and out.with_suffix(".md").read_text() == "| table |\n"
        assert not partial_of(out).exists()

    def test_an_interrupted_run_resumes_from_its_partial_rows(self, tmp_path):
        out = tmp_path / "latency_drow_cpu_t4.json"
        out.write_text('{"rows": {"drow": {"total": {"median": 321.84}}, "lfe_ppn": {"total": {"median": 9.0}}}}')
        partial_of(out).write_text('{"rows": {"drow": {"total": {"median": 319.55}}}}')

        rows = load_rows(out)

        assert rows["drow"]["total"]["median"] == 319.55 and rows["lfe_ppn"]["total"]["median"] == 9.0

    def test_nothing_on_disk_is_an_empty_table(self, tmp_path):
        assert load_rows(tmp_path / "latency_drow_cpu_t4.json") == {}
