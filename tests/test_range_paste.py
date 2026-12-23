"""`step2 --paste`: ground-truth sampling (SECOND, Yan et al. 2018) adapted to range.

DROW's walker past 2 m is fit in training and lost held out, and every class's train-to-test gap widens with range
(`CHANGELOG.md`, the range paste's entry). So a training scan takes objects stage 2 already reads -- labelled within 2 m, with the
labels beside them (a walker's user) -- turned to a free bearing and pushed out to 2-7 m, their returns resampled onto
the beam grid there: fewer beams, as the laser would see them. An object lands only where it is seen and hides nothing
labelled, and its labels go in with it.
"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from train_takheliped import (PASTE_GROUP_M, PASTE_SOURCE_M, PASTE_TARGET_M, FrameSplit, build_parser, paste,  # noqa: E402
                              paste_sources)

ANGLES = train_takheliped.DATASETS["drow"].angles()          # DROW's grid: 450 beams, half a degree apart
MAX_RANGE_M = 29.0
BACKGROUND_M = 20.0
RADII = (0.35, 0.6, 0.4)                                     # person, wheelchair, walker: DROW's label radii
DISK_M = 0.15


def _xy(r, bearing_deg):
    phi = np.radians(bearing_deg)
    return np.array([r * np.cos(phi), r * np.sin(phi)])


def _disk_scan(centres, background=BACKGROUND_M, angles=ANGLES):
    """A scan of round objects `DISK_M` across, each beam reading the nearest surface it meets."""
    scan = np.full(len(angles), background, np.float64)
    for c in centres:
        d, phi = np.hypot(*c), np.arctan2(c[1], c[0])
        off = d * np.sin(angles - phi)
        hit = (np.abs(off) <= DISK_M) & (np.cos(angles - phi) > 0)
        t = d * np.cos(angles[hit] - phi) - np.sqrt(DISK_M ** 2 - off[hit] ** 2)
        scan[hit] = np.minimum(scan[hit], t)
    return scan


def _polar(*points):
    return np.array([[np.hypot(*p), np.arctan2(p[1], p[0])] for p in points], np.float64).reshape(-1, 2)


def _split(frames):
    """Annotated frames `(scan, people xy, walkers xy)`, wheelchairs never labelled."""
    n = len(frames)
    scans = np.stack([f[0] for f in frames]).astype(np.float32)
    people = [_polar(*f[1]) for f in frames]
    others = [(np.zeros((0, 2)), _polar(*f[2])) for f in frames]
    return FrameSplit(scans, np.zeros((n, 3), np.float32), np.zeros(n, int), np.arange(n), people, people, others,
                      time=np.arange(n, dtype=float))


def _labels(people, others):
    return [(0, p) for p in people] + [(k + 1, o) for k, objs in enumerate(others) for o in objs]


def _on_beams(scan_before, scan_after):
    return np.flatnonzero(~np.isclose(scan_before, scan_after))


PERSON, WALKER = _xy(1.5, 0.0), _xy(1.5, 25.0)    # 0.65 m apart: a walker and its user


class _Scripted:
    """A generator whose draws are given: `integers` and `uniform` each return the next value of their own list --
    how many objects, which source; then each try's bearing and range."""

    def __init__(self, integers, uniform):
        self._integers, self._uniform = iter(integers), iter(uniform)

    def integers(self, *_):
        return next(self._integers)

    def uniform(self, *_):
        return next(self._uniform)


class TestTheSources:
    def test_each_label_within_2_m_lends_itself_with_the_labels_beside_it(self):
        split = _split([(_disk_scan([PERSON, WALKER]), [PERSON], [WALKER]),
                        (_disk_scan([_xy(3.0, 0.0)]), [_xy(3.0, 0.0)], [])])
        sources = paste_sources(split, ANGLES, RADII, MAX_RANGE_M)
        assert len(sources) == 2                                   # the person and the walker of frame 0; frame 1's is at 3 m
        for s in sources:
            assert sorted(k for k, _ in s.labels) == [0, 2]        # each brings the other along: they are 0.65 m apart
            members = np.array([xy for _, xy in s.labels])
            near = np.min(np.linalg.norm(s.points[:, None, :] - members[None], axis=-1), axis=1)
            assert len(s.points) and (near <= max(RADII) + 1e-9).all()
            assert np.hypot(*s.anchor) < PASTE_SOURCE_M

    def test_a_label_with_no_return_near_it_lends_nothing(self):
        split = _split([(np.full(len(ANGLES), BACKGROUND_M), [_xy(1.0, 0.0)], [])])
        assert paste_sources(split, ANGLES, RADII, MAX_RANGE_M) == []


class TestThePaste:
    def _sources(self, people=(PERSON,), walkers=()):
        split = _split([(_disk_scan([*people, *walkers]), list(people), list(walkers))])
        return paste_sources(split, ANGLES, RADII, MAX_RANGE_M)

    def test_the_object_goes_out_to_2_7_m_on_fewer_beams(self):
        sources = self._sources()
        source_beams = len(_on_beams(np.full(len(ANGLES), BACKGROUND_M), _disk_scan([PERSON])))
        for seed in range(20):
            scan = np.full(len(ANGLES), BACKGROUND_M)
            out, people, others = paste(scan, np.zeros((0, 2)), (np.zeros((0, 2)), np.zeros((0, 2))), ANGLES, sources,
                                        np.random.default_rng(seed), MAX_RANGE_M)
            assert 1 <= len(people) <= 2 and all(len(o) == 0 for o in others)
            for r, phi in people:
                assert PASTE_TARGET_M[0] - 1e-9 <= r <= PASTE_TARGET_M[1] + 1e-9
                beams = np.flatnonzero((np.abs(ANGLES - phi) < np.radians(10)) & (out < BACKGROUND_M))
                assert 1 <= len(beams) <= source_beams * 1.5 / r + 2     # the footprint shrinks with range
                assert (np.abs(out[beams] - r) <= RADII[0] + 1e-6).all()  # its returns sit where its label is

    def test_a_walker_goes_in_as_a_walker_with_its_user_as_a_person(self):
        sources = self._sources(people=(PERSON,), walkers=(WALKER,))
        out, people, others = paste(np.full(len(ANGLES), BACKGROUND_M), np.zeros((0, 2)), (np.zeros((0, 2)), np.zeros((0, 2))),
                                    ANGLES, sources[:1], np.random.default_rng(0), MAX_RANGE_M)
        assert len(people) == len(others[1]) >= 1 and len(others[0]) == 0
        for p, w in zip(people, others[1]):                         # one pair per paste, still 0.65 m apart
            gap = np.hypot(*(_xy(p[0], np.degrees(p[1])) - _xy(w[0], np.degrees(w[1]))))
            assert abs(gap - np.hypot(*(PERSON - WALKER))) < 1e-6

    def test_no_labelled_object_is_hidden_or_crowded(self):
        sources = self._sources()
        standing = _xy(5.0, 0.0)
        scan = _disk_scan([standing])
        own = _on_beams(np.full(len(ANGLES), BACKGROUND_M), scan)
        for seed in range(50):
            out, people, others = paste(scan, _polar(standing), (np.zeros((0, 2)), np.zeros((0, 2))), ANGLES, sources,
                                        np.random.default_rng(seed), MAX_RANGE_M)
            np.testing.assert_array_equal(out[own], scan[own])     # the standing person's returns are untouched
            for r, phi in people[1:]:
                assert np.hypot(*(_xy(r, np.degrees(phi)) - standing)) > PASTE_GROUP_M

    def test_nothing_lands_behind_a_wall(self):
        wall = np.full(len(ANGLES), 1.5)
        out, people, others = paste(wall, np.zeros((0, 2)), (np.zeros((0, 2)), np.zeros((0, 2))), ANGLES, self._sources(),
                                    np.random.default_rng(0), MAX_RANGE_M)
        np.testing.assert_array_equal(out, wall)
        assert len(people) == 0

    def test_a_full_circle_takes_an_object_across_its_seam(self):
        # JRDB's grid runs from -pi to pi: an object laid at the seam is drawn on both ends of the scan, not refused.
        jrdb = train_takheliped.DATASETS["jrdb"].angles()
        split = FrameSplit(_disk_scan([PERSON], angles=jrdb)[None].astype(np.float32), np.zeros((1, 3), np.float32), np.zeros(1, int),
                           np.arange(1), [_polar(PERSON)], [_polar(PERSON)], [()], time=np.zeros(1))
        sources = paste_sources(split, jrdb, (0.4,), 25.0)
        out, people, others = paste(np.full(len(jrdb), BACKGROUND_M), np.zeros((0, 2)), (), jrdb, sources,
                                    _Scripted([1, 0], [np.pi, 4.0]), 25.0)
        assert len(people) == 1 and others == () and abs(abs(people[0][1]) - np.pi) < 1e-6
        hit = np.flatnonzero(out < BACKGROUND_M)
        assert hit.min() < 10 and hit.max() > len(jrdb) - 10
        assert (np.abs(out[hit] - 4.0) <= 0.4).all()

    def test_a_sector_refuses_an_object_off_its_edge(self):
        # DROW's 224.5 deg: half an object past the last beam has nowhere to go, so every try there is given up.
        scan = np.full(len(ANGLES), BACKGROUND_M)
        out, people, others = paste(scan, np.zeros((0, 2)), (np.zeros((0, 2)), np.zeros((0, 2))), ANGLES, self._sources(),
                                    _Scripted([1, 0], [ANGLES[-1], 4.0] * 10), MAX_RANGE_M)
        np.testing.assert_array_equal(out, scan)
        assert len(people) == 0

    def test_the_same_draw_gives_the_same_scan_and_the_input_is_left_alone(self):
        sources, scan = self._sources(), np.full(len(ANGLES), BACKGROUND_M)
        none = (np.zeros((0, 2)), np.zeros((0, 2)))
        a = paste(scan, np.zeros((0, 2)), none, ANGLES, sources, np.random.default_rng(3), MAX_RANGE_M)
        b = paste(scan, np.zeros((0, 2)), none, ANGLES, sources, np.random.default_rng(3), MAX_RANGE_M)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        assert (scan == BACKGROUND_M).all()


def _drow_split(frames, seed, near=True):
    """`frames` DROW-shaped scans, each holding a person and a walker beside it, within 2 m when `near`."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(frames):
        r, bearing = rng.uniform(1.2, 1.8) if near else rng.uniform(3.0, 5.0), rng.uniform(-60.0, 60.0)
        person, walker = _xy(r, bearing), _xy(r, bearing + 20.0 / r)
        out.append((_disk_scan([person, walker], background=rng.uniform(8.0, 9.0)), [person], [walker]))
    return _split(out)


class TestAStep2RunEndToEnd:
    def _args(self, tmp_path, *extra):
        return build_parser().parse_args([
            "step2", "--dataset", "drow", "--head", "multiclass", "--class-norm", "softmax", "--channels", "8", "16", "32",
            "--norm", "position", "--no-aggregator", "--kernel-size", "5", "--batch", "4", "--max-epochs", "1", "--min-epochs", "0",
            "--eval-every", "0.5", "--val-frames", "4", "--eval-batch", "4", "--out-dir", str(tmp_path), *extra])

    def test_it_trains_with_pasted_objects_and_stores_the_flag(self, monkeypatch, tmp_path):
        splits = {name: _drow_split(8, seed) for seed, name in enumerate(("train", "val", "test"))}
        monkeypatch.setattr(train_takheliped, "load_frames", lambda name, mode, spec: splits[name])
        monkeypatch.setattr(train_takheliped, "detect_device", lambda: ("cpu", False))
        calls = []
        real = train_takheliped.paste
        monkeypatch.setattr(train_takheliped, "paste", lambda *a, **k: calls.append(1) or real(*a, **k))
        train_takheliped.train_calibration(self._args(tmp_path, "--paste", "1.0"))
        assert calls                                                 # every training scan took the paste
        checkpoint = torch.load(tmp_path / "step2_calibration.best.pth", map_location="cpu")
        assert checkpoint["args"]["paste"] == "1.0"

    def test_a_split_with_nothing_within_2_m_is_refused(self, monkeypatch, tmp_path):
        splits = {name: _drow_split(8, seed, near=False) for seed, name in enumerate(("train", "val", "test"))}
        monkeypatch.setattr(train_takheliped, "load_frames", lambda name, mode, spec: splits[name])
        monkeypatch.setattr(train_takheliped, "detect_device", lambda: ("cpu", False))
        with pytest.raises(SystemExit, match="no training object within"):
            train_takheliped.train_calibration(self._args(tmp_path, "--paste", "0.5"))

    def test_a_temporal_stage_2_is_refused_before_anything_loads(self, monkeypatch, tmp_path):
        monkeypatch.setattr(train_takheliped, "load_frames", lambda *a, **k: pytest.fail("loaded data before refusing"))
        with pytest.raises(SystemExit, match="--temporal-span-s with --paste"):
            train_takheliped.train_calibration(self._args(tmp_path, "--paste", "0.5", "--temporal-span-s", "1"))


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).paste == 0.0

    def test_the_loop_pastes_only_under_the_flag_and_refuses_what_it_cannot_carry(self):
        source = inspect.getsource(train_takheliped.train_calibration)
        guarded = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.If) and "args.paste" in ast.unparse(n.test)
                   and "paste(" in ast.unparse(n)]
        assert guarded
        assert "--temporal-span-s with --paste" in source and "no training object within" in source
