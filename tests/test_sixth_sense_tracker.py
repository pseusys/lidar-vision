"""Sixth-Sense's test read in train's and val's own setup (owner, 2026-12-03: "how does memory behave if we crop test
set just like we crop train and val set? This will decide if it's a transferring issue or something else").

Train and val are the camera's crop on the head camera's tracker labels; the test's crop is cut the same way but scored
against OptiTrack, which marks three people, and only 66% of the tracker's people are OptiTrack's. The matched test is
the crop on the tracker's labels (the owner's pick). What these pin:

- the tracker crop is Sixth-Sense's crop in everything but its loader, which reads the tracker's labels on every split;
- the queue scores every seed's calibrated memory and its stage 2 on it, and waits on nothing it does not train.
"""
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped as tak  # noqa: E402


def test_the_tracker_crop_is_the_crop_in_everything_but_its_loader():
    crop, tracker = tak.DATASETS["sixth-sense"], tak.DATASETS["sixth-sense-tracker"]
    assert {f.name for f in fields(crop) if getattr(crop, f.name) != getattr(tracker, f.name)} == {"name", "loader"}


def test_its_loader_reads_the_crop_on_the_trackers_labels_on_every_split(monkeypatch):
    seen = []
    monkeypatch.setattr(tak, "SixthSense_Dataset", lambda **kw: seen.append(kw) or kw)
    for split in ("train", "val", "test"):
        tak.DATASETS["sixth-sense-tracker"].loader(split, None, "official")
    assert [(kw["split"], kw["view"], kw["labels"]) for kw in seen] == [(s, "crop", "sensor") for s in ("train", "val", "test")]


def test_the_queue_scores_every_seeds_memory_and_stage_2_on_the_tracker_crop():
    import queue_phase4 as p4
    import queue_sixth_sense_tracker as q
    seeds = (0, *p4.SEEDS["sixth-sense"])
    assert len(q.JOBS) == 2 * len(seeds) and all(job.needs == () for job in q.JOBS)
    for job in q.JOBS:
        assert job.cli[:2] == ("train_takheliped.py", "score")
        assert job.cli[job.cli.index("--dataset") + 1] == "sixth-sense-tracker"
    whole = [job for job in q.JOBS if "--memory" in job.cli]
    assert sorted(Path(j.cli[j.cli.index("--memory") + 1]).parent.name for j in whole) == sorted(p4.sixth_sense_stage3_name(s) for s in seeds)
    stage2 = {Path(j.cli[j.cli.index("--stage2") + 1]) for j in q.JOBS}            # each seed's crop stage 2, unwrapped
    assert {p.parent.name for p in stage2} == {f"{p4.SIXTH_SENSE_NAME}_s{s}" for s in seeds} and {p.name for p in stage2} == {p4.BEST}
