"""Every Sixth-Sense test figure re-scored without the test recording's stalled front laser, no training (owner,
2026-12-05: "Do you think we could try to 'sanitize' the dataset instead (remove the faulty records)? Also let's try
your proposal").

Each figure is re-read twice, on its own partition's two stall variants (`sixth_sense_dataset.STALL_VARIANTS`):
`-sanitized`, the stalled rows dropped, and `-stall-unscored`, the stalled rows read and left unscored. A re-score is
the job that wrote the released figure in everything but its partition and its file, so the two readings differ from
the released one in the stalled rows alone. The authors' model is read this project's way on the sanitized test."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as p4  # noqa: E402
import queue_sixth_sense_balanced as balanced  # noqa: E402
import queue_sixth_sense_features as features  # noqa: E402
import queue_sixth_sense_geometry as geometry  # noqa: E402
import queue_sixth_sense_stall as q  # noqa: E402
import queue_sixth_sense_tracker as tracker  # noqa: E402
import queue_sixth_sense_window_memory as window_memory  # noqa: E402

SOURCES = (p4, tracker, balanced, geometry, window_memory, features)


def flag(job, name, default=None):
    return job.cli[job.cli.index(name) + 1] if name in job.cli else default


def without(cli, *names):
    """`cli` without each flag in `names` and its value."""
    out, skip = [], False
    for arg in cli:
        if skip:
            skip = False
        elif arg in names:
            skip = True
        else:
            out.append(arg)
    return tuple(out)


def released():
    return [j for m in SOURCES for j in m.JOBS
            if j.cli[:2] == ("train_takheliped.py", "score") and flag(j, "--dataset", "").startswith("sixth-sense")]


SCORES = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score")]


def test_every_released_figure_is_read_on_both_variants_of_its_own_partition():
    wanted = {(without(j.cli, "--out", "--frog-mode"), f"{flag(j, '--frog-mode', 'official')}-{variant}")
              for j in released() for variant in ("sanitized", "stall-unscored")}
    read = [(without(j.cli, "--out", "--frog-mode"), flag(j, "--frog-mode")) for j in SCORES]
    assert len(read) == len(set(read)) and set(read) == wanted


def test_a_figure_two_queues_both_wrote_is_read_once():
    commands = {without(j.cli, "--out") for j in released()}
    assert len(released()) == 44 and len(commands) == 42 and len(SCORES) == 2 * len(commands)


def test_each_reading_is_filed_under_the_figure_it_re_reads():
    first = {}
    for j in released():                                       # where two queues wrote one figure, the first names it
        first.setdefault((without(j.cli, "--out", "--frog-mode"), flag(j, "--frog-mode", "official")), j.outputs[0].stem)
    for j in SCORES:
        base, variant = next((flag(j, "--frog-mode")[:-len(v) - 1], v) for v in ("stall-unscored", "sanitized")
                             if flag(j, "--frog-mode").endswith(v))
        stem = first[(without(j.cli, "--out", "--frog-mode"), base)]
        assert Path(flag(j, "--out")) == j.outputs[0] == q.OUT / f"{stem}_{variant.replace('-', '_')}.json"


def test_the_authors_model_is_read_on_the_sanitized_test():
    authors = [j for j in q.JOBS if j.cli[0] == "sixth_sense_baseline.py"]
    assert len(authors) == 1 and flag(authors[0], "--partition") == "official-sanitized"
    assert Path(flag(authors[0], "--out")) == authors[0].outputs[0] and authors[0].outputs[0].parent == q.OUT


def test_nothing_is_trained_calibrated_or_stamped():
    assert {j.cli[0] for j in q.JOBS} == {"train_takheliped.py", "sixth_sense_baseline.py"}
    assert all(not j.needs for j in q.JOBS)


def test_its_files_are_its_own():
    names = [j.name for j in q.JOBS]
    others = {j.name for m in SOURCES for j in m.JOBS}
    assert len(names) == len(set(names)) and not set(names) & others
    outputs = [out for j in q.JOBS for out in j.outputs]
    assert len(outputs) == len(set(outputs)) and all(out.parent == q.OUT for out in outputs)
