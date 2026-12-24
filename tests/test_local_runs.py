"""`tests/local_runs.py`: a test that reads a run's files from disk skips on a clone that never had the run, and fails
on one that lost a file from it."""
import pytest

from local_runs import skip_unless_here


def test_a_run_never_trained_or_restored_here_skips(tmp_path):
    (tmp_path / "here").mkdir()
    with pytest.raises(pytest.skip.Exception, match="never_here"):
        skip_unless_here(tmp_path / "here", tmp_path / "never_here")


def test_a_run_that_is_here_goes_on_to_its_assertions(tmp_path):
    (tmp_path / "here").mkdir()
    skip_unless_here(tmp_path / "here")
