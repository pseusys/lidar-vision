"""Every file a newcomer installs, builds or runs from names the project as it is called now.

The library was `follow_the_drow` before the detector was named TAKHeLiPeD and the code followed it on
2026-10-11. The record (`CHANGELOG.md`) keeps the old name where it was true at the time; what this file holds
down is the install and build surface, where an old name is not history but a broken import, a dead link or a
container nobody can find by the name the docs give.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent

OLD_NAME = re.compile(r"follow[_-]the[_-]drow", re.IGNORECASE)

SURFACE = sorted([
    REPO / "Makefile",
    REPO / "requirements.txt",
    REPO / "utils" / "requirements.txt",
    REPO / "library" / "pyproject.toml",
    REPO / "library" / "setup.py",
    *(REPO / "deploy" / "docker").glob("*"),
    *(REPO / "utils").glob("*.ipynb"),
])


@pytest.mark.parametrize("path", SURFACE, ids=lambda path: str(path.relative_to(REPO)))
def test_no_install_or_build_file_names_the_old_library(path):
    lines = [number for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if OLD_NAME.search(line)]
    assert not lines, f"{path.relative_to(REPO)} still names follow_the_drow on lines {lines}"


def test_the_library_homepage_is_this_repository():
    pyproject = (REPO / "library" / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^Homepage = "https://github\.com/pseusys/lidar-vision"$', pyproject, re.MULTILINE)


def test_no_notebook_is_left_that_imports_a_package_that_does_not_exist():
    assert not list((REPO / "utils").glob("*.ipynb"))


def test_the_scripts_index_names_every_script_but_the_queues():
    index = (REPO / "utils" / "README.md").read_text(encoding="utf-8")
    scripts = sorted(path.name for path in (REPO / "utils").glob("*.py") if not path.name.startswith("queue_"))
    assert not [name for name in scripts if f"`{name}`" not in index]
