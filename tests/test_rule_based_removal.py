"""The rule-based detector is gone from the research code, and the robot keeps it (decided 2026-12-14).

Prof. O. Aycard's leg-and-chest clustering detector was never published, so it cannot be cited, and the comparison has
published baselines enough. The scope was the research only, for now: `deploy/` still launches it and its
tracker still follows its topic, so the C++ library its nodes link stays where it is.

What this file holds down is the shape of that removal:

* nothing a caller can reach offers it -- the registry, the package, every script's choices, flags and timing tables;
* the library builds no C++ at all: the pybind11 binding existed only to feed the Python wrapper;
* the robot's side is untouched -- the C++ detector, its node and the library's CMake build are still there.

The surface scan is `test_detector_retirement.reachable_names`: identifiers and non-docstring literals, so a docstring or a
comment may still say what was removed and why. What a file may not do is *offer* it.
"""
import ast
import json
from pathlib import Path

import pytest

from takheliped.detectors import DETECTOR_REGISTRY
from test_detector_retirement import reachable_names

REPO = Path(__file__).parent.parent
LIBRARY = REPO / "library"
CPP_CORE = LIBRARY / "cpp_core"

# Every spelling a caller could reach it by: registry key, class, binding, runner and flag.
TOKENS = ("algorithmic", "Algorithmic", "AlgorithmicDetector", "cpp_binding", "DetectorFactory", "forward_both",
          "_AlgoRunner", "no_algo", "no-algo")

SCANNED = sorted(
    path for path in [*(REPO / "utils").glob("*.py"), *(REPO / "tests").glob("*.py"), *(LIBRARY / "takheliped").rglob("*.py"),
                      LIBRARY / "setup.py"]
    if path.name != Path(__file__).name and "include" not in path.relative_to(REPO).parts
)


class TestNothingOffersIt:
    def test_the_registry_key_is_gone(self):
        assert "algorithmic" not in DETECTOR_REGISTRY

    def test_the_package_does_not_export_it(self):
        import takheliped.detectors as detectors
        assert not hasattr(detectors, "AlgorithmicDetector")

    def test_its_wrapper_module_is_gone(self):
        assert not (LIBRARY / "takheliped" / "detectors" / "algorithmic_detector.py").exists()

    def test_the_scan_covers_the_scripts_it_ran_through(self):
        scanned = {path.name for path in SCANNED}
        assert {"evaluate.py", "train.py", "render_video.py", "_bench_manual.py", "cpu_latency.py",
                "queue_third_party_speed.py", "setup.py"} <= scanned

    def test_no_reachable_name_mentions_it(self):
        offenders = {
            str(path.relative_to(REPO)): sorted({token for name in reachable_names(path) for token in TOKENS if token in name})
            for path in SCANNED
        }
        offenders = {path: tokens for path, tokens in offenders.items() if tokens}
        assert not offenders, "still reaching the rule-based detector:\n" + "\n".join(
            f"  {path}: {', '.join(tokens)}" for path, tokens in sorted(offenders.items()))

    @pytest.mark.parametrize("notebook_path", sorted((REPO / "utils").glob("*.ipynb")), ids=lambda path: path.name)
    def test_no_notebook_runs_it(self, notebook_path):
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        code = "".join(line for cell in notebook["cells"] if cell["cell_type"] == "code" for line in cell["source"])
        assert not [token for token in ("AlgorithmicDetector", "eval_algorithmic") if token in code]


class TestTheLibraryBuildsNoCpp:
    def test_the_binding_sources_are_gone(self):
        assert not (CPP_CORE / "sources" / "binding.cpp").exists()
        assert not (CPP_CORE / "include" / "takheliped" / "binding.hpp").exists()

    def test_setup_declares_no_extension(self):
        tree = ast.parse((LIBRARY / "setup.py").read_text(encoding="utf-8"))
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | \
                {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        keywords = {node.arg for node in ast.walk(tree) if isinstance(node, ast.keyword)}
        assert not {"Pybind11Extension", "build_ext", "ext_modules"} & (names | keywords)

    def test_pybind11_is_no_build_requirement(self):
        assert "pybind11" not in (LIBRARY / "pyproject.toml").read_text(encoding="utf-8")


class TestTheRobotKeepsIt:
    """Research only: the robot's C++ detector, its node and the library build its nodes link are untouched."""

    @pytest.mark.parametrize("path", [
        CPP_CORE / "sources" / "detector.cpp",
        CPP_CORE / "include" / "takheliped" / "detector.hpp",
        CPP_CORE / "CMakeLists.txt",
        REPO / "deploy" / "takheliped" / "src" / "algorithmic_detector.cpp",
    ])
    def test_the_file_is_still_there(self, path):
        assert path.exists()

    def test_the_robot_still_launches_it(self):
        assert "ALGORITHMIC_DETECTOR=true" in (REPO / "deploy" / "conf.env").read_text(encoding="utf-8")

    def test_the_cpp_build_no_longer_names_the_binding(self):
        assert "binding" not in (CPP_CORE / "CMakeLists.txt").read_text(encoding="utf-8")
