#!/usr/bin/env python3
"""Run one of LFE's own scripts (robotics-upo/2DLaserPeopleBenchmark) as released, in its own TensorFlow environment.

Their scripts are configured the way their README says: by editing the assignments at the top of the file. This copies
the script beside theirs with only those assignments replaced, so their code runs unchanged, from their directory, under
`.venv-lfe` (Python 3.9, TensorFlow 2.15: their optimiser is Keras 2's `experimental.AdamW`). Their trainer saves into a
folder named after the minute it started, so `--collect` copies the newest file matching a pattern to a fixed path once
the script exits cleanly -- the path a queue can wait for. Their test scripts write `test/<MODEL_FILE>.npz` without
making its folder, so that folder is made first.

    python lfe_upstream.py train_segmentation.py --as drow_train_segmentation.py \
        --set DATASET_FILE=drow/drow_train_val.h5 MODEL_NAME=LFE_seg_drow \
        --collect "out/LFE_seg_drow_*/LFE_seg_drow_*.h5" drow/LFE_seg_drow.h5

Nothing here imports TensorFlow or this project, so it runs from any interpreter. The repository is cloned by hand into
`library/takheliped/include/lfe_upstream` (`memory/commands.md`).
"""
import argparse
import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping

REPO = Path(__file__).resolve().parent.parent
UPSTREAM = REPO / "library" / "takheliped" / "include" / "lfe_upstream"
#: Where DROW in their layout, and the models and detections trained on it, are kept.
DROW_DATA = UPSTREAM / "drow"
PYTHON = REPO / ".venv-lfe" / "Scripts" / "python.exe"


def configured(source: str, overrides: Mapping[str, object]) -> str:
    """`source` with each top-level `NAME = ...` line of `overrides` replaced by `NAME = repr(value)`. A name the script
    does not assign exactly once is an error: it would configure nothing, or something other than meant."""
    for name, value in overrides.items():
        matches = list(re.finditer(rf"^{re.escape(name)} = [^\r\n]*", source, re.MULTILINE))
        if len(matches) != 1:
            raise ValueError(f"{name} is not assigned exactly once at the top of the script")
        start, end = matches[0].span()
        source = f"{source[:start]}{name} = {value!r}{source[end:]}"
    return source


def _value(text: str) -> object:
    """A Python literal if `text` is one (`100`, `None`), else the text itself (a path, a name)."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="one of their scripts, e.g. train_segmentation.py")
    parser.add_argument("--as", dest="copy", required=True, help="file name of the configured copy, written beside theirs")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="assignments to replace")
    parser.add_argument("--collect", nargs=2, metavar=("PATTERN", "TO"),
                        help="after a clean exit, copy the newest file matching PATTERN (relative to their directory) to TO")
    args = parser.parse_args()
    overrides = {name: _value(value) for name, value in (item.split("=", 1) for item in args.set)}
    copy = UPSTREAM / args.copy
    copy.write_bytes(configured((UPSTREAM / args.script).read_bytes().decode("utf-8"), overrides).encode("utf-8"))
    if "MODEL_FILE" in overrides:
        (UPSTREAM / "test" / Path(str(overrides["MODEL_FILE"])).parent).mkdir(parents=True, exist_ok=True)
    print(f"running {copy.name} under {PYTHON}", flush=True)
    code = subprocess.call([str(PYTHON), "-u", copy.name], cwd=UPSTREAM)
    if code or args.collect is None:
        return code
    pattern, to = args.collect
    matches = sorted(UPSTREAM.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not matches:
        print(f"nothing matches {pattern} in {UPSTREAM}", flush=True)
        return 1
    target = UPSTREAM / to
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(matches[-1], target)
    print(f"wrote {target} from {matches[-1].relative_to(UPSTREAM)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
