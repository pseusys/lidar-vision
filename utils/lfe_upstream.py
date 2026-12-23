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

Their `DataLoader` knows two scans by their width, DROW's 450 and FROG's 720, and refuses any other. `--scan` gives it
one more -- JRDB's, `JRDB_SCAN`, or one of Sixth-Sense's two -- in a copy beside theirs, `utils/data_loader_<width>.py`,
and the configured script imports that copy; their own files stay as released. It is the one change to their code this
project makes, beside `--window`.

`--window FIRST COUNT` trains on a scan of which only rays `FIRST` to `FIRST + COUNT` are labelled -- Sixth-Sense's camera
window on its whole circle (decided 2026-12-19). It puts `lfe_window.py` beside their modules and, after the configured
script's own imports, rebinds the names it trains with to that file's forms, whose loss keeps to the window.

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
JRDB_DATA = UPSTREAM / "jrdb"
PYTHON = REPO / ".venv-lfe" / "Scripts" / "python.exe"
#: JRDB as a scan their `DataLoader` knows, beside DROW's 450 and FROG's 720: (width, near m, far m, field of view in
#: degrees, person radius m). DR-SPAAM's grid puts 1,091 beams on `linspace(-pi, pi)`, both ends the same bearing, so
#: 1,090 apart; one more wrapped beam makes 1,092, which their 2x and 3x pools divide, at the grid's own spacing. The
#: range is the laser driver's 25 m and the radius JRDB's 0.4 m label radius, as this project reads JRDB.
JRDB_SCAN = (1092, 0.2, 25.0, 1092 * 360.0 / 1090, 0.4)
SIXTH_SENSE_DATA = UPSTREAM / "sixth-sense"
#: Sixth-Sense as their `DataLoader` is given it: trained on the camera's crop widened to 66 rays of 1 deg -- the
#: camera's 65 deg rounded up to the multiple of 6 their network's pools take (decided 2026-12-18) -- and tested on the
#: fused scan's full 360. Both at the fused scan's 10 m and this project's 0.4 m Sixth-Sense label radius, so the model
#: trained on one reads the other with the same anchors a sector.
SIXTH_SENSE_CROP_SCAN = (66, 0.2, 10.0, 66.0, 0.4)
SIXTH_SENSE_CIRCLE_SCAN = (360, 0.2, 10.0, 360.0, 0.4)
#: The circle turned this many rays on puts LFE's 66-ray crop, rays 147-212 of the camera's frame, at 144-209: sectors.
SIXTH_SENSE_TURN = 3
#: `--window` on that turned circle, (first, count): the rays its training files label.
SIXTH_SENSE_WINDOW = (SIXTH_SENSE_CIRCLE_SCAN[0] // 2 - SIXTH_SENSE_CROP_SCAN[0] // 2 - SIXTH_SENSE_TURN, SIXTH_SENSE_CROP_SCAN[0])

_IMPORTS = re.compile(r"^(?:from|import) [^\r\n]*", re.MULTILINE)
_UNKNOWN = re.compile(r'^([ \t]*)else:[ \t]*\r?\n([ \t]*)raise Exception\("Unknown dataset"\)', re.MULTILINE)
_IMPORT = re.compile(r"^from utils\.data_loader import DataLoader", re.MULTILINE)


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


def with_scan(loader_source: str, scan) -> str:
    """Their `DataLoader` source with one more scan it knows, `scan` as `JRDB_SCAN` lays it out, added beside DROW's
    and FROG's in their own form; nothing else of it changes."""
    width, near, far, fov_deg, radius = scan
    matches = list(_UNKNOWN.finditer(loader_source))
    if len(matches) != 1:
        raise ValueError("their DataLoader's 'Unknown dataset' branch is not where it was")
    outer, inner = matches[0].group(1), matches[0].group(2)
    newline = "\r\n" if "\r\n" in loader_source else "\n"
    entry = [f"{outer}elif self.SCAN_WIDTH == {int(width)}:",
             f"{inner}self.SCAN_NEAR   = {float(near)!r}",
             f"{inner}self.SCAN_FAR    = {float(far)!r}",
             f"{inner}self.SCAN_FOV    = np.radians({float(fov_deg)!r})",
             f"{inner}self.HARDCODED_PERSON_RADIUS = {float(radius)!r}"]
    start = matches[0].start()
    return loader_source[:start] + newline.join(entry) + newline + loader_source[start:]


def importing_loader(script_source: str, module: str) -> str:
    """Their script with its `DataLoader` taken from `utils.<module>` instead of `utils.data_loader`."""
    if len(_IMPORT.findall(script_source)) != 1:
        raise ValueError("the script does not import their DataLoader exactly once")
    return _IMPORT.sub(f"from utils.{module} import DataLoader", script_source)


def windowed(script_source: str, first: int, count: int) -> str:
    """Their training script with, right after its own imports, the names it trains with rebound to `lfe_window.py`'s
    forms keeping to rays `first` to `first + count`; nothing else of it changes."""
    imports = list(_IMPORTS.finditer(script_source))
    if not imports:
        raise ValueError("the script imports nothing to rebind after")
    newline = "\r\n" if "\r\n" in script_source else "\n"
    end = imports[-1].end()
    rebinding = (f"{newline}from utils.lfe_window import windowed{newline}"
                 f"SegDataGenerator, LocDataGenerator, mixed_loss, loc_model_loss, logistic_adapter = "
                 f"windowed({int(first)}, {int(count)})")
    return script_source[:end] + rebinding + script_source[end:]


def install_window_module() -> Path:
    """`lfe_window.py` copied beside their modules, where the rebound script imports it from."""
    target = UPSTREAM / "utils" / "lfe_window.py"
    target.write_bytes((Path(__file__).resolve().parent / "lfe_window.py").read_bytes())
    return target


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
    parser.add_argument("--scan", nargs=5, type=float, metavar=("WIDTH", "NEAR", "FAR", "FOV_DEG", "RADIUS"),
                        help="a scan their DataLoader does not know, read through a copy of it that does (JRDB_SCAN)")
    parser.add_argument("--window", nargs=2, type=int, metavar=("FIRST", "COUNT"),
                        help="train with the loss on rays FIRST to FIRST + COUNT alone (lfe_window.py)")
    args = parser.parse_args()
    overrides = {name: _value(value) for name, value in (item.split("=", 1) for item in args.set)}
    copy = UPSTREAM / args.copy
    source = configured((UPSTREAM / args.script).read_bytes().decode("utf-8"), overrides)
    if args.scan is not None:
        module = f"data_loader_{int(args.scan[0])}"
        loader = (UPSTREAM / "utils" / "data_loader.py").read_bytes().decode("utf-8")
        (UPSTREAM / "utils" / f"{module}.py").write_bytes(with_scan(loader, args.scan).encode("utf-8"))
        source = importing_loader(source, module)
    if args.window is not None:
        install_window_module()
        source = windowed(source, *args.window)
    copy.write_bytes(source.encode("utf-8"))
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
