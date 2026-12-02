"""Standalone Nuitka build of ycn-gui (one folder, not onefile).

    uv run --no-sync python scripts/build_gui.py

Output: dist/app.dist/ycn-gui.exe
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Compiled into the exe if imported. These explode the C backend (or are unused).
# torch is required for Neural HJM / self-driving / KAN evolution models.
NOFOLLOW = (
    "sympy",
    "mpmath",
    "redis",
    "array_api_compat.vendor_tests",
)


def main() -> None:
    if importlib.util.find_spec("torch") is None:
        raise SystemExit(
            "torch not installed — run `uv sync --extra neural` before building the GUI."
        )
    cmd = [
        sys.executable,
        "-m",
        "nuitka",
        "--standalone",
        "--assume-yes-for-downloads",
        "--enable-plugin=pyside6",
        "--enable-plugin=matplotlib",
        "--include-qt-plugins=platforms,styles,imageformats,iconengines",
        "--include-package=ycn",
        "--include-package=array_api_compat",
        "--include-package=torch",
        "--include-package-data=torch",
        "--include-module=ycn.analysis.af_neural",
        "--include-module=ycn.analysis.af_selfdriving",
        "--include-module=ycn.analysis.af_kan",
        "--include-package-data=graspologic",
        "--include-module=PySide6.QtWebEngineWidgets",
        "--include-module=PySide6.QtWebEngineCore",
        "--include-module=PySide6.QtWebChannel",
        "--output-dir=dist",
        "--output-filename=ycn-gui.exe",
        "--windows-console-mode=attach",
        str(ROOT / "src" / "ycn" / "gui" / "app.py"),
    ]
    cmd.extend(f"--nofollow-import-to={name}" for name in NOFOLLOW)
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
