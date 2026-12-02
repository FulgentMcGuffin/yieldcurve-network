"""Application entry point for the YieldCurve-Network GUI."""

from __future__ import annotations

import multiprocessing
import sys

# Set matplotlib backend before any GUI imports
import matplotlib

matplotlib.use("Qt5Agg")

# dcor -> array_api_compat loads these via __import__(parent + ".fft"). Nuitka
# does not follow that, so the frozen exe raises ModuleNotFoundError at startup.
import array_api_compat.numpy.fft  # noqa: F401
import array_api_compat.numpy.linalg  # noqa: F401

# Shiboken's import hook calls inspect.getsource. If that runs while beartype
# (via graspologic) is still loading, the frozen exe recurses and dies.
import graspologic  # noqa: F401

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ycn.gui.main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()  # spawned workers in frozen builds
    argv = list(sys.argv if argv is None else argv)
    # Helps high-DPI displays look crisp on Windows.
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv)
    app.setApplicationName("YieldCurve-Network")
    app.setOrganizationName("ycn")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
