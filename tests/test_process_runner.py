"""Contract of the child-process runner the GUI workers rely on."""

from __future__ import annotations

import os
import threading
import time

import pytest

from ycn.analysis.cancellation import ComputationCancelled
from ycn.analysis.process_runner import run_in_process


def _report(*, status) -> int:
    status("running")
    return os.getpid()


def _sleep(*, status) -> None:
    status("running")
    time.sleep(600)


def _boom() -> None:
    raise ValueError("boom")


def test_relays_status_and_reuses_the_worker():
    seen: list[str] = []
    first, second = (
        run_in_process(_report, cancel_event=threading.Event(), status=seen.append)
        for _ in range(2)
    )
    assert first == second != os.getpid()
    assert seen == ["running", "running"]


def test_child_error_surfaces():
    with pytest.raises(RuntimeError, match="boom"):
        run_in_process(_boom, cancel_event=threading.Event())


def test_cancel_kills_a_busy_worker():
    event = threading.Event()
    with pytest.raises(ComputationCancelled):
        run_in_process(_sleep, cancel_event=event, status=lambda _: event.set())
