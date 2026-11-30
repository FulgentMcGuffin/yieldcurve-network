"""Run a compute-bound function in a child process, relaying its callbacks.

A thread is not enough to keep the GUI responsive: it shares the GIL, so every
GUI call that releases and re-takes the lock queues behind the computation. A
child process has its own interpreter.

Workers are reused: importing the analysis stack takes several seconds, so an
idle one is kept for the next call and only killed on cancel or failure.
"""

from __future__ import annotations

from collections.abc import Callable
import multiprocessing as mp
import queue
import threading
import time
import traceback
from typing import Any

from .cancellation import ComputationCancelled

_POLL_S = 0.1
# Progress fires per node pair; throttle at the source to spare the pipe.
_PROGRESS_INTERVAL_S = 0.08


def _serve(tasks: mp.Queue, out: mp.Queue) -> None:
    """Child entry point: run queued calls with queue-backed callbacks."""
    while True:
        func, args, kwargs, channels = tasks.get()
        last = 0.0

        def progress(done: int, total: int, desc: str) -> None:
            nonlocal last
            now = time.monotonic()
            if done >= total or now - last >= _PROGRESS_INTERVAL_S:
                last = now
                out.put(("progress", (done, total, desc)))

        relays = {
            "progress": progress,
            "status": lambda msg: out.put(("status", (msg,))),
            "emit": lambda *item: out.put(("emit", item)),
        }
        try:
            result = func(*args, **kwargs, **{name: relays[name] for name in channels})
            out.put(("result", (result,)))
        except Exception as exc:  # noqa: BLE001 -- re-raised in the parent
            out.put(("error", (str(exc), traceback.format_exc())))


class _Worker:
    """A spawned process and its task/result queues."""

    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self.tasks = context.Queue()
        self.out = context.Queue()
        self.process = context.Process(
            target=_serve, args=(self.tasks, self.out), daemon=True
        )
        self.process.start()

    def kill(self) -> None:
        self.process.terminate()
        self.process.join(timeout=5)


# list.append/pop are atomic, so callers on several threads can share this.
_idle: list[_Worker] = []


def _acquire() -> _Worker:
    while _idle:
        worker = _idle.pop()
        if worker.process.is_alive():
            return worker
    return _Worker()


def run_in_process(
    func: Callable[..., Any],
    *args: Any,
    cancel_event: threading.Event,
    progress: Callable[[int, int, str], None] | None = None,
    status: Callable[[str], None] | None = None,
    emit: Callable[..., None] | None = None,
    **kwargs: Any,
) -> Any:
    """Call ``func(*args, **kwargs)`` in a worker process and return its result.

    Blocks the calling thread, releasing the GIL while it waits. Callbacks run
    on the calling thread.

    Args:
        func: Module-level (picklable) function.
        *args: Picklable positional arguments.
        cancel_event: Setting it terminates the worker.
        progress: Relayed to ``func`` as ``progress=``, if given.
        status: Relayed to ``func`` as ``status=``, if given.
        emit: Relayed to ``func`` as ``emit=``, for partial results.
        **kwargs: Picklable keyword arguments.

    Returns:
        The return value of ``func``.

    Raises:
        ComputationCancelled: ``cancel_event`` was set.
        RuntimeError: ``func`` raised, or the child died.
    """
    callbacks = {"progress": progress, "status": status, "emit": emit}
    channels = tuple(name for name, cb in callbacks.items() if cb is not None)
    worker = _acquire()
    reusable = False
    try:
        worker.tasks.put((func, args, kwargs, channels))
        while True:
            if cancel_event.is_set():
                raise ComputationCancelled()
            exited = not worker.process.is_alive()
            try:
                kind, payload = worker.out.get(timeout=_POLL_S)
            except queue.Empty:
                # Checked before the read, so a final message cannot be missed.
                if exited:
                    raise RuntimeError(
                        f"Worker process died (exit code {worker.process.exitcode})."
                    ) from None
                continue
            if kind == "result":
                reusable = True
                return payload[0]
            if kind == "error":
                message, trace = payload
                print(trace)
                raise RuntimeError(message)
            callbacks[kind](*payload)
    finally:
        if reusable:
            _idle.append(worker)
        else:
            worker.kill()
