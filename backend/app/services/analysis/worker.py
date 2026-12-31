"""Run a single analysis task in an isolated process with a bounded transfer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing.connection import Connection
from time import monotonic
from typing import Any, Callable

from app.services.analysis.openai_usage import current_usage_context, set_usage_context


@dataclass
class WorkerResult:
    payload: dict[str, Any]
    exitcode: int
    timed_out: bool
    elapsed_seconds: float
    timings: dict[str, float]


def _send_result(
    writer: Connection,
    task: Callable[..., dict[str, Any]],
    args: tuple[Any, ...],
    usage_context: dict[str, Any],
) -> None:
    with writer:
        set_usage_context(**usage_context)
        started = monotonic()
        try:
            payload = task(*args)
        except Exception as exc:
            payload = {"ok": False, "error": str(exc)}
        writer.send((started, monotonic(), payload))


def run_worker(task: Callable[..., dict[str, Any]], *args: Any, timeout_seconds: float) -> WorkerResult:
    """Drain before joining. Closing the parent's writer makes a crashed child signal EOF."""
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_send_result, args=(writer, task, args, current_usage_context()))
    started = monotonic()
    deadline = started + timeout_seconds
    payload = {}
    timings = {}
    timed_out = False
    with reader, writer, ThreadPoolExecutor(max_workers=1) as pool:
        proc.start()
        writer.close()
        try:
            # poll() alone cannot bound a child that hangs partway through a large write.
            receive = pool.submit(reader.recv)
            try:
                task_started, ready, payload = receive.result(timeout=max(0, deadline - monotonic()))
                received = monotonic()
                timings = {
                    "startup_seconds": round(task_started - started, 4),
                    "task_seconds": round(ready - task_started, 4),
                    "transfer_seconds": round(received - ready, 4),
                }
            except TimeoutError:
                timed_out = True
            except (EOFError, OSError):
                pass
            proc.join(max(0, deadline - monotonic()))
            timed_out = timed_out or proc.is_alive()
            if timings:
                timings["exit_seconds"] = round(monotonic() - received, 4)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            exitcode = proc.exitcode
            proc.close()
    if timed_out or exitcode or not isinstance(payload, dict):
        payload = {}
    return WorkerResult(payload, exitcode, timed_out, monotonic() - started, timings)
