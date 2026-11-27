"""Synchronous wall-clock spans. No GPU utilization claims."""
from contextlib import contextmanager
from pathlib import Path
import time

from .contracts import canonical


class Events:
    def __init__(self, path: Path, **bindings):
        self.path = path
        self.bindings = bindings

    def emit(self, event: str, **fields) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(canonical({"event": event, **self.bindings, **fields}) + "\n")

    @contextmanager
    def span(self, stage: str, **fields):
        started = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            try:
                self.emit("span", stage=stage, status="ERROR",
                          wall_seconds=time.perf_counter() - started, **fields)
            except OSError as log_error:
                exc.add_note(f"Event logging failed: {type(log_error).__name__}")
            raise
        else:
            self.emit("span", stage=stage, status="OK",
                      wall_seconds=time.perf_counter() - started, **fields)

