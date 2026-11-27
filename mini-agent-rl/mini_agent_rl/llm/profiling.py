"""Optional CUDA event intervals, separate from CPU wall-clock spans.

Elapsed time includes stream launch gaps; it is not summed kernel time or GPU
utilization. Events are resolved at explicit boundaries (or the bounded cap).
"""
from contextlib import contextmanager


class DeviceProfiler:
    def __init__(self, device, events=None, *, enabled=False, cuda=None, capacity=4096):
        if enabled and (str(device) != "cuda:0" or events is None):
            raise ValueError("CUDA profiling requires cuda:0 and an event sink")
        if capacity < 1:
            raise ValueError("Positive profiling capacity required")
        self.device, self.events, self.enabled = device, events, enabled
        self.capacity, self.pending = capacity, []
        self.cuda = cuda
        if enabled:
            if self.cuda is None:
                import torch
                self.cuda = torch.cuda
            self.cuda.reset_peak_memory_stats(device)

    @contextmanager
    def span(self, stage, **fields):
        if not self.enabled:
            yield
            return
        if len(self.pending) >= self.capacity:
            self.flush(boundary="event_capacity")
        stream = self.cuda.current_stream(self.device)
        start, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
        start.record(stream)
        status = "OK"
        failure = None
        try:
            yield
        except BaseException as exc:
            status = "ERROR"
            failure = exc
            raise
        finally:
            try:
                end.record(stream)
            except Exception as record_error:
                if failure is None:
                    raise
                failure.add_note(f"CUDA event recording failed: {type(record_error).__name__}")
            else:
                self.pending.append((start, end, stage, status, fields))

    def flush(self, *, boundary):
        if not self.enabled:
            return
        # One barrier per boundary, never a synchronize after every token.
        self.cuda.synchronize(self.device)
        for start, end, stage, status, fields in self.pending:
            self.events.emit("cuda_span", stage=stage, status=status, boundary=boundary,
                             device=str(self.device), device_seconds=start.elapsed_time(end) / 1000, **fields)
        self.pending.clear()
        self.events.emit("cuda_memory", boundary=boundary, device=str(self.device),
                         allocated_bytes=self.cuda.memory_allocated(self.device),
                         reserved_bytes=self.cuda.memory_reserved(self.device),
                         peak_allocated_bytes=self.cuda.max_memory_allocated(self.device),
                         peak_reserved_bytes=self.cuda.max_memory_reserved(self.device))
