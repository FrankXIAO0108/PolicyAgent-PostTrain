"""Run-scoped resource observations. Do not initialize a GPU or reset global peak counters."""
import math
import os
import sys
from threading import Event, Thread
from time import process_time


RESOURCE_SCHEMA = "research-resources-v1"


def billing_rate(settings):
    value = settings.get("resources", {}).get("compute_usd_per_wall_hour")
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError("Invalid compute_usd_per_wall_hour")
    return value


def validate_observations(row, elapsed):
    if not isinstance(row, dict) or row.get("schema_version") != RESOURCE_SCHEMA or row.get("wall_seconds") != elapsed:
        raise ValueError("Invalid resource schema or run time binding")
    cpu = row.get("process_cpu_seconds")
    if type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu < 0:
        raise ValueError("Invalid process CPU time")
    if (type(row.get("samples")) is not int or row["samples"] < 1 or
            type(row.get("rss_samples")) is not int or not 0 <= row["rss_samples"] <= row["samples"]):
        raise ValueError("Invalid resource sample counts")
    peak = row["tree_rss_sampled_peak_bytes"]
    if (peak is None) != (row["rss_samples"] == 0) or peak is not None and (type(peak) is not int or peak < 0):
        raise ValueError("Invalid measured RSS")
    devices = row["cuda_sampled_peaks"]
    if devices is not None and (not isinstance(devices, dict) or not devices or any(
            not isinstance(key, str) or not key.isdecimal() or not isinstance(v, dict)
            or set(v) != {"allocated_bytes", "reserved_bytes"}
            or any(type(n) is not int or n < 0 for n in v.values()) for key, v in devices.items())):
        raise ValueError("Invalid per-device CUDA observations")
    rate = billing_rate({"resources": row})
    if row["estimated_compute_cost_usd"] != (None if rate is None else rate * elapsed / 3600):
        raise ValueError("Compute estimate differs from the recorded rate and duration")


class ResourceMonitor:
    def __init__(self, rate=None, *, interval=.1):
        self.rate = rate
        self.interval = interval
        self.stop = Event()
        self.thread = None
        self.cpu_start = process_time()
        self.samples = 0
        self.rss_samples = 0
        self.rss_peak = None
        self.cuda_peaks = {}
        self.error_types = set()
        try:
            import psutil
        except ImportError:
            psutil = None
        self.psutil = psutil
        self.process = psutil.Process(os.getpid()) if psutil else None
        self._sample()

    def _sample(self):
        self.samples += 1
        if self.process is not None:
            try:
                total = self.process.memory_info().rss
                for child in self.process.children(recursive=True):
                    try:
                        total += child.memory_info().rss
                    except self.psutil.NoSuchProcess:
                        continue
                self.rss_peak = max(total, self.rss_peak or 0)
                self.rss_samples += 1
            except (OSError, self.psutil.Error) as exc:
                self.error_types.add(type(exc).__name__)
        torch = sys.modules.get("torch")
        cuda = getattr(torch, "cuda", None)
        if cuda is not None:
            try:
                if not getattr(cuda, "is_initialized", lambda: False)():
                    return
                for device in range(cuda.device_count()):
                    allocated, reserved = cuda.memory_allocated(device), cuda.memory_reserved(device)
                    prior = self.cuda_peaks.setdefault(str(device), {"allocated_bytes": 0, "reserved_bytes": 0})
                    prior["allocated_bytes"] = max(prior["allocated_bytes"], allocated)
                    prior["reserved_bytes"] = max(prior["reserved_bytes"], reserved)
            except (RuntimeError, OSError, AttributeError) as exc:
                self.error_types.add(type(exc).__name__)

    def start_periodic(self):
        if self.thread is not None or self.stop.is_set():
            raise RuntimeError("Resource monitor already used")

        def collect():
            while not self.stop.wait(self.interval):
                self._sample()

        self.thread = Thread(target=collect, name="research-run-resources", daemon=True)
        self.thread.start()

    def finish(self, elapsed):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self._sample()
        return {
            "schema_version": RESOURCE_SCHEMA, "wall_seconds": elapsed,
            "process_cpu_seconds": process_time() - self.cpu_start,
            "cpu_scope": "this process, including all threads; excludes subprocesses",
            "sample_mode": "periodic_and_endpoints" if self.thread else "endpoints",
            "sample_interval_seconds": self.interval if self.thread else None, "samples": self.samples,
            "rss_scope": "sum of sampled RSS of this process and its visible descendants; shared pages may overlap",
            "tree_rss_sampled_peak_bytes": self.rss_peak, "rss_samples": self.rss_samples,
            "memory_backend": "psutil" if self.psutil else None,
            "cuda_scope": "sampled PyTorch allocator in this process, by visible device",
            "cuda_sampled_peaks": self.cuda_peaks or None, "gpu_utilization": None,
            "collection_error_types": sorted(self.error_types),
            "compute_usd_per_wall_hour": self.rate,
            "estimated_compute_cost_usd": elapsed * self.rate / 3600 if self.rate is not None else None,
        }
