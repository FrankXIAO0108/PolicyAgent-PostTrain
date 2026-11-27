"""Opt-in synchronous wall-clock spans; no torch imports, API calls or RNG use.

Nested spans overlap. self_wall_seconds excludes measured child spans, but is
not GPU compute time. Missing CUDA/API measurements are never inferred.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
from pathlib import Path
import time


_ACTIVE = ContextVar("policyagent_profiler", default=None)
_BINDING = ContextVar("policyagent_profile_binding", default={})
_STACK = ContextVar("policyagent_profile_stack", default=())


def current_profiler():
    return _ACTIVE.get()


@contextmanager
def bind_profile(**fields):
    if _ACTIVE.get() is None:
        yield
        return
    token = _BINDING.set({**_BINDING.get(), **fields})
    try:
        yield
    finally:
        _BINDING.reset(token)


def span(stage, **fields):
    profiler = _ACTIVE.get()
    return nullcontext() if profiler is None else profiler.span(stage, **fields)


def percentile(values, q):
    values = sorted(values)
    k = (len(values) - 1) * q
    i = int(k)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (k - i)


class WallProfiler:
    def __init__(self, directory, *, clock=time.perf_counter):
        self.directory = Path(directory)
        self.clock = clock
        self.events_path = self.directory / "profile_events.jsonl"
        self.sequence = 0
        self.episode_sequence = 0
        self.write_errors = 0
        self.stats = {}
        self.metadata = {}
        self._stream = None
        self._sink_failed = False

    @contextmanager
    def span(self, stage, **fields):
        parent = _STACK.get()
        self.sequence += 1
        frame = {"id": self.sequence, "child_seconds": 0.0}
        started = self.clock()
        token = _STACK.set((*parent, frame))
        status, error_type = "OK", None
        try:
            yield
        except BaseException as exc:
            # Pure sampling exits before reward/loss with this private sentinel.
            control_flow = (type(exc).__name__ == "_Generated" and
                            type(exc).__module__ == "src.training.rollout_diagnostics")
            status, error_type = "CONTROL_FLOW" if control_flow else "ERROR", type(exc).__name__
            raise
        finally:
            ended = self.clock()
            _STACK.reset(token)
            duration = ended - started
            if parent:
                parent[-1]["child_seconds"] += duration
            row = {"schema_version": "rl-wall-profile-v1", "span_id": frame["id"],
                   "parent_span_id": parent[-1]["id"] if parent else None,
                   "stage": stage, "start_monotonic": started, "end_monotonic": ended,
                   "wall_seconds": duration,
                   "self_wall_seconds": max(0.0, duration - frame["child_seconds"]),
                   "status": status, "exception_type": error_type,
                   **_BINDING.get(), **fields}
            stat = self.stats.setdefault(stage, {"wall": [], "self": 0.0, "errors": 0})
            stat["wall"].append(duration)
            stat["self"] += row["self_wall_seconds"]
            stat["errors"] += status == "ERROR"
            # Observer I/O must not replace a user/system exception or alter
            # reward/training. Surface degraded telemetry in the summary.
            try:
                if self._sink_failed:
                    self.write_errors += 1
                else:
                    if self._stream is None:
                        self._stream = self.events_path.open("a", encoding="utf-8")
                    self._stream.write(json.dumps(row, allow_nan=False) + "\n")
            except (OSError, TypeError, ValueError):
                self.write_errors += 1
                self._sink_failed = True

    def close(self):
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                self.write_errors += 1

    def summary(self):
        return {"schema_version": "rl-wall-profile-summary-v1",
                "status": "COMPLETE" if not self.write_errors else "DEGRADED",
                "write_errors": self.write_errors,
                "metadata": self.metadata,
                "clock": "perf_counter; synchronous CPU wall time",
                "nested_spans_overlap": True,
                "policy_version_status": "NOT_CAPTURED; optimizer_step is observational",
                "unmeasured": ["gpu_utilization", "gpu_peak_memory", "cuda_compute_time",
                               "prefill_vs_decode", "queue_wait", "exact_backward_time"],
                "stages": {name: {"count": len(s["wall"]), "errors": s["errors"],
                                  "total_wall_seconds": sum(s["wall"]),
                                  "total_self_wall_seconds": s["self"],
                                  "p50_wall_seconds": percentile(s["wall"], .5),
                                  "p95_wall_seconds": percentile(s["wall"], .95)}
                           for name, s in self.stats.items()}}


@contextmanager
def profile_session(directory, *, clock=time.perf_counter):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("profile_events.jsonl", "profile_summary.json")):
        raise FileExistsError("Refusing to overwrite profiling artifacts")
    if current_profiler() is not None:
        raise RuntimeError("Nested profiling sessions are unsupported")
    profiler = WallProfiler(directory, clock=clock)
    token = _ACTIVE.set(profiler)
    binding_token = _BINDING.set({})
    stack_token = _STACK.set(())
    try:
        yield profiler
    finally:
        profiler.close()
        _ACTIVE.reset(token)
        _BINDING.reset(binding_token)
        _STACK.reset(stack_token)
        try:
            (directory / "profile_summary.json").write_text(
                json.dumps(profiler.summary(), indent=2) + "\n", encoding="utf-8")
        except OSError:
            # A failed disk cannot guarantee telemetry; report on stderr too.
            import sys
            print("Profiling summary unavailable (I/O error)", file=sys.stderr)


def environment_span(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            profiler = current_profiler()
            if profiler is None:
                return function(self, *args, **kwargs)
            if stage == "environment_reset":
                profiler.episode_sequence += 1
                self._profile_episode_id = profiler.episode_sequence
                task_id = kwargs.get("task_id", args[0] if args else None)
            else:
                task_id = str(self._task.id) if self._task is not None else None
            with bind_profile(episode_id=getattr(self, "_profile_episode_id", None), task_id=task_id):
                with span(stage):
                    return function(self, *args, **kwargs)
        return wrapped
    return decorate


def profiled_run(function):
    @wraps(function)
    def wrapped(preflight, output_dir, **kwargs):
        enabled = kwargs.get("profile_enabled", False)
        if type(enabled) is not bool:
            raise ValueError("profile_enabled must be a bool")
        if not enabled:
            return function(preflight, output_dir, **kwargs)
        output_dir = Path(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError("Refusing to profile into non-empty output")
        # The span emits only after the original run has checked its directory.
        with profile_session(output_dir) as profiler:
            profiler.metadata = {"run_id": output_dir.name, "sources_sha256": profiling_sources(),
                                 "bindings": {key: preflight.get(key) for key in (
                                     "git_commit", "config_sha256", "split_sha256",
                                     "openings_sha256", "model_sha256")},
                                 "sample_only": kwargs.get("sample_only", False)}
            with span("run_total"):
                return function(preflight, output_dir, **kwargs)
    return wrapped


def make_profiled_trainer(base_class):
    """Keep inherited TRL logic intact; invoked only for --profile."""
    class ProfiledTrainer(base_class):
        def _generate_and_score_completions(self, inputs):
            index = getattr(self, "_profile_batch_index", 0)
            self._profile_batch_index = index + 1
            with bind_profile(generation_batch_index=index,
                              optimizer_step=getattr(self.state, "global_step", None)):
                with span("generation_and_scoring", candidate_count=len(inputs)):
                    return super()._generate_and_score_completions(inputs)

    # No algorithm is copied; method names are from the pinned TRL source.
    for method, stage in {
        "_generate": "rollout_generate", "_generate_single_turn": "inference_turn",
        "_calculate_rewards": "reward_batch", "_get_per_token_logps_and_entropies": "logprob_forward",
        "_compute_loss": "loss_forward", "training_step": "training_microstep",
        "_save_checkpoint": "checkpoint_save", "train": "train_total",
    }.items():
        def wrap(name, label):
            def measured(self, *args, **kwargs):
                with span(label):
                    return getattr(super(ProfiledTrainer, self), name)(*args, **kwargs)
            return measured
        setattr(ProfiledTrainer, method, wrap(method, stage))
    return ProfiledTrainer


def profiling_sources():
    root = Path(__file__).resolve().parents[2]
    names = ("src/rl/profiling.py", "src/rl/retail_agentic_env.py",
             "src/rl/user_simulator_fail_fast.py", "src/training/rollout_diagnostics.py",
             "src/training/run_retail_agentic_grpo.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
