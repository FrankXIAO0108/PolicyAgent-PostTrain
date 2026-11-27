"""Text protocol over the arithmetic adapter; real sampled token IDs are authoritative."""
from dataclasses import asdict, replace
import json

import torch

from ..contracts import Decision, RolloutGroup, StepResult, Trajectory, Transition, canonical
from ..environments.arithmetic import ArithmeticEnvironment, InvalidToolAction


SYSTEM = ('Use tools to look up two numbers, add them, then submit the answer. '
          'Each response must be exactly one JSON object with keys "tool" and "arguments", then EOS. '
          'Tools: lookup with {}; add with {"a":int,"b":int}; submit with {"answer":int}.')


class TextProtocol:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def initial(self, task, observation):
        text = f"[system]\n{SYSTEM}\n[user]\n{task.prompt}\n[tool]\n{observation}\n[assistant]\n"
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("Empty prompt")
        return ids

    def observation(self, observation):
        return self.tokenizer.encode(f"\n[tool]\n{observation}\n[assistant]\n", add_special_tokens=False)

    @staticmethod
    def parse(text):
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate JSON key")
                result[key] = value
            return result
        try:
            value = json.loads(text, object_pairs_hook=unique)
            if not isinstance(value, dict) or set(value) != {"tool", "arguments"}:
                return None
            name, args = value["tool"], value["arguments"]
            fields = {"lookup": set(), "add": {"a", "b"}, "submit": {"answer"}}
            if not isinstance(name, str) or name not in fields or not isinstance(args, dict) or set(args) != fields[name]:
                return None
            if any(type(x) is not int for x in args.values()):
                return None
            return name, canonical(args)
        except (ValueError, TypeError):
            return None


class LMRolloutFailure(RuntimeError):
    def __init__(self, reason, sample_id, prompt_ids, completion_ids, transitions):
        super().__init__(reason)
        self.record = {"reason": reason, "sample_id": sample_id, "prompt_token_ids": prompt_ids,
                       "partial_completion_ids": completion_ids,
                       "partial_transitions": [asdict(t) for t in transitions],
                       "training_eligible": False, "reward": None}


class LMRolloutWorker:
    def __init__(self, backend, events, environment_factory=ArithmeticEnvironment):
        self.backend, self.events, self.environment_factory = backend, events, environment_factory
        self.codec = TextProtocol(backend.tokenizer)

    def collect(self, task, snapshot, group_id, index, seed):
        sample_id = f"{group_id}/c{index}"
        session = self.backend.new_generation_session(sample_id, snapshot)
        env = None
        prompt, tokens, mask, logps, transitions = [], [], [], [], []
        try:
            generator = torch.Generator(device=self.backend.device).manual_seed(seed)
            env = self.environment_factory()
            with self.events.span("environment_reset", sample_id=sample_id):
                initial = env.reset(task)
            prompt = self.codec.initial(task, initial.observation_json)
            for _ in range(self.backend.config["max_steps"]):
                with self.events.span("model_generate", sample_id=sample_id):
                    generated, behavior, stop = self.backend.sample_turn(
                        prompt + tokens, generator,
                        budget=self.backend.config["max_completion_tokens"] - len(tokens),
                        session=session, sample_id=sample_id)
                if stop != "EOS":
                    raise LMRolloutFailure(stop, sample_id, prompt, tokens + generated, transitions)
                # Parse only for execution. The actual generated sequence,
                # including EOS, is never replaced by re-tokenized JSON.
                text = self.backend.tokenizer.decode(generated[:-1], skip_special_tokens=False)
                parsed = self.codec.parse(text)
                decision = Decision(parsed[0] if parsed else "invalid", parsed[1] if parsed else "{}",
                                    tuple(generated), tuple(behavior))
                with self.events.span("tool_step", sample_id=sample_id):
                    if parsed is None:
                        result = StepResult(canonical({"status": "INVALID_ACTION"}), (), True, 0.)
                    else:
                        try:
                            result = env.step(decision)
                        except InvalidToolAction:
                            # This adapter's typed error is an invalid tool/args
                            # choice, not an infrastructure outage.
                            result = StepResult(canonical({"status": "INVALID_TOOL_PROTOCOL"}), (), True, 0.)
                result = replace(result, observation_ids=tuple(self.codec.observation(result.observation_json)))
                transitions.append(Transition(decision, result))
                tokens.extend(generated)
                mask.extend([1] * len(generated))
                logps.extend(behavior)
                tokens.extend(result.observation_ids)
                mask.extend([0] * len(result.observation_ids))
                logps.extend([0.] * len(result.observation_ids))
                if (len(tokens) > self.backend.config["max_completion_tokens"] or
                        len(prompt) + len(tokens) > self.backend.config["max_context_tokens"]):
                    raise LMRolloutFailure("OBSERVATION_BUDGET", sample_id, prompt, tokens, transitions)
                if result.done:
                    row = Trajectory(sample_id, group_id, task.task_id, index, snapshot.version, snapshot.sha256,
                                     snapshot.backend, seed, tuple(tokens), tuple(mask), tuple(logps),
                                     tuple(transitions), result.reward, "ENV_TERMINAL", tuple(prompt),
                                     self.backend.tokenizer_sha256)
                    row.validate()
                    return row
            raise LMRolloutFailure("STEP_LIMIT", sample_id, prompt, tokens, transitions)
        except Exception as exc:
            session.close("rollout_error")
            if isinstance(exc, LMRolloutFailure):
                exc.record.update(task_id=task.task_id, seed=seed, policy_version=snapshot.version,
                                  policy_sha256=snapshot.sha256)
                raise
            failure = LMRolloutFailure(type(exc).__name__, sample_id, prompt, tokens, transitions)
            failure.record.update(task_id=task.task_id, seed=seed, policy_version=snapshot.version,
                                  policy_sha256=snapshot.sha256)
            raise failure from exc
        finally:
            session.close("trajectory_end")
            try:
                if env is not None:
                    env.close()
            finally:
                self.events.emit("generation_cache", **session.summary())

    def collect_group(self, task, group_id, seeds, on_candidate=None):
        snapshot = self.backend.snapshot
        rows = []
        for index, seed in enumerate(seeds):
            row = self.collect(task, snapshot, group_id, index, seed)
            if on_candidate:
                on_candidate(row)
            rows.append(row)
        return RolloutGroup(group_id, task.task_id, snapshot.version, tuple(rows))
