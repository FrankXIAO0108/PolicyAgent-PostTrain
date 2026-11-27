"""Sequential rollout worker; all environments are private to one candidate."""
import random

from .contracts import RolloutGroup, Task, Trajectory, Transition


class RolloutFailure(RuntimeError):
    def __init__(self, reason, sample_id, transitions):
        super().__init__(reason)
        self.sample_id, self.transitions = sample_id, tuple(transitions)


class RolloutWorker:
    def __init__(self, environment_factory, events, max_steps, max_tokens):
        self.environment_factory, self.events = environment_factory, events
        self.max_steps, self.max_tokens = max_steps, max_tokens

    def collect(self, task: Task, policy, group_id: str, candidate: int, seed: int) -> Trajectory:
        sample_id = f"{group_id}/c{candidate}"
        env = self.environment_factory()
        transitions, tokens, mask, old_logps = [], [], [], []
        rng = random.Random(seed)
        try:
            with self.events.span("environment_reset", sample_id=sample_id):
                observation = env.reset(task)
            for _ in range(self.max_steps):
                with self.events.span("policy_act", sample_id=sample_id):
                    action = policy.act(observation, rng)
                if len(action.token_ids) != len(action.logprobs) or not action.token_ids:
                    raise RolloutFailure("Invalid generation tokens", sample_id, transitions)
                if len(tokens) + len(action.token_ids) > self.max_tokens:
                    raise RolloutFailure("Completion budget exceeded", sample_id, transitions)
                with self.events.span("tool_step", sample_id=sample_id):
                    result = env.step(action)
                transitions.append(Transition(action, result))
                tokens.extend(action.token_ids)
                mask.extend([1] * len(action.token_ids))
                old_logps.extend(action.logprobs)
                tokens.extend(result.observation_ids)
                mask.extend([0] * len(result.observation_ids))
                old_logps.extend([0.0] * len(result.observation_ids))
                if len(tokens) > self.max_tokens:
                    raise RolloutFailure("Observation exceeds budget", sample_id, transitions)
                if result.done:
                    row = Trajectory(sample_id, group_id, task.task_id, candidate,
                                     policy.snapshot.version, policy.snapshot.sha256,
                                     policy.snapshot.backend, seed, tuple(tokens), tuple(mask),
                                     tuple(old_logps), tuple(transitions), result.reward, "ENV_TERMINAL")
                    row.validate()
                    return row
                observation = result
            raise RolloutFailure("Step budget exceeded", sample_id, transitions)
        except Exception as exc:
            if isinstance(exc, RolloutFailure):
                raise
            raise RolloutFailure(type(exc).__name__, sample_id, transitions) from exc
        finally:
            env.close()

    def collect_group(self, task, policy, group_id, seeds, on_candidate=None):
        rows = []
        for i, seed in enumerate(seeds):
            row = self.collect(task, policy, group_id, i, seed)
            if on_candidate is not None:
                on_candidate(row)
            rows.append(row)
        return RolloutGroup(group_id, task.task_id, policy.snapshot.version, tuple(rows))

