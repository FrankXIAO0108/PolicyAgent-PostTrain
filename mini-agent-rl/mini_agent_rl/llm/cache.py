"""Inference-only, append-only cache sessions. One session belongs to one trajectory.

No padding/batching/sliding-window/offloaded cache support is claimed here.
Counters describe work/tensor storage, not GPU memory or performance speedup.
"""
import torch

CACHE_MODES = ("none", "turn", "trajectory")


class CacheStateError(RuntimeError):
    pass


def cache_length(past):
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    if isinstance(past, tuple) and past:
        return int(past[0][0].shape[-2])
    raise CacheStateError("Model returned an unsupported/missing KV cache")


def kv_bytes(past):
    if hasattr(past, "layers"):
        tensors = [getattr(layer, name, None) for layer in past.layers for name in ("keys", "values")]
    elif isinstance(past, tuple):
        tensors = [tensor for layer in past for tensor in layer[:2]]
    else:
        raise CacheStateError("Cannot account for this cache type")
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


class GenerationSession:
    def __init__(self, *, owner, epoch, policy_sha256, parameter_stamp, sample_id, mode):
        if mode not in CACHE_MODES or not isinstance(sample_id, str) or not sample_id:
            raise ValueError("Invalid cache mode/trajectory identity")
        self.owner, self.epoch = owner, epoch
        self.policy_sha256, self.parameter_stamp = policy_sha256, parameter_stamp
        self.sample_id, self.mode = sample_id, mode
        self.past = None
        self.processed = ()
        self.expected_prefix = ()
        self.closed, self.close_reason = False, None
        self.turns, self.turn_forwards = 0, 0
        self.counts = {key: 0 for key in (
            "forward_calls", "processed_input_tokens", "prefill_input_tokens", "decode_input_tokens",
            "cross_turn_reused_tokens", "peak_cache_tokens", "peak_kv_tensor_bytes")}

    def validate(self, *, owner, epoch, policy_sha256, parameter_stamp, sample_id):
        if self.closed:
            raise CacheStateError(f"Session closed: {self.close_reason}")
        if self.owner is not owner or self.sample_id != sample_id:
            # A bad caller must not destroy another trajectory's live session.
            raise CacheStateError("Cache belongs to another backend/trajectory")
        if (self.epoch, self.policy_sha256, self.parameter_stamp) != (epoch, policy_sha256, parameter_stamp):
            self.close("stale_policy")
            raise CacheStateError("Cache policy version/parameters are stale")

    def _clear(self):
        self.past = None
        self.processed = ()

    def close(self, reason="trajectory_end"):
        self._clear()
        self.expected_prefix = ()
        if not self.closed:
            self.close_reason = reason
        self.closed = True

    def begin_turn(self, prefix):
        if self.closed:
            raise CacheStateError("Closed cache")
        if not prefix or any(type(x) is not int or x < 0 for x in prefix):
            self.close("invalid_prefix")
            raise CacheStateError("Expected a nonempty, unpadded token sequence")
        prefix = tuple(prefix)
        if self.expected_prefix and prefix[:len(self.expected_prefix)] != self.expected_prefix:
            self.close("prefix_changed")
            raise CacheStateError("History changed; cache continuation must be append-only")
        if self.mode != "trajectory":
            self._clear()
        self.turns += 1
        self.turn_forwards = 0

    def next_logits(self, actor, full_tokens):
        if self.closed or torch.is_grad_enabled():
            raise CacheStateError("Cache forward requires an open inference-only session")
        full = tuple(full_tokens)
        cached = len(self.processed)
        if self.mode == "none":
            delta, cached = full, 0
        else:
            if full[:cached] != self.processed or len(full) <= cached:
                self.close("invalid_delta")
                raise CacheStateError("Cached prefix changed or has no new token")
            if self.past is not None and cache_length(self.past) != cached:
                self.close("invalid_cache_length")
                raise CacheStateError("KV length and token cursor disagree")
            delta = full[cached:]
        device = next(actor.parameters()).device
        ids = torch.tensor([delta], dtype=torch.long, device=device)
        # The mask covers cached + new tokens. Positions refer to absolute
        # unpadded indices, including EOS and tool/host suffixes.
        kwargs = {"input_ids": ids, "attention_mask": torch.ones((1, len(full)), dtype=torch.long, device=device),
                  "use_cache": self.mode != "none"}
        if self.mode != "none":
            position = torch.arange(cached, len(full), dtype=torch.long, device=device)
            kwargs.update(past_key_values=self.past, cache_position=position, position_ids=position.unsqueeze(0))
        output = actor(**kwargs)
        if self.mode != "none":
            self.past = output.past_key_values
            if cache_length(self.past) != len(full):
                self.close("unsupported_cache_length")
                raise CacheStateError("Only full-prefix caches are supported")
            self.processed = full
            self.counts["peak_cache_tokens"] = max(self.counts["peak_cache_tokens"], len(full))
            self.counts["peak_kv_tensor_bytes"] = max(self.counts["peak_kv_tensor_bytes"], kv_bytes(self.past))
        self.counts["forward_calls"] += 1
        self.counts["processed_input_tokens"] += len(delta)
        stage = "prefill_input_tokens" if self.turn_forwards == 0 else "decode_input_tokens"
        self.counts[stage] += len(delta)
        if self.mode == "trajectory" and self.turns > 1 and self.turn_forwards == 0:
            self.counts["cross_turn_reused_tokens"] += cached
        self.turn_forwards += 1
        return output.logits[0, -1]

    def end_turn(self, full_history, stop):
        self.expected_prefix = tuple(full_history)
        # The last emitted token (usually EOS) has NOT been forwarded yet.
        # processed remains one token behind; next turn feeds that token too.
        if stop != "EOS":
            self.close(stop)
        elif self.mode != "trajectory":
            self._clear()

    def summary(self):
        return {"cache_mode": self.mode, "sample_id": self.sample_id, "turns": self.turns,
                **self.counts, "closed": self.closed, "close_reason": self.close_reason}
