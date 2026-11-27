"""One shared actor, frozen reference, exact logits sampling. No network."""
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path
from weakref import WeakSet

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..contracts import PolicySnapshot, canonical, digest
from .cache import CACHE_MODES, CacheStateError, GenerationSession
from .config import authorize_device, validate
from .profiling import DeviceProfiler


def weight_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        h.update(canonical([name, str(tensor.dtype), list(tensor.shape)]).encode())
        h.update(tensor.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def local_files_hash(path):
    root = Path(path).resolve()
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob("*")) if p.is_file() and p.suffix in (".json", ".txt", ".model", ".safetensors")}
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Local model must contain safetensors weights")
    return digest(files)


class LocalCausalLM:
    def __init__(self, config, *, training=True, allow_gpu=False, events=None):
        validate(config)
        authorize_device(config, allow_gpu=allow_gpu)
        self.device = torch.device(config["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch/runtime")
        if config.get("profile_gpu", False) and events is None:
            raise ValueError("profile_gpu requires an event sink")
        self.config = config
        self.cache_mode = config.get("cache_mode", "none")
        if self.cache_mode not in CACHE_MODES:
            raise ValueError("Unsupported cache mode")
        self.input_sha256 = local_files_hash(config["model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(config["model_path"], local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("Initial adapter requires a fast tokenizer with serializable identity")
        self.actor = AutoModelForCausalLM.from_pretrained(
            config["model_path"], local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32, attn_implementation="eager").to(self.device)
        self.actor.eval()  # Gradients still work; rollout and scoring must both disable dropout.
        if self.cache_mode != "none":
            required = {"past_key_values", "cache_position", "position_ids", "attention_mask", "use_cache"}
            if not required <= set(inspect.signature(self.actor.forward).parameters):
                raise ValueError("Cached modes require explicit full-prefix cache/position support")
        self.tokenizer_sha256 = digest({"backend": self.tokenizer.backend_tokenizer.to_str(),
                                       "special_tokens": self.tokenizer.special_tokens_map})
        eos = self.actor.generation_config.eos_token_id
        eos = self.tokenizer.eos_token_id if eos is None else eos
        if eos is None:
            raise ValueError("A real EOS token is required; no fabricated termination")
        self.eos_ids = tuple(eos if isinstance(eos, list) else [eos])
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.eos_ids[0]
        self.vocab_size = self.actor.get_input_embeddings().num_embeddings
        if len(self.tokenizer) > self.vocab_size or any(not 0 <= x < self.vocab_size for x in self.eos_ids):
            raise ValueError("Model/tokenizer vocabulary mismatch")
        native_limit = getattr(self.actor.config, "max_position_embeddings", None)
        if native_limit is not None and config["max_context_tokens"] > native_limit:
            raise ValueError("Configured context exceeds model capacity")
        self.reference = deepcopy(self.actor).requires_grad_(False).eval() if training else None
        self.reference_sha256 = weight_hash(self.actor)
        self.version = 0
        self.snapshot = self.make_snapshot()
        self._cache_owner = object()
        self._cache_epoch = 0
        self._sessions = WeakSet()
        self._sampling = False
        self._standalone_index = 0
        self.profiler = DeviceProfiler(self.device, events, enabled=config.get("profile_gpu", False))

    def make_snapshot(self):
        return PolicySnapshot(self.version, "hf_causal_lm", canonical({
            "weights_sha256": weight_hash(self.actor), "tokenizer_sha256": self.tokenizer_sha256,
            "temperature": self.config["temperature"], "protocol": "json-tools-text-v1"}))

    def assert_snapshot(self, expected):
        if self.make_snapshot() != expected:
            raise ValueError("Rollout/learner weights or version changed")

    def _parameter_stamp(self):
        # Detect normal in-place updates/load_state_dict without rehashing all
        # weights per token. Unsupported external .data mutation is not an API.
        return tuple((id(p), p._version) for p in self.actor.parameters())

    def new_generation_session(self, sample_id, snapshot=None):
        expected = self.snapshot if snapshot is None else snapshot
        self.assert_snapshot(expected)
        session = GenerationSession(owner=self._cache_owner, epoch=self._cache_epoch,
                                    policy_sha256=self.snapshot.sha256, parameter_stamp=self._parameter_stamp(),
                                    sample_id=sample_id, mode=self.cache_mode)
        self._sessions.add(session)
        return session

    def invalidate_generation_sessions(self, reason):
        if self._sampling:
            raise CacheStateError("Cannot update/restore weights during generation")
        self._cache_epoch += 1
        for session in list(self._sessions):
            session.close(reason)

    @property
    def active_generation_sessions(self):
        return sum(not session.closed for session in self._sessions)

    def sample_turn(self, prefix, generator, *, budget, session=None, sample_id=None):
        """Same sampler in all three modes. Explicit session is needed across turns."""
        if self._sampling:
            raise CacheStateError("Concurrent or nested generation is not supported")
        temporary = session is None
        if temporary:
            self._standalone_index += 1
            sample_id = f"standalone-{self._standalone_index}"
            session = self.new_generation_session(sample_id)
        session.validate(owner=self._cache_owner, epoch=self._cache_epoch,
                         policy_sha256=self.snapshot.sha256, parameter_stamp=self._parameter_stamp(),
                         sample_id=sample_id)
        self._sampling = True
        try:
            if self.actor.training:
                raise CacheStateError("Sampling requires eval mode")
            session.begin_turn(prefix)
            result = self._sample_turn(prefix, generator, budget=budget, session=session)
            session.end_turn(prefix + result[0], result[2])
            return result
        except BaseException:
            session.close("generation_error")
            raise
        finally:
            self._sampling = False
            if temporary:
                session.close("standalone_end")

    def _sample_turn(self, prefix, generator, *, budget, session):
        ids, logps = [], []
        limit = min(self.config["max_new_tokens_per_turn"], budget)
        with torch.inference_mode():
            for _ in range(limit):
                if len(prefix) + len(ids) >= self.config["max_context_tokens"]:
                    return ids, logps, "CONTEXT_LIMIT"
                stage = "generation_prefill" if session.turn_forwards == 0 else "generation_decode"
                with self.profiler.span(stage, sample_id=session.sample_id, turn=session.turns):
                    logits = session.next_logits(self.actor, prefix + ids)
                log_distribution = (logits.float() / self.config["temperature"]).log_softmax(-1)
                if not bool(torch.isfinite(log_distribution).all()):
                    raise FloatingPointError("Nonfinite sampling distribution")
                token = int(torch.multinomial(log_distribution.exp(), 1, generator=generator).item())
                ids.append(token)
                logps.append(float(log_distribution[token].item()))
                if token in self.eos_ids:
                    return ids, logps, "EOS"
        return ids, logps, "TOKEN_LIMIT"

    def completion_logprobs(self, model, prompt, completion):
        if not prompt or not completion or len(prompt) + len(completion) > self.config["max_context_tokens"]:
            raise ValueError("Invalid exact-token context")
        ids = torch.tensor([list(prompt) + list(completion)], dtype=torch.long, device=self.device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        # Causal shift: position P-1 predicts the first completion token.
        selected = logits[:, len(prompt) - 1:-1, :].float() / self.config["temperature"]
        labels = ids[:, len(prompt):]
        return selected.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
