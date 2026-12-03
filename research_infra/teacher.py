"""Capability-checked local/API observations at one precisely identified prediction position."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from contracts.json_io import canonical_json_sha256
from .credit import Token, finite


@dataclass(frozen=True)
class Prediction:
    episode_id: str
    token_position: int
    token_id: int
    vocab_size: int
    tokenizer_sha256: str
    prefix_sha256: str

    @classmethod
    def at(cls, token: Token, prefix_ids, *, vocab_size, tokenizer_sha256):
        ids = list(prefix_ids)
        if type(vocab_size) is not int or vocab_size < 1 or not ids or any(
                type(i) is not int or not 0 <= i < vocab_size for i in ids):
            raise ValueError("A nonempty exact-token prefix within the vocabulary is required")
        return cls(token.episode_id, token.token_position, token.token_id, vocab_size,
                   tokenizer_sha256, canonical_json_sha256(ids))

    def __post_init__(self):
        if (not self.episode_id or type(self.token_position) is not int or self.token_position < 0
                or type(self.vocab_size) is not int or self.vocab_size < 1
                or type(self.token_id) is not int or not 0 <= self.token_id < self.vocab_size):
            raise ValueError("Invalid prediction identity")
        for value in (self.tokenizer_sha256, self.prefix_sha256):
            if not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value):
                raise ValueError("Missing prefix/tokenizer fingerprint")
        object.__setattr__(self, "tokenizer_sha256", self.tokenizer_sha256.upper())
        object.__setattr__(self, "prefix_sha256", self.prefix_sha256.upper())


@dataclass(frozen=True)
class Observation:
    binding: Prediction
    backend: Literal["local", "api"]
    model_version: str
    kind: Literal["text", "selected_logprob", "top_k", "full_logits"]
    text: str | None = None
    selected_logprob: float | None = None
    top_k: dict[int, float] = field(default_factory=dict)
    logits: tuple[float, ...] = ()

    def __post_init__(self):
        if self.backend not in {"local", "api"} or not isinstance(self.model_version, str) or not self.model_version:
            raise ValueError("Missing provider identity")
        modes = {"text": self.text is not None, "selected_logprob": self.selected_logprob is not None,
                 "top_k": bool(self.top_k), "full_logits": bool(self.logits)}
        if {k for k, present in modes.items() if present} != {self.kind}:
            raise ValueError("Only the declared observation capability may provide values")
        if self.text is not None and not isinstance(self.text, str):
            raise ValueError("Text teacher needs a string response")
        if any(type(i) is not int or not 0 <= i < self.binding.vocab_size for i in self.top_k):
            raise ValueError("Top-k token ID outside vocabulary")
        scores = list(self.top_k.values())
        if self.selected_logprob is not None:
            scores.append(self.selected_logprob)
        if any(not finite(v) or v > 0 for v in scores) or sum(math.exp(v) for v in self.top_k.values()) > 1 + 1e-6:
            raise ValueError("Invalid observed log probability or top-k mass")
        if self.logits and (len(self.logits) != self.binding.vocab_size or not all(finite(x) for x in self.logits)):
            raise ValueError("Full logits must contain one finite value per vocabulary item")

    def _log_softmax(self):
        self.__post_init__()
        if self.kind != "full_logits":
            raise ValueError("Exact distribution requires full logits")
        m = max(self.logits)
        z = math.log(sum(math.exp(x - m) for x in self.logits))
        scores = [(x - m) - z for x in self.logits]
        if not all(math.isfinite(x) for x in scores):
            raise ValueError("Log distribution exceeds numeric range")
        return scores

    def chosen(self):
        self.__post_init__()
        if self.kind == "full_logits":
            return self._log_softmax()[self.binding.token_id]
        if self.kind == "top_k":
            return self.top_k.get(self.binding.token_id)
        return self.selected_logprob


class ScoreProvider(Protocol):
    """An adapter may return recorded API responses or scores from a local model."""
    def observe(self, prediction: Prediction) -> Observation: ...


def attach(token, prediction, observation, *, role, expected_model=None):
    field_by_role = {"student": "logprob", "old": "old_logprob",
                     "reference": "reference_logprob", "teacher": "teacher_logprob"}
    if expected_model is not None and observation.model_version != expected_model:
        raise ValueError("Unexpected model version for the requested role")
    if role not in field_by_role or not token.mask or observation.binding != prediction or (
        token.episode_id, token.token_position, token.token_id
    ) != (prediction.episode_id, prediction.token_position, prediction.token_id):
        raise ValueError("Incompatible role, token, tokenizer or conditioning prefix")
    key = field_by_role[role]
    if token.tokenizer_sha256 is not None:
        if (token.tokenizer_sha256.upper(), token.prefix_sha256.upper()) != (
            prediction.tokenizer_sha256, prediction.prefix_sha256
        ):
            raise ValueError("Score from a different tokenizer or prefix")
    elif any(getattr(token, k) is not None for k in field_by_role.values()):
        raise ValueError("Existing scores lack the tokenizer/prefix binding needed for alignment")
    sources = dict(token.sources)
    models = dict(token.score_models)
    sources.pop("loss", None)
    sources.pop(key, None)
    models.pop(key, None)
    value = observation.chosen()
    if value is not None:
        sources[key] = (f"{observation.backend}/{observation.model_version}/{observation.kind}"
                        f"/{prediction.tokenizer_sha256}/{prediction.prefix_sha256}")
        models[key] = observation.model_version
    return replace(token, **{key: value}, loss=None, sources=sources, score_models=models,
                   tokenizer_sha256=prediction.tokenizer_sha256, prefix_sha256=prediction.prefix_sha256)


def full_kl(target, student):
    """Forward KL(target || student), conditioned on the identical tokenizer and prefix."""
    if target.binding != student.binding:
        raise ValueError("Vocabulary or context mismatch")
    p, q = target._log_softmax(), student._log_softmax()
    result = math.fsum(math.exp(x) * (x - y) for x, y in zip(p, q, strict=True))
    if not math.isfinite(result):
        raise ValueError("KL exceeds numeric range")
    return max(0., result)
