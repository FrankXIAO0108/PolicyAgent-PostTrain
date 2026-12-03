"""Client for the versioned PolicyAgent teacher scoring protocol.

POST JSON includes the episode, model version, tokenizer hash, vocabulary size,
capability ('kind') and exact prompt/completion IDs. The reply echoes the
identity and SHA-256 of the canonical request and returns one observation per
emitted position, in order. Each observation binds the position, selected ID
and SHA-256 of its entire causal prefix. The payload field is 'text',
'selected_logprob', 'top_k' (a list of [token_id, logprob]), or 'logits'.
"""
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPConnection, HTTPSConnection
from ipaddress import ip_address
import json
import math
import os
import re
from urllib.parse import urlsplit

from contracts.json_io import canonical
from .credit import token_prefix_hashes
from .local_teacher import ScoredCompletion
from .teacher import Observation, Prediction


SCHEMA = "policyagent-teacher-score-v1"
PAYLOAD = {"text": "text", "selected_logprob": "selected_logprob", "top_k": "top_k", "full_logits": "logits"}


@dataclass(frozen=True)
class HttpScoredCompletion(ScoredCompletion):
    request_sha256: str
    response_sha256: str


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON field in teacher response")
    return value


def _observation(row, expected, model, kind):
    payload = PAYLOAD[kind]
    if not isinstance(row, dict) or set(row) != {"token_position", "token_id", "prefix_sha256", payload}:
        raise ValueError("Observation does not match the requested capability")
    binding = Prediction(expected.episode_id, row["token_position"], row["token_id"], expected.vocab_size,
                         expected.tokenizer_sha256, row["prefix_sha256"])
    if binding != expected:
        raise ValueError("Teacher observation differs from the requested position, token or prefix")
    value = row[payload]
    if kind == "full_logits":
        if not isinstance(value, list):
            raise ValueError("Expected a full logits array")
        value = tuple(value)
    elif kind == "top_k":
        if not isinstance(value, list) or not all(isinstance(pair, list) and len(pair) == 2 for pair in value):
            raise ValueError("Expected top-k [token_id, logprob] pairs")
        if any(type(pair[0]) is not int for pair in value) or len({pair[0] for pair in value}) != len(value):
            raise ValueError("Top-k token IDs must be distinct integers")
        value = dict(value)
    return Observation(binding, "api", model, kind, **{payload: value})


class HttpTeacher:
    """A configured scoring endpoint; no redirects, automatic retries or payload logging."""
    def __init__(self, endpoint, *, expected_model_version, tokenizer_sha256, vocab_size, capability,
                 timeout=30., api_key=None, api_key_env=None, max_response_bytes=64 * 1024 * 1024):
        url = urlsplit(endpoint)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment):
            raise ValueError("Provide an HTTPS teacher endpoint, or a loopback HTTP endpoint")
        host = url.hostname
        if url.scheme == "http":
            # A localhost endpoint always connects directly to a literal loopback address.
            host = "127.0.0.1" if host == "localhost" else host
            try:
                loopback = ip_address(host).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise ValueError("Unencrypted teacher HTTP requires a loopback address")
        if (not isinstance(expected_model_version, str) or not expected_model_version.strip()
                or not isinstance(tokenizer_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", tokenizer_sha256)
                or type(vocab_size) is not int or vocab_size < 1 or capability not in PAYLOAD):
            raise ValueError("Specify a model version, tokenizer fingerprint, vocabulary and supported capability")
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
                or type(max_response_bytes) is not int or max_response_bytes < 1):
            raise ValueError("Invalid HTTP timeout or response byte limit")
        if api_key is not None and api_key_env is not None:
            raise ValueError("Choose one bearer credential source")
        self.model_version, self.tokenizer_sha256 = expected_model_version, tokenizer_sha256.upper()
        self.vocab_size, self.capability = vocab_size, capability
        self._scheme, self._host, self._port, self._path = url.scheme, host, url.port, url.path or "/"
        self._api_key, self._api_key_env = api_key, api_key_env
        self._timeout, self._limit = timeout, max_response_bytes

    def _post(self, raw):
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        secret = self._api_key
        if self._api_key_env is not None:
            secret = os.environ.get(self._api_key_env)
            if not secret:
                raise ValueError("Configured teacher credential is missing")
        if secret is not None:
            if not isinstance(secret, str) or not secret or any(ord(c) < 33 or ord(c) > 126 for c in secret):
                raise ValueError("Invalid teacher bearer credential")
            headers["Authorization"] = "Bearer " + secret
        connect = HTTPSConnection if self._scheme == "https" else HTTPConnection
        conn = connect(self._host, self._port, timeout=self._timeout)
        try:
            conn.request("POST", self._path, body=raw, headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"Teacher returned HTTP {response.status}")
            if response.headers.get_content_type() != "application/json":
                raise ValueError("Teacher response must be JSON")
            data = response.read(self._limit + 1)
            if len(data) > self._limit:
                raise ValueError("Teacher response exceeds the configured byte limit")
            return data
        finally:
            conn.close()

    def score(self, episode_id, prompt_ids, completion_ids):
        prompt, generated = list(prompt_ids), list(completion_ids)
        if (not isinstance(episode_id, str) or not episode_id.strip() or not prompt or not generated or
                any(type(i) is not int or not 0 <= i < self.vocab_size for seq in (prompt, generated) for i in seq)):
            raise ValueError("Supply an episode and nonempty token sequences in the declared vocabulary")
        identity = {"schema_version": SCHEMA, "episode_id": episode_id, "model_version": self.model_version,
                    "tokenizer_sha256": self.tokenizer_sha256, "vocab_size": self.vocab_size, "kind": self.capability}
        raw = canonical({**identity, "prompt_ids": prompt, "completion_ids": generated}).encode()
        request_hash = sha256(raw).hexdigest().upper()
        data = self._post(raw)
        reply = json.loads(data.decode("utf-8"), object_pairs_hook=_object)
        if (not isinstance(reply, dict) or set(reply) != identity.keys() | {"request_sha256", "observations"}
                or type(reply["vocab_size"]) is not int or any(reply[k] != v for k, v in identity.items())
                or reply["request_sha256"] != request_hash):
            raise ValueError("Teacher reply does not bind the request, model, codec and capability")
        rows = reply["observations"]
        if not isinstance(rows, list) or len(rows) != len(generated):
            raise ValueError("Teacher did not return one observation per emitted token")
        hashes = token_prefix_hashes(prompt, generated)
        observations = []
        for pos, (row, token, prefix) in enumerate(zip(rows, generated, hashes, strict=True)):
            key = Prediction(episode_id, pos, token, self.vocab_size, self.tokenizer_sha256, prefix)
            observations.append(_observation(row, key, self.model_version, self.capability))
        return HttpScoredCompletion(tuple(observations), request_hash, sha256(data).hexdigest().upper())
