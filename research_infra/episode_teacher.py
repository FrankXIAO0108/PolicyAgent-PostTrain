"""Collect one whole-response teacher comment for a source episode over HTTP."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from ipaddress import ip_address
import json
import math
import os
import re
from urllib.parse import urlsplit

from contracts.json_io import canonical, canonical_json_sha256
from ._versions import safe_research_value
from .http_teacher import _object
from .tracker import save_json


def _field(value, path):
    for key in path:
        if isinstance(value, dict) and isinstance(key, str) and key in value:
            value = value[key]
        elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            raise ValueError("Missing configured field in teacher reply")
    return value


def _path(segments):
    if not isinstance(segments, (list, tuple)) or any(
        not (isinstance(s, str) and s or type(s) is int and s >= 0) for s in segments
    ):
        raise ValueError("A response path requires JSON keys or nonnegative list indices")
    return tuple(segments)


@dataclass(frozen=True)
class EpisodeTextFeedback:
    episode_id: str
    experiment_id: str | None
    episode_sha256: str
    provider: str
    endpoint: str
    requested_model: str
    reported_model: str | None
    request_sha256: str
    request_binding_sha256: str
    response_sha256: str
    response_media_type: str
    response_text_path: tuple | None
    echoed_request_binding: bool
    text: str

    def as_record(self):
        # Text-only responses carry no evidence for a per-token or training signal.
        return {**asdict(self), "schema_version": "episode-text-feedback-v1", "scope": "episode",
                "token_observations": None, "logprob": None, "reward": None, "advantage": None, "loss": None}

    def save(self, path):
        record = self.as_record()
        save_json(path, {"record": record, "record_sha256": canonical_json_sha256(record)})


class EpisodeTextTeacher:
    """Send the caller's provider-native JSON body and retain only its selected UTF-8 feedback.

    feedback() accepts a portable episode digest and binds it locally to the actual
    synchronous exchange. Providers may, but need not, return that binding in the
    X-Episode-Request-SHA256 header. A model ID in a response is a provider claim.
    """
    tokenizer_sha256 = None

    def __init__(self, endpoint, *, provider, model, text_path=("text",), model_path=None, expected_response_model=None,
                 api_key_env=None, timeout=30.0, max_response_bytes=2 * 1024 * 1024):
        parts = urlsplit(endpoint)
        if (parts.scheme not in {"https", "http"} or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.query or parts.fragment):
            raise ValueError("Expected a teacher URL without embedded credentials, query or fragment")
        if parts.scheme == "http":
            host = "127.0.0.1" if parts.hostname == "localhost" else parts.hostname
            if not ip_address(host).is_loopback:
                raise ValueError("Plain HTTP requires a loopback address")
            if parts.hostname == "localhost":
                endpoint = parts._replace(netloc=host + (f":{parts.port}" if parts.port else "")).geturl()
        if not all(isinstance(s, str) and s.strip() for s in (provider, model)):
            raise ValueError("A provider identity and requested model are required")
        if expected_response_model is not None and (not isinstance(expected_response_model, str) or
                                                    not expected_response_model.strip()):
            raise ValueError("Expected a response model identifier")
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
                or type(max_response_bytes) is not int or max_response_bytes < 1):
            raise ValueError("Invalid HTTP timeout or response limit")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ValueError("Expected a credential environment variable name")
        self.endpoint, self.provider, self.model_version = endpoint, provider, model
        self.text_path = _path(text_path)
        self.model_path = _path(model_path) if model_path is not None else None
        self._expected_response_model = expected_response_model
        self._api_key_env, self._timeout, self._limit = api_key_env, timeout, max_response_bytes

    def feedback(self, episode_id, payload, *, episode_sha256, experiment_id=None):
        """Request once. Return verbatim text plus local source and exchange provenance."""
        import httpx

        if not isinstance(episode_id, str) or not episode_id.strip() or not isinstance(payload, dict):
            raise ValueError("A named episode and a provider-native JSON object are required")
        if not isinstance(episode_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", episode_sha256):
            raise ValueError("A source episode SHA-256 is required")
        if experiment_id is not None and (not isinstance(experiment_id, str) or not experiment_id.strip()):
            raise ValueError("Expected a valid experiment identity")
        if payload.get("model", self.model_version) != self.model_version or payload.get("episode_id", episode_id) != episode_id:
            raise ValueError("Request model or episode disagrees with the configured episode teacher")
        safe_research_value(payload)
        body = canonical(payload).encode()
        body_hash = sha256(body).hexdigest().upper()
        episode_sha256 = episode_sha256.upper()
        if (payload.get("experiment_id", experiment_id) != experiment_id
                or str(payload.get("episode_sha256", episode_sha256)).upper() != episode_sha256):
            raise ValueError("Request carries a different source episode")
        binding = canonical_json_sha256({"episode_id": episode_id, "experiment_id": experiment_id, "episode_sha256": episode_sha256,
                                         "provider": self.provider, "endpoint": self.endpoint,
                                         "requested_model": self.model_version, "request_sha256": body_hash})
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/plain",
                   "X-Episode-Request-SHA256": binding}
        if self._api_key_env is not None:
            secret = os.environ.get(self._api_key_env)
            if not secret or any(ord(c) < 33 or ord(c) > 126 for c in secret):
                raise ValueError("Missing or invalid configured teacher credential")
            headers["Authorization"] = "Bearer " + secret
        with httpx.Client(timeout=self._timeout, trust_env=False, follow_redirects=False) as client:
            with client.stream("POST", self.endpoint, content=body, headers=headers) as reply:
                if reply.status_code != 200:
                    raise ValueError(f"Teacher returned HTTP {reply.status_code}")
                media = reply.headers.get("content-type", "").partition(";")[0].strip().lower()
                echo = reply.headers.get("x-episode-request-sha256")
                response_model_header = reply.headers.get("x-teacher-model")
                if echo is not None and echo.upper() != binding:
                    raise ValueError("Teacher response belongs to a different episode request")
                chunks = bytearray()
                for chunk in reply.iter_bytes(chunk_size=min(65536, self._limit + 1)):
                    if len(chunks) + len(chunk) > self._limit:
                        raise ValueError("Teacher response exceeds its byte limit")
                    chunks.extend(chunk)
        reported = None
        if media == "text/plain":
            if self.model_path is not None:
                raise ValueError("Plain text cannot attest the configured response model field")
            text, path = chunks.decode("utf-8"), None
        elif media == "application/json" or media.endswith("+json"):
            data = json.loads(chunks.decode("utf-8"), object_pairs_hook=_object)
            path = self.text_path
            text = _field(data, path)
            if isinstance(data, dict):
                if (data.get("episode_id", episode_id) != episode_id or data.get("experiment_id", experiment_id) != experiment_id
                        or str(data.get("episode_sha256", episode_sha256)).upper() != episode_sha256
                        or str(data.get("request_sha256", body_hash)).upper() != body_hash):
                    raise ValueError("Teacher response names a different request or episode")
            if self.model_path is not None:
                reported = _field(data, self.model_path)
            elif isinstance(data, dict) and "model" in data:
                reported = data["model"]
            if (self.model_path is not None or isinstance(data, dict) and "model" in data) and not isinstance(reported, str):
                raise ValueError("Teacher reported a different model or omitted its required identity")
        else:
            raise ValueError("Expected UTF-8 text/plain or a JSON teacher response")
        if response_model_header is not None:
            if reported is not None and response_model_header != reported:
                raise ValueError("Teacher response model declarations disagree")
            reported = response_model_header
        if (reported is not None or self._expected_response_model is not None) and reported != (
                self._expected_response_model or self.model_version):
            raise ValueError("Teacher reported a different model or omitted its required identity")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Teacher feedback must be one nonempty text response")
        safe_research_value(text)
        return EpisodeTextFeedback(episode_id, experiment_id, episode_sha256, self.provider, self.endpoint, self.model_version, reported,
                                   body_hash, binding, sha256(chunks).hexdigest().upper(), media, path, echo is not None, text)

    def score(self, episode_id, prompt_ids, completion_ids):
        raise ValueError("Whole-episode feedback supplies no per-token observations or full KL")


def main(argv=None):
    import argparse
    from pathlib import Path

    from .tracker import read_json
    from .trajectory import episode_digest, read_episodes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="endpoint, provider, model and optional JSON paths")
    parser.add_argument("--episodes", type=Path, required=True, help="portable source episodes in JSONL format")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--request", type=Path, required=True, help="provider-native JSON request body")
    parser.add_argument("--output", type=Path, required=True, help="new receipt directory")
    args = parser.parse_args(argv)
    teacher = EpisodeTextTeacher(**read_json(args.config))
    payload = read_json(args.request)
    rows = read_episodes(args.episodes, experiment_id=args.experiment_id, episode_id=args.episode_id)
    if len(rows) != 1:
        raise ValueError("Expected exactly one matching source episode")
    episode = rows[0]
    source_hash = episode_digest(episode)
    safe_research_value(payload)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "request.json", {"episode_id": episode.episode_id, "experiment_id": episode.experiment_id,
              "episode_sha256": source_hash, "provider": teacher.provider, "endpoint": teacher.endpoint,
              "requested_model": teacher.model_version, "request_sha256": canonical_json_sha256(payload)})
    try:
        comment = teacher.feedback(episode.episode_id, payload, episode_sha256=source_hash,
                                   experiment_id=episode.experiment_id)
        comment.save(args.output / "feedback.json")
    except Exception as exc:
        save_json(args.output / "error.json", {"status": "failed", "error_type": type(exc).__name__})
        raise
    print(json.dumps({"episode_id": episode.episode_id, "output": str(args.output / "feedback.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
