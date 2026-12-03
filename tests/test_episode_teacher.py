from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading

import pytest

from contracts.json_io import canonical_json_sha256
from research_infra.episode_teacher import EpisodeTextTeacher, main
from research_infra.tracker import read_json, save_json
from research_infra.trajectory import Episode, episode_digest, write_episodes


@contextmanager
def service(respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = self.rfile.read(int(self.headers["Content-Length"]))
            status, media, body, headers = respond(request, self.headers)
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .005}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/review"
        finally:
            server.shutdown()
            thread.join(5)


EPISODE_SHA = "12" * 32
PAYLOAD = {"model": "fixture", "messages": [{"role": "user", "content": "Assess the final tool action."}]}
FEEDBACK = "  动作的方向正确。\n请核实终态。  "


def response(media, value, headers=None, status=200):
    raw = json.dumps(value, ensure_ascii=False).encode() if media == "application/json" else value.encode()
    return status, media, raw, headers or {}


def client(endpoint, **kwargs):
    return EpisodeTextTeacher(endpoint, provider="loopback-fixture", model="fixture", **kwargs)


def measure():
    calls = []

    def respond(raw, headers):
        # Existing providers need only accept their original request body.
        assert json.loads(raw) == PAYLOAD
        calls.append(raw)
        if len(calls) < 3:
            return response("text/plain", FEEDBACK)
        return response("application/json", {"choices": [{"message": {"content": FEEDBACK}}],
                                             "model": "fixture-rev1", "request_sha256": sha256(raw).hexdigest().upper()},
                        {"X-Episode-Request-SHA256": headers["X-Episode-Request-SHA256"]})

    with service(respond) as endpoint:
        plain = client(endpoint)
        one = plain.feedback("first", PAYLOAD, episode_sha256=EPISODE_SHA)
        two = plain.feedback("second", PAYLOAD, episode_sha256="34" * 32)
        mapped = client(endpoint, text_path=["choices", 0, "message", "content"],
                        model_path=["model"], expected_response_model="fixture-rev1")
        three = mapped.feedback("third", PAYLOAD, episode_sha256="56" * 32)
        with pytest.raises(ValueError, match="no per-token"):
            plain.score("first", [1], [2, 3])
    assert one.text == two.text == three.text == FEEDBACK
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]
    assert one.request_sha256 == two.request_sha256 == sha256(calls[0]).hexdigest().upper()
    assert one.request_binding_sha256 != two.request_binding_sha256
    assert one.reported_model is None and not one.echoed_request_binding
    assert three.reported_model == "fixture-rev1" and three.echoed_request_binding
    assert three.response_sha256 != one.response_sha256 == sha256(FEEDBACK.encode()).hexdigest().upper()
    for receipt in (one, two, three):
        assert receipt.as_record()["scope"] == "episode"
        assert all(receipt.as_record()[k] is None for k in ("token_observations", "logprob", "reward", "advantage", "loss"))
    return {"schema_version": "episode-text-loopback-check-v1", "provider_calls": len(calls), "scope": "127.0.0.1",
            "input_payload_sha256": one.request_sha256, "plain_response_sha256": one.response_sha256,
            "json_response_sha256": three.response_sha256, "episodes_with_whole_text": 3, "aligned_tokens": 0,
            "plain_reported_model": one.reported_model, "json_reported_model": three.reported_model,
            "bound_source_episode_digests": [f.episode_sha256 for f in (one, two, three)],
            "same_payload_different_episode_bindings": one.request_binding_sha256 != two.request_binding_sha256,
            "json_server_echo_validated": three.echoed_request_binding}


def test_plain_and_json_whole_responses():
    assert measure()["provider_calls"] == 3


@pytest.mark.parametrize("body,media,headers,pattern", [
    (" \n", "text/plain", {}, "nonempty"),
    ({"text": ""}, "application/json", {}, "nonempty"),
    ({"wrong": "x"}, "application/json", {}, "Missing configured"),
    ({"text": "x", "model": "wrong"}, "application/json", {}, "different model"),
    ({"text": "x", "model": None}, "application/json", {}, "different model"),
    ({"text": "x", "episode_id": "wrong"}, "application/json", {}, "different request or episode"),
    ({"text": "x", "request_sha256": "bad"}, "application/json", {}, "different request or episode"),
    ("text", "text/plain", {"X-Episode-Request-SHA256": "bad"}, "different episode request"),
    ("<html>failure</html>", "text/html", {}, "text/plain"),
])
def test_mismatched_or_empty_response(body, media, headers, pattern):
    with service(lambda *_: response(media, body, headers)) as endpoint, pytest.raises(ValueError, match=pattern):
        client(endpoint).feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)


def test_json_string_root_and_declared_model_requirement():
    with service(lambda *_: response("application/json", FEEDBACK)) as endpoint:
        feedback = client(endpoint, text_path=()).feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)
        assert feedback.text == FEEDBACK and feedback.reported_model is None
        with pytest.raises(ValueError, match="omitted"):
            client(endpoint, text_path=(), expected_response_model="fixture-rev1").feedback(
                "e", PAYLOAD, episode_sha256=EPISODE_SHA)


def test_rejects_foreign_source_even_when_same_episode_name():
    obj = {"text": "looks plausible", "episode_id": "e", "episode_sha256": "0" * 64}
    with service(lambda *_: response("application/json", obj)) as endpoint, pytest.raises(ValueError, match="different request"):
        client(endpoint).feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)


def test_model_version_in_header_and_conflicting_claims():
    with service(lambda *_: response("text/plain", "OK", {"X-Teacher-Model": "rev2"})) as endpoint:
        reply = client(endpoint, expected_response_model="rev2").feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)
        assert reply.requested_model == "fixture" and reply.reported_model == "rev2"
    obj = {"text": "OK", "model": "fixture"}
    with service(lambda *_: response("application/json", obj, {"X-Teacher-Model": "wrong"})) as endpoint:
        with pytest.raises(ValueError, match="declarations disagree"):
            client(endpoint).feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)


def test_text_receipt_cannot_be_used_as_opd_target():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from research_infra import sft_lm as lm
    from research_infra.opd_cpu import run_opd

    calls = []
    def respond(*args):
        calls.append(True)
        return response("text/plain", FEEDBACK)
    with lm.cpu_session(), service(respond) as endpoint:
        teacher = client(endpoint)
        assert teacher.feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA).as_record()["logprob"] is None
        model = lm.new_model(7, {"context_length": 12, "width": 8, "heads": 1, "layers": 1})
        frozen = lm.weights_sha256(model)
        with pytest.raises(ValueError, match="tokenizer|per-token"):
            run_opd(model, teacher, [{"task_id": "t", "input": "x"}], steps=1, batch_size=1,
                    learning_rate=.0005, max_new_tokens=2, update_student=True)
        assert lm.weights_sha256(model) == frozen and len(calls) == 1


def test_http_limits_and_no_credential_forwarding(monkeypatch):
    extras = []
    with service(lambda *_: (extras.append(True), response("text/plain", "bad"))[-1]) as other:
        def redirect(raw, headers):
            assert headers["Authorization"] == "Bearer test-fixture"
            return response("text/plain", "private-error", {"Location": other}, 307)
        monkeypatch.setenv("EPISODE_TEST_KEY", "test-fixture")
        with service(redirect) as endpoint, pytest.raises(ValueError, match="307") as exc:
            client(endpoint, api_key_env="EPISODE_TEST_KEY").feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)
        assert not extras and "private-error" not in str(exc.value)
    with service(lambda *_: response("text/plain", "abcde")) as endpoint, pytest.raises(ValueError, match="byte limit"):
        client(endpoint, max_response_bytes=4).feedback("e", PAYLOAD, episode_sha256=EPISODE_SHA)


def test_cli_binds_verified_episode_and_exclusively_writes(tmp_path):
    ep = Episode(experiment_id="run1", episode_id="trial1", task_id="return", model_name="student", benchmark="mock",
                 task_category="return", steps=[])
    episodes, request, cfg, out = (tmp_path / p for p in ("ep.jsonl", "request.json", "cfg.json", "receipt"))
    write_episodes(episodes, [ep])
    save_json(request, PAYLOAD)
    calls = []
    def respond(*args):
        calls.append(True)
        return response("text/plain", FEEDBACK)
    with service(respond) as endpoint:
        save_json(cfg, {"endpoint": endpoint, "provider": "dev", "model": "fixture"})
        argv = ["--config", str(cfg), "--episodes", str(episodes), "--episode-id", "trial1", "--experiment-id", "run1",
                "--request", str(request), "--output", str(out)]
        assert main(argv) == 0
        with pytest.raises(FileExistsError):
            main(argv)
        assert len(calls) == 1
    obj = read_json(out / "feedback.json")
    assert obj["record_sha256"] == canonical_json_sha256(obj["record"])
    assert (obj["record"]["episode_id"], obj["record"]["experiment_id"], obj["record"]["episode_sha256"]) == (
        ep.episode_id, ep.experiment_id, episode_digest(ep))
    assert obj["record"]["text"] == FEEDBACK and obj["record"]["token_observations"] is None
