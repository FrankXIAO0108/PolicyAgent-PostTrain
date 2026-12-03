from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
import json
import threading

import pytest

from contracts.json_io import canonical, canonical_json_sha256
from contracts.provenance import ROOT
from research_infra import sft_lm as lm
from research_infra.http_teacher import HttpTeacher, SCHEMA
from research_infra.local_teacher import LocalTeacher
from research_infra.opd_cpu import run_opd
from research_infra.sft_token_evidence import CODEC_SHA256
from research_infra.teacher import full_kl
from research_infra.tracker import read_json


@contextmanager
def loopback(respond):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, body, headers = respond(data, self.headers)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            raw = canonical(body).encode()
            self.send_header("Content-Length", str(len(raw)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/score"
        finally:
            server.shutdown()
            thread.join(timeout=5)


def reply(req, payloads):
    identity = {k: req[k] for k in ("schema_version", "episode_id", "model_version", "kind", "tokenizer_sha256", "vocab_size")}
    prefix = list(req["prompt_ids"])
    rows = []
    for i, (token, payload) in enumerate(zip(req["completion_ids"], payloads, strict=True)):
        rows.append({"token_position": i, "token_id": token, "prefix_sha256": canonical_json_sha256(prefix), **payload})
        prefix.append(token)
    return {**identity, "request_sha256": canonical_json_sha256(req), "observations": rows}


def fixture_client(endpoint, kind, **kwargs):
    return HttpTeacher(endpoint, expected_model_version="fixture/v1", tokenizer_sha256="a" * 64,
                       vocab_size=4, capability=kind, **kwargs)


@pytest.mark.parametrize(("kind", "payload", "chosen"), [
    ("text", {"text": "a suggestion"}, None),
    ("selected_logprob", {"selected_logprob": -1.5}, -1.5),
    ("top_k", {"top_k": [[1, -.8], [3, -1.4]]}, None),
    ("top_k", {"top_k": [[2, -.8], [3, -1.4]]}, -.8),
    ("full_logits", {"logits": [0., 0., 0., 0.]}, -1.3862943611198906),
])
def test_capabilities_over_http(monkeypatch, kind, payload, chosen):
    credentials = []
    def respond(req, headers):
        credentials.append(headers.get("Authorization") == "Bearer fixture-token")
        assert req["schema_version"] == SCHEMA
        assert "fixture-token" not in canonical(req)
        return 200, reply(req, [payload]), {}

    monkeypatch.setenv("FIXTURE_HTTP_TEACHER_KEY", "fixture-token")
    with loopback(respond) as endpoint:
        client = fixture_client(endpoint, kind, api_key_env="FIXTURE_HTTP_TEACHER_KEY")
        scored = client.score("e", [0, 1], [2])
    obs, = scored.observations
    assert credentials == [True]
    assert scored.observe(obs.binding) is obs and obs.backend == "api" and obs.kind == kind
    assert obs.chosen() == chosen
    if kind == "text":
        assert obs.text == payload["text"]
    if kind != "full_logits":
        with pytest.raises(ValueError, match="full logits"):
            full_kl(obs, obs)


@pytest.mark.parametrize("mutation", ["request", "model", "codec", "episode", "kind", "missing", "position", "prefix",
                                      "selected_token", "wrong_payload", "incomplete_logits", "duplicate_top_k"])
def test_incomplete_or_misaligned_reply_fails(mutation):
    kind = "top_k" if mutation == "duplicate_top_k" else "full_logits"
    def respond(req, headers):
        body = reply(req, [{"logits": [0.] * 4}])
        row, = body["observations"]
        if mutation in {"request", "model", "codec", "episode", "kind"}:
            body[{"request": "request_sha256", "model": "model_version", "codec": "tokenizer_sha256",
                  "episode": "episode_id", "kind": "kind"}[mutation]] = "different"
        elif mutation == "missing":
            body["observations"].clear()
        elif mutation == "duplicate_top_k":
            del row["logits"]
            row["top_k"] = [[1, -2.], [1, -3.]]
        else:
            row.update({"position": {"token_position": 1}, "prefix": {"prefix_sha256": "f" * 64},
                        "selected_token": {"token_id": 3}, "wrong_payload": {"text": "reply"},
                        "incomplete_logits": {"logits": [0.] * 3}}[mutation])
        return 200, body, {}
    with loopback(respond) as endpoint, pytest.raises(ValueError):
        fixture_client(endpoint, kind).score("e", [0, 1], [2])


def test_http_secret_is_not_redirected_or_echoed():
    redirected = []
    with loopback(lambda req, headers: (redirected.append(True) or 200, {}, {})) as target:
        with loopback(lambda req, headers: (307, {"error": "private fixture-token"}, {"Location": target})) as endpoint:
            with pytest.raises(ValueError, match="HTTP 307") as err:
                fixture_client(endpoint, "text", api_key="fixture-token").score("e", [0], [1])
    assert not redirected and "fixture-token" not in str(err.value)
    for endpoint in ("http://192.0.2.1/score", "http://service.invalid/score", "https://user:token@service.invalid/score"):
        with pytest.raises(ValueError):
            fixture_client(endpoint, "text")


@pytest.mark.parametrize("kind,payload", [("text", {"text": "do not infer probabilities"}),
                                           ("top_k", {"top_k": [[1, -.3]]})])
def test_partial_http_scores_cannot_update_opd_student(kind, payload):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    def respond(req, headers):
        return 200, reply(req, [payload] * len(req["completion_ids"])), {}

    with lm.cpu_session(), loopback(respond) as endpoint:
        backend = HttpTeacher(endpoint, expected_model_version="partial/v1", tokenizer_sha256=CODEC_SHA256,
                              capability=kind, vocab_size=lm.VOCAB_SIZE)
        actor = lm.new_model(3, {"context_length": 24, "width": 8, "heads": 1, "layers": 1})
        before = lm.weights_sha256(actor)
        with pytest.raises(ValueError, match="incomplete vocabulary"):
            run_opd(actor, backend, [{"task_id": "cpu-smoke", "input": "x"}], steps=1, batch_size=1,
                    learning_rate=.0005, max_new_tokens=2, update_student=True)
        assert lm.weights_sha256(actor) == before


def loopback_gpt2_receipt():
    """Equivalent direct and wire-scored OPD updates on a frozen teacher and identical students."""
    root = ROOT / "experiments/20261130_sft_mixture_cpu/runs"
    teacher_run = root / "2b7c178fd89e42e48094bd95fea43e77"
    student_run = root / "e531a17b6d85478796a90b5b0e8a7ff6"
    expected = read_json(teacher_run / "training.json")["final_sha256"]
    teacher = LocalTeacher(teacher_run / "checkpoint", expected_model_sha256=expected)
    receipts = []

    def respond(req, headers):
        assert req["tokenizer_sha256"] == teacher.tokenizer_sha256 and req["model_version"] == expected
        local = teacher.score(req["episode_id"], req["prompt_ids"], req["completion_ids"])
        if req["kind"] == "full_logits":
            payloads = [{"logits": obs.logits} for obs in local.observations]
        elif req["kind"] == "selected_logprob":
            payloads = [{"selected_logprob": obs.chosen()} for obs in local.observations]
        elif req["kind"] == "top_k":
            payloads = []
            for obs in local.observations:
                logps = obs._log_softmax()
                top = sorted(range(len(logps)), key=logps.__getitem__, reverse=True)[:2]
                payloads.append({"top_k": [[i, logps[i]] for i in top]})
        else:
            # Independent fixed text from the fixture, never a decode of the student's selected token.
            payloads = [{"text": "Independent teacher fixture feedback."} for _ in local.observations]
        body = reply(req, payloads)
        receipts.append({"kind": req["kind"], "request_sha256": canonical_json_sha256(req),
                         "response_sha256": sha256(canonical(body).encode()).hexdigest().upper()})
        return 200, body, {}

    with lm.cpu_session(), loopback(respond) as endpoint:
        api = HttpTeacher(endpoint, expected_model_version=expected, tokenizer_sha256=teacher.tokenizer_sha256,
                          capability="full_logits", vocab_size=lm.VOCAB_SIZE)
        prefix, emitted = lm.prefix_ids("lower counter from 81"), lm.target_ids("add -1")
        direct = teacher.score("check", prefix, emitted)
        wire = api.score("check", prefix, emitted)
        assert receipts[-1] == {"kind": "full_logits", "request_sha256": wire.request_sha256, "response_sha256": wire.response_sha256}
        assert tuple(replace(o, backend="local") for o in wire.observations) == direct.observations
        partial = {}
        for kind in ("text", "selected_logprob", "top_k"):
            client = HttpTeacher(endpoint, expected_model_version=expected, tokenizer_sha256=teacher.tokenizer_sha256,
                                 capability=kind, vocab_size=lm.VOCAB_SIZE)
            observations = client.score("check", prefix, emitted).observations
            for actual, ref in zip(observations, direct.observations, strict=True):
                assert actual.binding == ref.binding and actual.kind == kind
                if kind == "text":
                    assert actual.text == "Independent teacher fixture feedback." and actual.chosen() is None
                elif kind == "selected_logprob":
                    assert actual.chosen() == ref.chosen()
                else:
                    assert len(actual.top_k) == 2
                    for i, v in actual.top_k.items():
                        assert v == ref._log_softmax()[i]
                    assert actual.chosen() == actual.top_k.get(actual.binding.token_id)
                with pytest.raises(ValueError, match="full logits"):
                    full_kl(actual, ref)
            partial[kind] = {"bound_positions": len(observations), "full_kl_rejected": True,
                             "chosen_scores_observed": sum(o.chosen() is not None for o in observations)}
        params = dict(steps=1, batch_size=1, learning_rate=.0005, max_new_tokens=8, update_student=True)
        prompts = [{"task_id": "smoke", "input": "lower counter from 81"}]
        records = []
        for backend in (teacher, api):
            student = lm.load_checkpoint(student_run / "checkpoint")
            step, = run_opd(student, backend, prompts, **params)
            records.append(step)
        local_step, http_step = records
        assert local_step["student_before_sha256"] == http_step["student_before_sha256"] != http_step["student_after_sha256"]
        assert local_step["loss"] == http_step["loss"] and local_step["student_after_sha256"] == http_step["student_after_sha256"]
        assert local_step["rollouts"][0]["generated_ids"] == http_step["rollouts"][0]["generated_ids"]
        assert teacher.verify_frozen() == expected
    return {"schema_version": "loopback-teacher-opd-check-v1", "scope": "127.0.0.1 HTTP only; CPU; no external service",
            "command": "python experiments/20261201_http_teacher_v1/verify_loopback.py",
            "packages": {p: version(p) for p in ("torch", "transformers", "safetensors")},
            "sources_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in
                               ("research_infra/http_teacher.py", "research_infra/opd_cpu.py", "research_infra/local_teacher.py",
                                "research_infra/teacher.py", "tests/test_http_teacher.py")},
            "teacher_source_run": teacher_run.name, "student_source_run": student_run.name, "teacher_sha256": expected,
            "teacher_config_sha256": sha256((teacher_run / "checkpoint/config.json").read_bytes()).hexdigest(),
            "student_config_sha256": sha256((student_run / "checkpoint/config.json").read_bytes()).hexdigest(),
            "codec": lm.CODEC, "tokenizer_sha256": teacher.tokenizer_sha256, "partial_capabilities": partial,
            "logits_compared_exactly": len(emitted) * lm.VOCAB_SIZE, "vocab_size": lm.VOCAB_SIZE,
            "student_initial_sha256": http_step["student_before_sha256"],
            "direct_final_sha256": local_step["student_after_sha256"], "http_final_sha256": http_step["student_after_sha256"],
            "direct_loss": local_step["loss"], "http_loss": http_step["loss"],
            "opd_generated_ids": http_step["rollouts"][0]["generated_ids"], "http_receipts": receipts}


def test_live_http_gpt2_plus_one_real_opd_update():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    measured = loopback_gpt2_receipt()
    assert len(measured["http_receipts"]) == 5 and measured["logits_compared_exactly"] == 1820
    print(canonical(measured))
