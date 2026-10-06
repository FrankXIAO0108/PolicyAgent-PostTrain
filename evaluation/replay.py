"""Offline execution regression using recorded proposals with checked model inputs."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from tau2.data_model.message import AssistantMessage

from agent.local_backend import chat_messages
from contracts.json_io import canonical
from contracts.provenance import save
from evaluation.regression import model_batch


class ReplayMismatch(ValueError):
    """The recorded answer does not belong to the current model input."""


def normalized_messages(messages):
    """Only opaque tool IDs and JSON argument serialization may differ."""
    result = [deepcopy(message) for message in messages]
    ids = {}
    for message in result:
        for call in message.get("tool_calls", []):
            old = call["id"]
            if old in ids:
                raise ReplayMismatch("Duplicate tool call identity")
            ids[old] = f"call-{len(ids)}"
            call["id"] = ids[old]
            args = call["function"]["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            call["function"]["arguments"] = args
        if message["role"] == "tool":
            old = message.get("tool_call_id")
            if old not in ids:
                raise ReplayMismatch("Unbound tool result")
            message["tool_call_id"] = ids[old]
    return result


class RecordedProposer:
    inference_mode = "RECORDED_REPLAY"

    def __init__(self, source):
        self.source = Path(source).resolve()
        data = self.source.read_bytes()
        self.source_sha256 = hashlib.sha256(data).hexdigest()
        self.record = json.loads(data)
        if self.record.get("usage_role") != "DEVELOPMENT" or self.record.get("final_holdout"):
            raise ValueError("Only development episodes can be replayed here")
        if not str(self.record.get("task_id", "")).startswith("extension:"):
            raise ValueError("Only project extension episodes can enter this replay")
        self.calls = self.record["model_calls"]
        protocols = [self.record.get("input_protocol")]
        protocols.extend((call.get("backend_receipt") or {}).get("input_protocol") for call in self.calls)
        if any(protocol not in {None, "native", "native_retail_chat_v1"} for protocol in protocols):
            raise ValueError("Replay does not support transformed checkpoint input protocols")
        self.index = 0
        self.last_receipt = None

    def __call__(self, **kwargs):
        self.last_receipt = {"backend": "recorded_replay", "source": str(self.source),
                             "source_sha256": self.source_sha256, "source_model_call_index": self.index,
                             "model_input_verified": False,
                             "verification_scope": "model identity, recorded sampling keys, normalized messages and tool schemas"}
        if self.index >= len(self.calls):
            raise ReplayMismatch("Recorded proposals exhausted; a new inference would be required")
        call = self.calls[self.index]
        receipt = call.get("backend_receipt") or {}
        request = receipt.get("request") or receipt.get("model_input")
        if not isinstance(request, dict) or call.get("error_type") or not call.get("output"):
            raise ReplayMismatch("Source does not contain a successful, input-bound proposal")
        if kwargs.get("model") != self.record["model"]:
            raise ReplayMismatch("Model identity differs")
        for key in ("api_base", "temperature", "seed", "max_tokens", "timeout"):
            if kwargs.get(key) != self.record["sampling"].get(key):
                raise ReplayMismatch("Sampling configuration differs")
        if canonical(normalized_messages(chat_messages(kwargs["messages"]))) != canonical(normalized_messages(request["messages"])):
            raise ReplayMismatch("Model message context differs; recorded answer not reused")
        if canonical([t.openai_schema for t in kwargs["tools"]]) != canonical(request["tools"]):
            raise ReplayMismatch("Tool schema differs")
        response = AssistantMessage.model_validate(call["output"])
        self.last_receipt.update(model_input_verified=True, historical_usage=response.usage,
                                historical_generation_settings={k: request[k] for k in ("model", "temperature", "max_tokens", "extra_body") if k in request})
        self.index += 1
        # Historical token usage is not new inference consumption.
        return response.model_copy(update={"usage": None, "cost": None, "generation_time_seconds": None})


def replay(source, manifest_path, output):
    proposer = RecordedProposer(source)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    protocol = manifest["config"]
    task = proposer.record["task_id"]
    episodes = [e for e in protocol["episodes"] if e["task_id"] == task]
    if len(episodes) != 1:
        raise ValueError("Source task must match exactly one manifest episode")
    result = model_batch(protocol | {"episodes": episodes},
                         {"model": proposer.record["model"], **proposer.record["sampling"]},
                         {"kind": "RECORDED_PROPOSAL_REPLAY", "source_sha256": proposer.source_sha256}, output,
                         variant=proposer.record["variant"], proposer=proposer)
    raw = json.loads((output / "0.episode.json").read_text(encoding="utf-8"))
    report = {"scope": "OFFLINE_REPLAY_NOT_NEW_MODEL_EVALUATION", "source": str(proposer.source),
              "source_sha256": proposer.source_sha256,
              "manifest": str(manifest_path.resolve()),
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "new_api_calls": 0, "matched_proposals": proposer.index,
              "unused_recorded_proposals": len(proposer.calls) - proposer.index,
              "termination": raw["completion"], "terminal_successes": result["terminal_successes"],
              "strict_passes": result["strict_passes"],
              "training_release_allowed": False}
    save(output / "replay_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = replay(args.source, args.source_manifest, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if "ERROR" in report["termination"].get("stop_reason", "") else 0


if __name__ == "__main__":
    raise SystemExit(main())
