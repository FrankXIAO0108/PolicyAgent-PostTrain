"""Offline tokenizer-only audit of pending model-decision samples, never a release gate."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys

from contracts.tokenizer import load_tokenizer
from src.training.run_teacher_sft import build_chat, tokenize_row


ROOT = Path(__file__).resolve().parents[1]
ASSISTANT_BLOCK = re.compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", re.S)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def runtime_chat(messages):
    """JSON equivalent of local_backend.chat_messages, without importing tau2."""
    result, calls = [], {}
    for message in messages:
        role = message["role"]
        row = {"role": role, "content": message.get("content") or ""}
        if role == "assistant" and message.get("tool_calls"):
            calls.update({call["id"]: call["name"] for call in message["tool_calls"]})
            row["tool_calls"] = [{"type": "function", "id": call["id"], "function": {
                "name": call["name"], "arguments": deepcopy(call["arguments"])
            }} for call in message["tool_calls"]]
        if role == "tool":
            if message["id"] not in calls:
                raise ValueError("Unbound source tool result")
            row.update(tool_call_id=message["id"], name=calls[message["id"]])
        result.append(row)
    return result


def audit_row(tokenizer, row, source_call, max_length):
    """Check token labels independently against the selected ChatML assistant block.

    Other template families fail closed until their role boundaries are audited.
    No sample quality or permission to train is inferred from this check.
    """
    receipt = source_call.get("backend_receipt") or {}
    if not isinstance(receipt, dict):
        raise ValueError("Malformed backend receipt")
    protocols = [source_call.get("input_protocol"), receipt.get("input_protocol")]
    if any(protocol for protocol in protocols):
        raise ValueError("Explicit adapted input protocols need a separate raw-token audit")
    messages = row["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Decision sample must end at its assistant target")
    if any(type(message.get("loss_mask")) is not int or message["loss_mask"] != int(
            index == len(messages) - 1) for index, message in enumerate(messages)):
        raise ValueError("Exactly the final assistant must have loss_mask=1; all context must be 0")
    if row["tools"] != source_call["tools"]:
        raise ValueError("Candidate tools differ from the recorded model input")
    chat = build_chat(row)
    rendered = tokenizer.apply_chat_template(chat, tools=row["tools"], tokenize=False,
                                             add_generation_prompt=False)
    original_chat = runtime_chat(source_call["messages"] + [source_call["output"]])
    original_rendered = tokenizer.apply_chat_template(original_chat, tools=source_call["tools"],
                                                      tokenize=False, add_generation_prompt=False)
    if rendered != original_rendered:
        raise ValueError("Training and runtime model-decision renderings differ")
    runtime_prompt = tokenizer.apply_chat_template(runtime_chat(source_call["messages"]),
                                                   tools=source_call["tools"], tokenize=False,
                                                   add_generation_prompt=True)
    if not rendered.startswith(runtime_prompt):
        raise ValueError("Training rendering does not preserve the runtime generation-prompt prefix")
    blocks = list(ASSISTANT_BLOCK.finditer(rendered))
    assistant_count = sum(message["role"] == "assistant" for message in chat)
    if len(blocks) != assistant_count or not blocks or rendered[blocks[-1].end():].strip():
        raise ValueError("Unsupported or ambiguous assistant role boundaries in chat template")
    target = blocks[-1]
    if not target.group(1):
        raise ValueError("Empty rendered assistant target")
    batch = tokenize_row(tokenizer, chat, row["tools"], max_length)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, padding=False)
    ids, labels, offsets = batch["input_ids"], batch["labels"], encoded["offset_mapping"]
    if ids != list(encoded["input_ids"]) or not len(ids) == len(labels) == len(offsets):
        raise ValueError("Tokenization or label alignment mismatch")
    supervised, target_content_tokens = [], []
    for index, (start, end) in enumerate(offsets):
        if labels[index] not in {-100, ids[index]}:
            raise ValueError("Supervised label differs from its input token")
        if labels[index] != -100:
            if start < len(runtime_prompt):
                raise ValueError("Runtime input or generation-prompt token is supervised: "
                                 f"token_index={index}, token_id={ids[index]}, "
                                 f"offset=[{start},{end}], prompt_characters={len(runtime_prompt)}")
            if end <= start or start < target.start() or end > target.end():
                raise ValueError("Context, system, user, tool, or earlier assistant token is supervised")
            supervised.append(index)
        if target.start(1) <= start < end <= target.end(1):
            target_content_tokens.append(index)
            if labels[index] == -100:
                raise ValueError("Assistant target content is missing supervision")
    if not supervised or not target_content_tokens:
        raise ValueError("No nonempty assistant target supervision")
    groups = []
    for index in supervised:
        if not groups or index != groups[-1][-1] + 1:
            groups.append([index])
        else:
            groups[-1].append(index)
    fragments = [{"token_start": group[0], "token_end": group[-1] + 1,
                  "character_start": offsets[group[0]][0], "character_end": offsets[group[-1]][1],
                  "text": rendered[offsets[group[0]][0]:offsets[group[-1]][1]]}
                 for group in groups]
    return {"candidate_id": row["candidate_id"], "model_call_index": row["model_call_index"],
            "verdict": "PASS", "input_tokens": len(ids), "supervised_tokens": len(supervised),
            "masked_tokens": len(ids) - len(supervised), "context_supervised_tokens": 0,
            "target_content_tokens": len(target_content_tokens), "supervised_fragments": fragments,
            "target_character_range": [target.start(), target.end()],
            "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
            "runtime_rendering_equal": True, "runtime_prompt_prefix_equal": True,
            "runtime_prompt_sha256": hashlib.sha256(runtime_prompt.encode()).hexdigest(),
            "runtime_prompt_characters": len(runtime_prompt), "runtime_input_supervised_tokens": 0,
            "tools_sha256": value_hash(row["tools"]),
            "input_ids_sha256": value_hash(ids), "labels_sha256": value_hash(labels),
            "sft_release_allowed": False, "training_release_allowed": False}


def tokenizer_inventory(path):
    names = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
             "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"}
    paths = [item for item in Path(path).rglob("*") if item.is_file() and (
        item.name in names or item.suffix == ".jinja")]
    if not {"tokenizer.json", "tokenizer_config.json"} <= {item.name for item in paths}:
        raise ValueError("Local tokenizer.json and tokenizer_config.json are required")
    return {item.relative_to(path).as_posix(): file_hash(item) for item in sorted(paths)}


def run(index_path, tokenizer_path, output_dir, max_length, tokenizer_factory=None):
    if type(max_length) is not int or max_length < 1:
        raise ValueError("An explicit positive max_length is required")
    index_path, tokenizer_path, output_dir = map(lambda path: Path(path).resolve(),
                                                (index_path, tokenizer_path, output_dir))
    if output_dir.exists() or output_dir.is_relative_to(tokenizer_path):
        raise ValueError("Use a new output directory outside the saved tokenizer")
    index = read_json(index_path)
    if index.get("schema_version") != "aftersales-decision-index-v1":
        raise ValueError("Unsupported decision index schema")
    source_path = Path(index["source_path"])
    if file_hash(source_path) != index["source_sha256"]:
        raise ValueError("Source episode hash mismatch")
    source = read_json(source_path)
    sources = [Path(__file__), ROOT / "contracts/tokenizer.py", ROOT / "contracts/supervision.py",
               ROOT / "src/training/run_teacher_sft.py", ROOT / "agent/local_backend.py",
               ROOT / "posttrain/decisions.py"]
    source_hashes = {str(path.resolve()): file_hash(path) for path in sources}
    index_hash = file_hash(index_path)
    ordinals = [decision["model_call_index"] for decision in index["decisions"]]
    if (any(type(ordinal) is not int for ordinal in ordinals)
            or ordinals != list(range(len(source["model_calls"])))
            or index["model_call_count"] != len(source["model_calls"])):
        raise ValueError("Decision index must bind every recorded model call once in order")
    if index["pending_count"] != sum(item["status"] == "PENDING_REVIEW" for item in index["decisions"]):
        raise ValueError("Pending decision count mismatch")
    before = tokenizer_inventory(tokenizer_path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if tokenizer_factory is None:
        from transformers import AutoTokenizer
        tokenizer_factory = AutoTokenizer
    tokenizer = load_tokenizer(tokenizer_path, tokenizer_factory,
                               local_files_only=True, trust_remote_code=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    results, candidate_hashes = [], {}
    for decision in index["decisions"]:
        if decision["status"] != "PENDING_REVIEW":
            continue
        sample_path = Path(decision["sample_path"])
        if not sample_path.is_absolute():
            sample_path = index_path.parent / sample_path
        sample_path = sample_path.resolve()
        if not sample_path.is_relative_to(index_path.parent):
            raise ValueError("Candidate path is outside its decision packet")
        candidate_hashes[str(sample_path)] = file_hash(sample_path)
        if candidate_hashes[str(sample_path)] != decision["sample_sha256"]:
            raise ValueError("Candidate file hash mismatch")
        row = read_json(sample_path)
        ordinal = decision["model_call_index"]
        try:
            if row["source_sha256"] != index["source_sha256"] or row["model_call_index"] != ordinal:
                raise ValueError("Candidate source binding mismatch")
            if row.get("schema_version") != "aftersales-model-decision-v1" or row.get("status") != "PENDING_REVIEW":
                raise ValueError("Unsupported or non-pending decision sample")
            if row.get("sft_release_allowed") is not False or row.get("training_release_allowed") is not False:
                raise ValueError("Engineering token audit accepts pending unreleased samples only")
            call = source["model_calls"][ordinal]
            for key, value in [("input_sha256", call["messages"]), ("output_sha256", call["output"]),
                               ("tools_sha256", call["tools"])]:
                if decision[key] != value_hash(value):
                    raise ValueError("Recorded model call hash mismatch: " + key)
            result = audit_row(tokenizer, row, call, max_length)
        except (ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
            result = {"model_call_index": ordinal, "verdict": "REJECT", "reason": str(exc),
                      "sft_release_allowed": False, "training_release_allowed": False}
        results.append(result)
    after = tokenizer_inventory(tokenizer_path)
    if after != before:
        raise RuntimeError("Saved tokenizer files changed during a read-only audit")
    if any(file_hash(path) != expected for path, expected in source_hashes.items()):
        raise RuntimeError("Audit or training source changed while the tokenizer audit was running")
    if file_hash(index_path) != index_hash or file_hash(source_path) != index["source_sha256"]:
        raise RuntimeError("Source episode or decision index changed during the audit")
    if any(file_hash(path) != expected for path, expected in candidate_hashes.items()):
        raise RuntimeError("Candidate files changed during the audit")
    report = {"schema_version": "aftersales-token-audit-v1", "scope": "ENGINEERING_TOKEN_AUDIT_ONLY",
              "index_path": str(index_path), "index_sha256": index_hash,
              "source_path": str(source_path), "source_sha256": index["source_sha256"],
              "candidate_hashes": candidate_hashes, "tokenizer_path": str(tokenizer_path),
              "tokenizer_files_sha256": before, "tokenizer_files_unchanged": True,
              "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
              "source_files_sha256": source_hashes,
              "versions": {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")},
              "python": sys.executable, "max_length": max_length, "truncation": False,
              "runtime_reference": "agent.local_backend.chat_messages plus saved local tokenizer template",
              "command": [sys.executable, "-m", "posttrain.token_audit", "--index", str(index_path),
                          "--tokenizer", str(tokenizer_path), "--output-dir", str(output_dir),
                          "--max-length", str(max_length)],
              "offline": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                          "local_files_only": True, "trust_remote_code": False},
              "model_weights_loaded": False, "model_calls": 0, "training_started": False,
              "sft_release_allowed": False, "training_release_allowed": False,
              "pending_samples": len(results), "passed": sum(row["verdict"] == "PASS" for row in results),
              "rejected": sum(row["verdict"] == "REJECT" for row in results), "results": results}
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    args = parser.parse_args(argv)
    report = run(args.index, args.tokenizer, args.output_dir, args.max_length)
    print(json.dumps({key: report[key] for key in ("scope", "pending_samples", "passed", "rejected")},
                     ensure_ascii=False))
    return int(report["rejected"] > 0 or report["pending_samples"] == 0)


if __name__ == "__main__":
    raise SystemExit(main())
