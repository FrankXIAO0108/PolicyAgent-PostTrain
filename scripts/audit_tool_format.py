"""Replay frozen outputs through the actual tokenizer constraint, without model inference.

This measures format admission, not model quality or hypothetical task success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from agent.format_constraints import ToolFormatConstraint, validate_completion
from contracts.tokenizer import load_tokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(constraint, tokenizer, text, tools):
    import torch
    callback, schema, receipt = constraint.prepare(tools)
    ids = [tokenizer.eos_token_id]  # Dummy prompt, ignored by the format parser.
    generated = tokenizer.encode(text, add_special_tokens=False)
    for index, token in enumerate(generated):
        admitted = callback(0, torch.tensor(ids))
        if token not in admitted:
            return {"accepted": False, "blocked_token_index": index,
                    "blocked_token": tokenizer.decode([token]), "constraint": receipt}
        ids.append(token)
    can_stop = tokenizer.eos_token_id in callback(0, torch.tensor(ids))
    valid = False
    if can_stop:
        try:
            validate_completion(text, schema)
            valid = True
        except Exception:
            pass
    return {"accepted": can_stop and valid, "tokens": len(generated),
            "eos_allowed": can_stop, "final_schema_valid": valid, "constraint": receipt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--actor-log", type=Path, required=True)
    parser.add_argument("--old-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    print("Loading local tokenizer", flush=True)
    tokenizer = load_tokenizer(args.tokenizer, AutoTokenizer, local_files_only=True, trust_remote_code=False)
    print("Building tokenizer constraint", flush=True)
    constraint = ToolFormatConstraint(tokenizer)
    print("Tokenizer constraint ready", flush=True)
    actor = json.loads(args.actor_log.read_text(encoding="utf-8").splitlines()[-1])
    old = next(r for r in json.loads(args.old_cases.read_text(encoding="utf-8")) if r["case"] == "G9R2")
    tools = actor["tools"]
    results = []
    cases = [("historical_unescaped_quotes", actor["response"]["text"], False),
             ("historical_missing_brace", old["generated_final_segment"], False)]
    for name, value in [
        ("escaped_quotes", 'Status is "processed", not "delivered".'),
        ("literal_tags", 'These are literals: </tool_call> <think>quoted</think>.'),
        ("unicode", '中文与 English\nQuotation: "hello". Path: C:\\order\\file. 🙂'),
    ]:
        cases.append((name, '<tool_call>\n' + json.dumps({"name": "respond_to_user",
                      "arguments": {"message": value}}, ensure_ascii=False) + '\n</tool_call>', True))
    # Original completed outputs in the same actor log are positive controls.
    for row in map(json.loads, args.actor_log.read_text(encoding="utf-8").splitlines()[:-1]):
        text = row["response"]["text"]
        if text.startswith("<tool_call>"):
            cases.append((f"original_valid_turn_{row['turn']}", text, True))
    for name, text, expected in cases:
        print("Replaying", name, flush=True)
        result = replay(constraint, tokenizer, text, tools)
        results.append({"case": name, "text": text, "expected_accept": expected, **result})
        print(name, result["accepted"], flush=True)
    report = {"scope": "TOKEN_CONSTRAINT_REPLAY_NOT_MODEL_OR_BUSINESS_EVALUATION",
              "passed": all(r["accepted"] == r["expected_accept"] for r in results),
              "new_model_calls": 0, "tool_executions": 0, "results": results}
    manifest = {"command": sys.argv, "sources": {str(p): sha(p) for p in [args.actor_log, args.old_cases]},
                "tokenizer_files": {p.name: sha(p) for p in args.tokenizer.glob("*token*") if p.is_file()},
                "code": {str(p): sha(p) for p in [Path(__file__), Path('agent/format_constraints.py'),
                                                 Path('contracts/tool_output.py')]},
                "git_commit": subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
    for name, value in [('report.json', report), ('manifest.json', manifest)]:
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
