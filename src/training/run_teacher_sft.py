"""Teacher trajectory and Agentic protocol-bridge multi-turn SFT runner.

Trains Qwen3-4B-Instruct (LoRA + 4-bit NF4) on the released teacher SFT
dataset (``teacher_sft_release`` output). Every assistant turn in the frozen
trajectories is a supervised target by default; explicit assistant loss_mask=0
keeps a turn as context only. User/tool/system turns are masked.

The dataset is the ``SECOND_REVIEWED`` teacher pool (see
docs/04_数据治理与后训练/2026-08-18_教师轨迹合并SFT数据划分与门禁.md), not an
``ADJUDICATED`` policy-gold pool. This runner therefore:
- fails closed on hash/row binding of the data manifest;
- reports Base vs SFT validation loss on the entity-disjoint VALIDATION split;
- does not claim any formal Retail gate or business improvement.

Both supported scopes are intentionally separate from the isolated synthetic
tool-protocol warmup runner.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from contracts.supervision import message_loss_masks

from src.training.run_retail_agentic_grpo import (
    REPO_ROOT,
    directory_sha256,
    load_json,
    load_jsonl,
    save_json,
    sha256,
    validate_upstream_checkout,
)
from src.training.run_retail_tool_sft import build_tools

SCOPE = "TEACHER_TRAJECTORY_SFT"
PROTOCOL_BRIDGE_SCOPE = "AGENTIC_PROTOCOL_BRIDGE_SFT"
SUPPORTED_SCOPES = {SCOPE, PROTOCOL_BRIDGE_SCOPE}


def save_merged_model_enabled(config: dict[str, Any]) -> bool:
    """Return whether the merged checkpoint should be persisted.

    Formal/default Teacher-SFT runs retain the historical behavior. Controlled
    plateau variants may disable the multi-gigabyte merged copy while still
    evaluating the in-memory merged model and preserving the LoRA adapter.
    """
    artifacts = config.get("artifacts", {})
    value = artifacts.get("save_merged_model", True)
    if not isinstance(value, bool):
        raise ValueError("artifacts.save_merged_model must be a boolean")
    return value


def git_value(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def to_chat_messages(messages: list[dict[str, Any]], *, tool_arguments_format="json_string") -> list[dict[str, Any]]:
    """Normalize released teacher messages to OpenAI-style chat messages.

    The released format uses positional tool results (no ``tool_call_id`` on
    the ``tool`` role), so the id of the preceding assistant tool call is
    attached for chat-template compatibility. Tool-call ``arguments`` are
    serialized to the JSON string form expected by the model template.
    """
    if tool_arguments_format not in {"json_string", "object"}:
        raise ValueError("Unsupported tool arguments format")
    chat: list[dict[str, Any]] = []
    pending_call_id: str | None = None
    for message in messages:
        role = str(message.get("role", ""))
        calls = message.get("tool_calls") or []
        if pending_call_id is not None and role != "tool":
            raise ValueError("A tool call must be followed by its result before the next turn")
        if role == "assistant" and calls:
            if len(calls) != 1:
                raise ValueError("teacher assistant turn must carry exactly one tool call")
            if (message.get("content") or "").strip():
                raise ValueError("Mixed assistant text and tools must be corrected before normalization")
            call = calls[0]
            arguments = call.get("arguments")
            if not isinstance(arguments, dict):
                raise ValueError("teacher tool call arguments must be an object")
            pending_call_id = str(call["id"])
            chat.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": pending_call_id,
                            "type": "function",
                            "function": {
                                "name": str(call["name"]),
                                "arguments": (arguments if tool_arguments_format == "object" else json.dumps(
                                    arguments, ensure_ascii=False, separators=(",", ":")
                                )),
                            },
                        }
                    ],
                }
            )
        elif role == "assistant":
            chat.append({"role": "assistant", "content": message.get("content") or ""})
        elif role == "user":
            chat.append({"role": "user", "content": message.get("content") or ""})
        elif role == "tool":
            observed_ids = [message[key] for key in ("id", "tool_call_id") if message.get(key) is not None]
            if pending_call_id is None or any(identifier != pending_call_id for identifier in observed_ids):
                raise ValueError("Unbound or mismatched tool result")
            chat.append(
                {
                    "role": "tool",
                    "content": message.get("content") or "",
                    "tool_call_id": pending_call_id,
                }
            )
            pending_call_id = None
        elif role == "system":
            chat.append({"role": "system", "content": message.get("content") or ""})
        else:
            raise ValueError(f"unsupported message role {role!r}")
    if not any(message.get("role") == "assistant" for message in chat):
        raise ValueError("no assistant turns found in trajectory")
    return chat


def build_chat(row: dict[str, Any]) -> list[dict[str, Any]]:
    system_policy = row.get("system_policy", "")
    if not isinstance(system_policy, str) or not system_policy.strip():
        raise ValueError("row is missing system_policy")
    messages = row["messages"]
    masks = message_loss_masks(messages)
    chat = to_chat_messages(messages, tool_arguments_format=row.get("tool_arguments_format", "json_string"))
    if any("loss_mask" in message for message in messages):
        for message, mask in zip(chat, masks):
            message["loss_mask"] = mask
    return [{"role": "system", "content": system_policy}] + chat


def _without_assistant_output(message: dict[str, Any]) -> dict[str, Any]:
    """Return the message with any assistant-generated text removed."""
    if message.get("role") != "assistant":
        return message
    if "tool_calls" in message:
        return {**message, "content": "", "tool_calls": []}
    return {**message, "content": ""}


def _deletion_span(full: str, stripped: str) -> tuple[int, int]:
    """Return the ``[start, end)`` character range removed from ``full``.

    ``stripped`` is assumed to be ``full`` with one contiguous range removed.
    The common prefix and common suffix around the removal isolate that range
    even when the removed text appears elsewhere in the conversation.
    """
    limit = min(len(full), len(stripped))
    prefix = 0
    while prefix < limit and full[prefix] == stripped[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < len(full) - prefix
        and suffix < len(stripped) - prefix
        and full[len(full) - 1 - suffix] == stripped[len(stripped) - 1 - suffix]
    ):
        suffix += 1
    return prefix, len(full) - suffix


def _assistant_mask_by_render_diff(
    tokenizer: Any, chat: list[dict[str, Any]], tools: list[Any],
    *, supervised_messages: set[int] | None = None,
) -> tuple[list[int], list[bool]]:
    """Derive the assistant label mask without template internals.

    ``return_assistant_tokens_mask`` is unavailable because the Qwen3 chat
    template has no ``{% generation %}`` block. Diffing tokenized message
    prefixes fails because rendering depends on neighbouring messages, so the
    whole conversation is rendered once and re-rendered once per assistant
    message with that message's output emptied. The two renders differ only by
    the characters that assistant turn introduced, so a common prefix / common
    suffix diff locates the character span. A reconstruction check fails
    closed if the template rendering is not a pure per-message deletion. The
    full string is then tokenized once and the character spans are mapped to
    token ranges via ``offset_mapping``.
    """
    kwargs = {"tools": tools, "tokenize": False, "add_generation_prompt": False}
    full = tokenizer.apply_chat_template(chat, **kwargs)
    if not isinstance(full, str):
        raise RuntimeError("chat template did not return a rendered string")

    spans: list[tuple[int, int]] = []
    selected_spans: list[tuple[int, int, int, int]] = []
    for index, message in enumerate(chat):
        if message.get("role") != "assistant":
            continue
        modified = list(chat)
        modified[index] = _without_assistant_output(message)
        stripped = tokenizer.apply_chat_template(modified, **kwargs)
        if not isinstance(stripped, str):
            raise RuntimeError("chat template did not return a rendered string")
        start, end = _deletion_span(full, stripped)
        if end <= start:
            raise RuntimeError(
                f"could not isolate assistant message {index} in the rendered template"
            )
        spans.append((start, end))
        if supervised_messages is None or index in supervised_messages:
            generation_prefix = tokenizer.apply_chat_template(
                chat[:index], tools=tools, tokenize=False, add_generation_prompt=True
            )
            turn_render = tokenizer.apply_chat_template(chat[:index + 1], **kwargs)
            if (not isinstance(generation_prefix, str) or not isinstance(turn_render, str) or
                    not full.startswith(generation_prefix) or not full.startswith(turn_render)):
                raise RuntimeError("Assistant target does not preserve its runtime generation prefix")
            selected_spans.append((start, end, len(generation_prefix), len(turn_render)))
    if not spans:
        raise ValueError("no assistant turns found in trajectory")

    fully_stripped = tokenizer.apply_chat_template(
        [_without_assistant_output(message) for message in chat], **kwargs
    )
    reconstructed = full
    for start, end in reversed(spans):
        reconstructed = reconstructed[:start] + reconstructed[end:]
    if reconstructed != fully_stripped:
        raise RuntimeError(
            "render-diff assistant spans are inconsistent with the template; "
            "cannot derive assistant mask"
        )

    encoded = tokenizer(
        full,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        padding=False,
    )
    input_ids = [int(value) for value in encoded["input_ids"]]
    offset_mapping = encoded["offset_mapping"]

    mask = [False] * len(input_ids)
    for start, end, generation_start, turn_end in selected_spans:
        # The character diff can be off by one identical boundary character
        # (for example the ``<`` shared between a ``<tool_call>`` block and
        # ``<|im_end|>``), so widen the span by a small margin before snapping
        # to token ranges. Clamp to the generation interval: the role header
        # and prompt's trailing newline were supplied as input, not generated.
        start = max(generation_start, start - 4)
        end = min(turn_end, end + 4)
        first = last = None
        for index, (char_start, char_end) in enumerate(offset_mapping):
            if char_start < generation_start or char_end > turn_end:
                continue
            if char_end <= start:
                continue
            if char_start >= end:
                break
            if first is None:
                first = index
            last = index
        if first is None:
            raise RuntimeError(
                f"assistant span [{start}:{end}] maps to no tokens; cannot mask"
            )
        for index in range(first, last + 1):
            mask[index] = True
    return input_ids, mask

def tokenize_row(
    tokenizer: Any,
    chat: list[dict[str, Any]],
    tools: list[Any],
    max_length: int,
) -> dict[str, list[int]]:
    masks = message_loss_masks(chat)
    selective = any(message.get("role") == "assistant" and not mask for message, mask in zip(chat, masks))
    if selective:
        # A native assistant mask includes host/context turns. Resolve the exact
        # requested turns from the complete render instead of training on them.
        input_ids, assistant_mask = _assistant_mask_by_render_diff(
            tokenizer, chat, tools,
            supervised_messages={i for i, mask in enumerate(masks) if mask},
        )
    else:
        input_ids, assistant_mask = _all_assistant_tokens(tokenizer, chat, tools)
    if len(input_ids) != len(assistant_mask):
        raise ValueError("Token IDs and supervision mask have different lengths")
    if not any(assistant_mask):
        raise ValueError("tokenized sequence has no assistant tokens")
    if len(input_ids) > max_length:
        raise ValueError(
            f"trajectory exceeds max_length ({len(input_ids)} > {max_length}); "
            "raise max_length or split the row"
        )
    labels = [token if keep else -100 for token, keep in zip(input_ids, assistant_mask)]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def _all_assistant_tokens(tokenizer, chat, tools):
    try:
        encoded = tokenizer.apply_chat_template(
            chat,
            tools=tools,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            add_generation_prompt=False,
            truncation=False,
        )
        input_ids = [int(value) for value in encoded["input_ids"]]
        assistant_mask = [bool(value) for value in encoded["assistant_tokens_mask"]]
    except (KeyError, TypeError):
        # Qwen3 template lacks a {% generation %} block, so the native mask is
        # unavailable; derive it by diffing full-template renders instead.
        input_ids, assistant_mask = _assistant_mask_by_render_diff(
            tokenizer, chat, tools
        )
    return input_ids, assistant_mask


def _assistant_nll(
    logits: Any, labels: Any, torch: Any, chunk_size: int = 512
) -> tuple[float, int]:
    """Sum NLL over assistant positions.

    ``logits[..., :-1, :]`` is a strided view; materializing a contiguous
    copy costs another seq x vocab x bytes, so only the valid rows are
    gathered in bounded chunks instead.
    """
    shift_labels = labels[..., 1:]
    valid = shift_labels != -100
    if not bool(valid.any()):
        return 0.0, 0
    positions = torch.nonzero(valid[0], as_tuple=False).squeeze(1)
    logits_seq = logits[0, :-1, :]
    labels_seq = shift_labels[0]
    total = 0.0
    count = 0
    for start in range(0, int(positions.numel()), chunk_size):
        index = positions[start : start + chunk_size]
        chunk_logits = logits_seq.index_select(0, index)
        chunk_labels = labels_seq.index_select(0, index)
        total += float(
            torch.nn.functional.cross_entropy(
                chunk_logits, chunk_labels, reduction="sum"
            ).item()
        )
        count += int(index.numel())
    return float(total), count


def _truncate_batch_tail(
    batch: dict[str, list[int]], budget: int
) -> dict[str, list[int]]:
    """Keep the final ``budget`` tokens of a tokenized batch.

    Base and SFT validation must observe identical inputs for the loss
    comparison to stay fair, so every row is truncated to the same budget
    before its forward pass. Only the trailing assistant turns (the decisive
    part of the trajectory) are evaluated.
    """
    if budget is None or budget <= 0:
        raise ValueError("validation_max_length must be a positive integer")
    length = len(batch["input_ids"])
    if length <= budget:
        return batch
    start = length - budget
    return {key: value[start:] for key, value in batch.items()}


def evaluate_validation(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    tools: list[Any],
    max_length: int,
    torch: Any,
    device: Any,
    validation_max_length: int,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    per_row: list[dict[str, Any]] = []
    for row in rows:
        batch = tokenize_row(
            tokenizer, build_chat(row), tools, int(max_length)
        )
        original_len = len(batch["input_ids"])
        batch = _truncate_batch_tail(batch, validation_max_length)
        used_len = len(batch["input_ids"])
        inputs = {
            key: torch.tensor(value).unsqueeze(0).to(device)
            for key, value in batch.items()
        }
        with torch.inference_mode():
            output = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
        nll, count = _assistant_nll(output.logits, inputs["labels"], torch)
        per_row.append(
            {
                "candidate_id": row["candidate_id"],
                "task_id": row["task_id"],
                "loss": (nll / count) if count else None,
                "assistant_tokens": count,
                "assistant_nll": nll,
                "input_tokens": original_len,
                "evaluated_tokens": used_len,
                "truncated": used_len < original_len,
            }
        )
        total_nll += nll
        total_tokens += count
    mean_loss = total_nll / total_tokens if total_tokens else float("inf")
    return {
        "rows": len(rows),
        "assistant_tokens": total_tokens,
        "mean_assistant_loss": mean_loss,
        "perplexity": math.exp(mean_loss) if math.isfinite(mean_loss) else None,
        "per_row": per_row,
    }


def validate_inputs(config_path: Path, allow_dirty: bool) -> dict[str, Any]:
    config = load_json(config_path)
    if config.get("scope") not in SUPPORTED_SCOPES:
        raise ValueError("Teacher SFT scope mismatch")
    claims = config.get("claims", {})
    if claims.get("formal_retail_gate_unchanged") is not True:
        raise ValueError("Teacher SFT must leave the formal Retail gate unchanged")
    if claims.get("business_improvement_claim_allowed") is not False:
        raise ValueError("Teacher SFT config cannot carry a business claim")
    save_merged_model_enabled(config)
    quantization = config.get("quantization", {})
    if quantization != {
        "enabled": True,
        "mode": "4bit_nf4",
        "double_quant": True,
    }:
        raise ValueError("Teacher SFT runner only supports the frozen 4-bit NF4 setup")
    max_length = int(config["max_length"])
    validation_max_length = config.get("validation_max_length")
    if (
        not isinstance(validation_max_length, int)
        or validation_max_length <= 0
        or validation_max_length > max_length
    ):
        raise ValueError(
            "Teacher SFT requires 0 < validation_max_length <= max_length"
        )
    data_dir = (REPO_ROOT / config["data_dir"]).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("scope") != config["scope"]:
        raise ValueError("Teacher SFT data scope mismatch")
    if manifest["claims"].get("business_improvement_claim_allowed") is not False:
        raise ValueError("Teacher SFT data cannot carry a business claim")
    checks = manifest.get("leakage_and_quality_checks") or {}
    if checks.get("passed") is not True:
        raise ValueError("Teacher SFT data quality/leakage checks failed")
    for key, record in manifest["files"].items():
        path = data_dir / record["path"]
        if sha256(path) != record["sha256"] or len(load_jsonl(path)) != int(
            record["rows"]
        ):
            raise ValueError(f"Teacher SFT {key} binding mismatch")
    upstream = validate_upstream_checkout(
        config["upstream"]["commit"],
        config["upstream"].get("source_package_sha256"),
        config["upstream"].get("required_files"),
    )
    model_path = Path(config["model"]["name_or_path"]).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    model_hash = directory_sha256(model_path)
    if model_hash != config["model"]["expected_sha256"]:
        raise ValueError("Teacher SFT starting model hash mismatch")
    dirty = bool(git_value("status", "--porcelain"))
    if dirty and not allow_dirty:
        raise RuntimeError("Commit Teacher SFT inputs before running")
    return {
        "config": config,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "data_dir": data_dir,
        "data_manifest_path": str(manifest_path),
        "data_dataset_path": str(data_dir / manifest["files"]["sft_dataset"]["path"]),
        "data_manifest_sha256": sha256(manifest_path),
        "model_path": str(model_path),
        "model_sha256": model_hash,
        "upstream": upstream,
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("branch", "--show-current"),
        "git_dirty_at_start": dirty,
    }


def load_sft_tokenizer(model_path: str | Path, tokenizer_factory: Any) -> Any:
    """Read legacy saved tokenizers without rewriting frozen model files."""
    from contracts.tokenizer import load_tokenizer
    return load_tokenizer(model_path, tokenizer_factory)


def chat_tool_schemas(tools: list[Any]) -> list[dict[str, Any]]:
    """Materialize bound-method schemas before Transformers template checks."""
    from transformers.utils.chat_template_utils import get_json_schema

    return [tool if isinstance(tool, dict) else get_json_schema(tool) for tool in tools]


def periodic_evaluation_args(spec: dict[str, Any]) -> dict[str, Any]:
    interval = spec.get("eval_steps")
    if interval is None:
        return {}
    if type(interval) is not int or interval <= 0 or int(spec["max_steps"]) % interval:
        raise ValueError("eval_steps must be a positive divisor of max_steps")
    return {
        "eval_strategy": "steps", "eval_steps": interval,
        "per_device_eval_batch_size": 1, "prediction_loss_only": True,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_validation_loss", "greater_is_better": False,
    }


def load_runtime(preflight: dict[str, Any]) -> dict[str, Any]:
    import accelerate
    import bitsandbytes
    import datasets
    import peft
    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        set_seed,
    )
    import trl
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Teacher SFT")
    config = preflight["config"]
    set_seed(int(config["seed"]))
    tokenizer = load_sft_tokenizer(preflight["model_path"], AutoTokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return {
        "torch": torch,
        "Dataset": Dataset,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "DataCollatorForSeq2Seq": DataCollatorForSeq2Seq,
        "SFTConfig": SFTConfig,
        "SFTTrainer": SFTTrainer,
        "tokenizer": tokenizer,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "datasets": datasets.__version__,
            "peft": peft.__version__,
            "accelerate": accelerate.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
    }


def run(preflight: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = load_runtime(preflight)
    torch = runtime["torch"]
    tokenizer = runtime["tokenizer"]
    tools = chat_tool_schemas(build_tools())
    config = preflight["config"]
    max_length = int(config["max_length"])
    validation_max_length = int(config["validation_max_length"])

    rows = load_jsonl(Path(preflight["data_dataset_path"]))
    train_rows = [row for row in rows if row.get("split") == "TRAIN"]
    val_rows = [row for row in rows if row.get("split") == "VALIDATION"]
    if not train_rows or not val_rows:
        raise ValueError("Teacher SFT requires both TRAIN and VALIDATION rows")
    train_batches = [
        tokenize_row(tokenizer, build_chat(row), tools, max_length)
        for row in train_rows
    ]
    val_batches = [
        tokenize_row(tokenizer, build_chat(row), tools, max_length)
        for row in val_rows
    ]
    max_sequence = max(
        len(batch["input_ids"]) for batch in [*train_batches, *val_batches]
    )
    save_json(output_dir / "environment.json", runtime["versions"])

    device = torch.device("cuda")
    base_model = runtime["AutoModelForCausalLM"].from_pretrained(
        preflight["model_path"],
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    base_model.eval()
    base_metrics = evaluate_validation(
        base_model,
        tokenizer,
        val_rows,
        tools,
        max_length,
        torch,
        device,
        validation_max_length,
    )
    save_json(output_dir / "evaluation_base.json", base_metrics)
    del base_model
    torch.cuda.empty_cache()

    quant = runtime["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = runtime["AutoModelForCausalLM"].from_pretrained(
        preflight["model_path"],
        quantization_config=quant,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    spec = config["sft"]
    args = runtime["SFTConfig"](
        output_dir=str(output_dir / "trainer"),
        max_steps=int(spec["max_steps"]),
        learning_rate=float(spec["learning_rate"]),
        per_device_train_batch_size=int(spec["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(spec["gradient_accumulation_steps"]),
        max_length=max_length,
        logging_steps=1,
        save_strategy="steps",
        save_steps=int(spec.get("eval_steps", spec["max_steps"])),
        save_total_limit=(int(spec["max_steps"]) // int(spec["eval_steps"]) if "eval_steps" in spec else 1),
        report_to="none",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
        **periodic_evaluation_args(spec),
    )
    lora_spec = config["lora"]
    lora = runtime["LoraConfig"](
        r=int(lora_spec["r"]),
        lora_alpha=int(lora_spec["alpha"]),
        lora_dropout=float(lora_spec["dropout"]),
        target_modules=list(lora_spec["target_modules"]),
        task_type="CAUSAL_LM",
    )
    trainer = runtime["SFTTrainer"](
        model=model,
        args=args,
        train_dataset=runtime["Dataset"].from_list(train_batches),
        data_collator=runtime["DataCollatorForSeq2Seq"](
            tokenizer, padding=True, label_pad_token_id=-100
        ),
        processing_class=tokenizer,
        peft_config=lora,
        **({"eval_dataset": {
            "validation": runtime["Dataset"].from_list(val_batches),
            "train_fixed": runtime["Dataset"].from_list(train_batches),
        }} if "eval_steps" in spec else {}),
    )
    started = time.time()
    result = trainer.train()
    adapter_dir = output_dir / "teacher_sft_adapter"
    trainer.save_model(adapter_dir)
    save_json(output_dir / "train_metrics.json", result.metrics)
    save_json(output_dir / "log_history.json", trainer.state.log_history)
    if "eval_steps" in spec:
        save_json(output_dir / "checkpoint_selection.json", {
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "selection_metric": "eval_validation_loss",
            "periodic_eval_precision": "QLoRA NF4/bf16; not the final merged BF16 evaluator",
            "final_adapter_is_best_checkpoint": True,
        })
    del trainer, model
    torch.cuda.empty_cache()

    base = runtime["AutoModelForCausalLM"].from_pretrained(
        preflight["model_path"], dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    merged = runtime["PeftModel"].from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged_dir = output_dir / "teacher_sft_merged"
    persist_merged = save_merged_model_enabled(config)
    if persist_merged:
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        del base, merged
        torch.cuda.empty_cache()
        sft_model = runtime["AutoModelForCausalLM"].from_pretrained(
            str(merged_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(device)
    else:
        sft_model = merged.to(device)
    sft_model.eval()
    sft_metrics = evaluate_validation(
        sft_model,
        tokenizer,
        val_rows,
        tools,
        max_length,
        torch,
        device,
        validation_max_length,
    )
    save_json(output_dir / "evaluation_sft.json", sft_metrics)
    del sft_model
    if not persist_merged:
        del base, merged
    torch.cuda.empty_cache()

    base_loss = base_metrics["mean_assistant_loss"]
    sft_loss = sft_metrics["mean_assistant_loss"]
    gate_passed = (
        math.isfinite(base_loss)
        and math.isfinite(sft_loss)
        and sft_loss < base_loss
    )
    if config["scope"] == PROTOCOL_BRIDGE_SCOPE:
        scope_notes = [
            "Owner-reviewed development trajectories transformed deterministically to the Agentic respond_to_user protocol.",
            "The protocol view preserves the source TRAIN/VALIDATION split and does not create independent policy gold.",
        ]
    else:
        scope_notes = [
            "SECOND_REVIEWED teacher pool; not ADJUDICATED policy gold.",
            "Validation split is entity-disjoint from training (merged pool plan v1).",
        ]
    manifest = {
        "schema_version": "retail-teacher-sft-run-v1",
        "scope": config["scope"],
        "status": "COMPLETED",
        "git": {
            "commit": preflight["git_commit"],
            "branch": preflight["git_branch"],
            "dirty_at_start": preflight["git_dirty_at_start"],
        },
        "bindings": {
            "config_path": preflight["config_path"],
            "config_sha256": preflight["config_sha256"],
            "data_manifest_path": preflight["data_manifest_path"],
            "data_manifest_sha256": preflight["data_manifest_sha256"],
            "starting_model": preflight["model_path"],
            "starting_model_sha256": preflight["model_sha256"],
            "upstream": preflight["upstream"],
        },
        "data": {
            "rows": len(rows),
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "max_sequence_tokens": max_sequence,
        },
        "training": {
            "elapsed_seconds": round(time.time() - started, 2),
            "train_metrics": result.metrics,
        },
        "evaluations": {
            "base": base_metrics,
            "sft": sft_metrics,
            "validation_max_length": validation_max_length,
        },
        "teacher_sft_gate": {
            "passed": gate_passed,
            "base_mean_assistant_loss": base_loss,
            "sft_mean_assistant_loss": sft_loss,
        },
        "artifacts": {
            "adapter": {
                "path": str(adapter_dir),
                "sha256": directory_sha256(adapter_dir),
            },
            "merged_model": (
                {
                    "saved": True,
                    "path": str(merged_dir),
                    "sha256": directory_sha256(merged_dir),
                }
                if persist_merged
                else {
                    "saved": False,
                    "path": None,
                    "sha256": None,
                    "reason": "disabled_by_config_for_storage_bounded_ablation",
                }
            ),
        },
        "formal_retail_readiness_gate_opened": False,
        "business_improvement_claim_allowed": False,
        "notes": scope_notes,
    }
    save_json(output_dir / "run_manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "train_rows": len(train_rows),
                "validation_rows": len(val_rows),
                "base_mean_assistant_loss": base_loss,
                "sft_mean_assistant_loss": sft_loss,
                "gate_passed": gate_passed,
            },
            ensure_ascii=False,
        )
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Teacher trajectory multi-turn SFT runner."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    preflight = validate_inputs(args.config, args.allow_dirty)
    print(json.dumps({"status": "VALIDATED", "config_sha256": preflight["config_sha256"]}))
    if args.validate_only:
        return
    if args.output_dir is None:
        parser.error("--output-dir is required unless --validate-only")
    run(preflight, args.output_dir)


if __name__ == "__main__":
    main()
