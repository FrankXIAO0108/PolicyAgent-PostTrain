"""Versioned research inputs and seeded, without-replacement SFT sampling.

Synthetic fixtures are caller-declared. The Retail reader accepts only an
already released artifact, bound to a caller-supplied manifest SHA-256.
"""

import hashlib
import json
import math
import random
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol

from contracts.provenance import digest
from ._versions import Versions, safe_research_value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _score(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("quality must be finite and between zero and one")
    return value


def _key(name, version):
    for part in (name, version):
        if "@" in _text(part, "dataset name/version"):
            raise ValueError("Dataset name and version cannot contain @")
    return f"{name}@{version}"


def _text_example(row):
    if not isinstance(row, dict) or set(row) - {
        "id",
        "input",
        "target",
        "task_id",
        "data_type",
        "difficulty",
        "quality",
        "split",
        "group_ids",
        "metadata",
    }:
        raise ValueError("Unexpected fields in text research example")
    result = dict(row)
    for key in ("id", "task_id", "input", "target", "data_type", "difficulty"):
        _text(result.get(key), key)
    result["quality"] = (
        _score(result["quality"]) if result.get("quality") is not None else None
    )
    result["split"] = result.get("split", "TRAIN")
    if result["split"] not in ("TRAIN", "VALIDATION", "TEST", "HOLDOUT"):
        raise ValueError("Unknown split")
    groups = result.get("group_ids", [])
    if not isinstance(groups, list) or any(
        not isinstance(g, str) or not g for g in groups
    ):
        raise ValueError("group_ids must contain non-empty strings")
    result["group_ids"] = groups
    return result


def _unique_ids(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Dataset must be non-empty with unique row IDs")


def _bound_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != str(expected).lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _read_text_corpus(binding):
    data = _bound_bytes(Path(binding["path"]), binding["dataset_sha256"])
    rows = []
    for line in data.decode("utf-8-sig").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or "split" not in row:
            raise ValueError("Text corpus examples require an explicit split")
        safe_research_value(row)
        rows.append(_text_example(row))
    _unique_ids(rows)
    return rows


def _released(binding):
    directory = Path(binding["directory"])
    manifest = json.loads(
        _bound_bytes(directory / binding["manifest"], binding["manifest_sha256"])
    )
    schema = manifest["schema_version"]
    if schema == "agentic-protocol-bridge-sft-manifest-v1":
        if manifest["leakage_and_quality_checks"].get("passed") is not True:
            raise ValueError("Protocol bridge release failed quality checks")
        entry = manifest["files"]["sft_dataset"]
        if entry["path"] != "sft_dataset.jsonl":
            raise ValueError("Unexpected release dataset path")
        expected_hash, expected_rows = entry["sha256"], entry["rows"]
    elif schema in (
        "policy-agent-sft-v0.1",
        "tau2-teacher-sft-v0.1",
        "policy-agent-merged-sft-v1",
    ):
        if (
            schema == "policy-agent-merged-sft-v1"
            and manifest["leakage_checks"].get("passed") is not True
        ):
            raise ValueError("Merged release failed leakage checks")
        expected_hash, expected_rows = (
            manifest["dataset_sha256"],
            manifest["counts"]["released"],
        )
    else:
        raise ValueError(f"Unsupported released SFT manifest: {schema}")
    data = _bound_bytes(directory / "sft_dataset.jsonl", expected_hash)
    rows = []
    for line in data.decode("utf-8-sig").splitlines():
        raw = json.loads(line)
        if raw["disposition"] not in ("RAW_POSITIVE", "CORRECTED_POSITIVE"):
            raise ValueError("Unsupported SFT release disposition")
        if (
            raw["split"] not in ("TRAIN", "VALIDATION")
            or not isinstance(raw["messages"], list)
            or not raw["messages"]
            or not all(isinstance(m, dict) for m in raw["messages"])
            or not isinstance(raw["group_ids"], list)
            or not raw["group_ids"]
            or not all(isinstance(g, str) and g for g in raw["group_ids"])
        ):
            raise ValueError("Missing released SFT split, messages or groups")
        row = {
            k: raw[k]
            for k in (
                "messages",
                "system_policy",
                "split",
                "group_ids",
                "disposition",
                "source_sha256",
            )
        }
        if "tool_arguments_format" in raw:
            row["tool_arguments_format"] = raw["tool_arguments_format"]
        row.update(
            id=raw["candidate_id"],
            task_id=str(raw["task_id"]),
            quality=None,
            data_type=binding["data_type"],
            difficulty=binding["difficulty"],
        )
        rows.append(row)
    if len(rows) != expected_rows:
        raise ValueError("Released SFT row count mismatch")
    _unique_ids(rows)
    return rows


class DatasetRegistry:
    def __init__(self, root=None):
        self._versions = Versions(root, "datasets")

    def register_synthetic(self, name, version, rows):
        key = _key(name, version)
        rows = [_text_example(row) for row in rows]
        _unique_ids(rows)
        self._versions.put(key, {"kind": "synthetic", "rows": rows})
        return key

    def register_text_corpus(self, name, version, path, *, source, expected_sha256):
        """Bind normalized input/target JSONL for an external text dataset.

        'source' identifies the upstream collection or source URI. Original
        splits, row IDs and quality/difficulty annotations come from the caller's
        normalized file. Retail trajectories use register_release instead.
        """
        key = _key(name, version)
        binding = {
            "kind": "text_corpus",
            "path": str(Path(path).resolve()),
            "origin": _text(source, "corpus source"),
            "dataset_sha256": expected_sha256.lower(),
        }
        _read_text_corpus(binding)
        self._versions.put(key, binding)
        return key

    def register_release(
        self,
        name,
        version,
        directory,
        *,
        expected_manifest_sha256,
        data_type="tool_trajectory",
        difficulty="unrated",
    ):
        """Store only the binding. Recheck the manifest and data on every read."""
        key = _key(name, version)
        directory = Path(directory).resolve()
        candidates = [
            p
            for p in ("dataset_manifest.json", "manifest.json")
            if (directory / p).is_file()
        ]
        matches = [
            p
            for p in candidates
            if hashlib.sha256((directory / p).read_bytes()).hexdigest()
            == str(expected_manifest_sha256).lower()
        ]
        if len(matches) != 1:
            raise ValueError("No unique manifest matches supplied SHA-256")
        binding = {
            "kind": "released_retail",
            "directory": str(directory),
            "manifest": matches[0],
            "manifest_sha256": expected_manifest_sha256.lower(),
            "data_type": _text(data_type, "data_type"),
            "difficulty": _text(difficulty, "difficulty"),
        }
        _released(binding)
        self._versions.put(key, binding)
        return key

    def read(self, key):
        binding = self._versions.get(key)
        if binding["kind"] == "synthetic":
            rows = binding["rows"]
        elif binding["kind"] == "text_corpus":
            rows = _read_text_corpus(binding)
        elif binding["kind"] == "released_retail":
            rows = _released(binding)
        else:
            raise ValueError("Unknown dataset binding kind")
        return rows, {
            "source": key,
            "kind": binding["kind"],
            "version_sha256": digest(binding),
            "manifest_sha256": binding.get("manifest_sha256"),
            "dataset_sha256": binding.get("dataset_sha256"),
            "origin": binding.get("origin"),
        }


class WeightAdapter(Protocol):
    """Optimization adapters propose source weights given available counts."""

    def __call__(self, available: dict[str, int], seed: int) -> dict[str, float]: ...


def released_token_counts(row, *, tokenizer, tools, max_length):
    """Reuse the trainer's exact chat template, assistant mask and length checks."""
    from src.training.run_teacher_sft import build_chat, tokenize_row

    batch = tokenize_row(tokenizer, build_chat(row), tools, max_length)
    return len(batch["input_ids"]), sum(label != -100 for label in batch["labels"])


def _weights(weights):
    if (
        not isinstance(weights, dict)
        or not weights
        or any(not isinstance(s, str) or not s for s in weights)
        or any(
            type(w) not in (int, float) or not math.isfinite(w) or w < 0
            for w in weights.values()
        )
    ):
        raise ValueError("Source weights must be finite and nonnegative")
    if not math.isfinite(sum(weights.values())) or sum(weights.values()) <= 0:
        raise ValueError("At least one positive source weight is required")


def _identity(row):
    payload = (
        [row["system_policy"], row["messages"]]
        if "messages" in row
        else [row["input"], row["target"]]
    )
    return digest(payload)


def _select(pools, weights, size, mode, rng):
    active = [s for s in sorted(pools) if weights[s] > 0]
    if sum(len(pools[s]) for s in active) < size:
        raise ValueError("Insufficient eligible rows for sampling without replacement")
    if mode == "uniform":
        return rng.sample([row for s in active for row in pools[s]], size)
    if mode == "manual":
        total = sum(weights.values())
        quotas = {s: (weights[s] / total) * size for s in active}
        counts = {s: math.floor(v) for s, v in quotas.items()}
        order = sorted(active, key=lambda s: (-(quotas[s] - counts[s]), s))
        for s in order[: size - sum(counts.values())]:
            counts[s] += 1
        if any(len(pools[s]) < counts[s] for s in active):
            raise ValueError(
                "Insufficient capacity for the requested per-source quotas"
            )
        selected = [row for s in active for row in rng.sample(pools[s], counts[s])]
        rng.shuffle(selected)
        return selected
    if mode != "weighted":
        raise ValueError("Expected manual, uniform, or weighted sampling")
    for s in active:
        rng.shuffle(pools[s])
    selected = []
    active = [s for s in active if pools[s]]
    for _ in range(size):
        s = rng.choices(active, [weights[k] for k in active])[0]
        selected.append(pools[s].pop())
        if not pools[s]:
            active.remove(s)
    return selected


def sample_mixture(
    registry,
    weights,
    *,
    size,
    seed,
    mode="manual",
    min_quality=None,
    difficulties=None,
    data_types=None,
    token_counter=None,
    tokenizer_id=None,
    max_sequence_tokens=None,
    weight_adapter: WeightAdapter | None = None,
):
    """Manual largest-remainder quotas, uniform examples, or weighted source draws.

    token_counter(row) returns (sequence tokens, supervised tokens) for the exact
    selected rendering/mask. No optimizer consumption is implied by selection.
    """
    if type(size) is not int or size < 1 or type(seed) is not int:
        raise ValueError("Use a positive integer row budget and integer seed")
    _weights(weights)
    if min_quality is not None:
        _score(min_quality)
    for labels in (difficulties, data_types):
        if labels is not None and (
            not isinstance(labels, (tuple, list, set, frozenset))
            or not all(isinstance(label, str) and label for label in labels)
        ):
            raise ValueError("A taxonomy filter must be a collection of labels")
    if tokenizer_id is not None:
        _text(tokenizer_id, "tokenizer_id")
    if (token_counter is None) != (tokenizer_id is None):
        raise ValueError(
            "Provide the token counter and its tokenizer identifier together"
        )
    if max_sequence_tokens is not None and (
        type(max_sequence_tokens) is not int
        or max_sequence_tokens < 1
        or token_counter is None
    ):
        raise ValueError(
            "A token budget needs a positive integer and an exact tokenizer"
        )
    splits = {}
    origin_content = {}
    candidates = []
    bindings, per_source = {}, {}
    per_type = defaultdict(Counter)
    pools = {s: [] for s in weights}
    for source in sorted(weights):
        rows, bindings[source] = registry.read(source)
        per_source[source] = Counter(raw=len(rows))
        for row in rows:
            bucket = per_type[row["data_type"]]
            bucket["raw"] += 1
            fingerprint = _identity(row)
            keys = [("content", fingerprint), ("task", row["task_id"])]
            keys += [("group", g) for g in row["group_ids"]]
            if "source_sha256" in row:
                origin = row["source_sha256"].lower()
                keys.append(("origin", origin))
                if origin_content.setdefault(origin, fingerprint) != fingerprint:
                    raise ValueError(
                        "Conflicting representations of one source trajectory"
                    )
            for key in keys:
                if splits.setdefault(key, row["split"]) != row["split"]:
                    raise ValueError(f"Cross-split leakage on {key[0]}")
            if row["split"] != "TRAIN":
                continue
            per_source[source]["train"] += 1
            bucket["train"] += 1
            candidates.append((source, row, fingerprint))

    # Prefer an eligible representation of a duplicate, then the best recorded score.
    def allowed(row):
        return (
            (
                min_quality is None
                or row["quality"] is not None
                and row["quality"] >= min_quality
            )
            and (difficulties is None or row["difficulty"] in difficulties)
            and (data_types is None or row["data_type"] in data_types)
        )

    effective_weights = weights
    if weight_adapter is not None:
        available = {s: set() for s in weights}
        for source, row, fingerprint in candidates:
            if allowed(row):
                available[source].add(fingerprint)
        effective_weights = weight_adapter(
            {s: len(v) for s, v in available.items()}, seed
        )
        _weights(effective_weights)
        if set(effective_weights) != set(weights):
            raise ValueError("Adapter must return weights for the same sources")
    candidates.sort(
        key=lambda e: (not allowed(e[1]), -(e[1]["quality"] or 0), e[0], e[1]["id"])
    )
    seen = set()
    for source, row, fingerprint in candidates:
        if effective_weights[source] == 0 or fingerprint in seen:
            continue
        seen.add(fingerprint)
        category = per_type[row["data_type"]]
        category["deduplicated"] += 1
        per_source[source]["deduplicated"] += 1
        if allowed(row):
            pools[source].append({**row, "source": source})
            per_source[source]["eligible"] += 1
            category["eligible"] += 1
    selected = _select(pools, effective_weights, size, mode, random.Random(seed))
    seq_total = target_total = 0
    for row in selected:
        source = per_source[row["source"]]
        category = per_type[row["data_type"]]
        source["sampled"] += 1
        category["sampled"] += 1
        if token_counter is not None:
            seq, target = token_counter(row)
            if type(seq) is not int or type(target) is not int or not 0 < target <= seq:
                raise ValueError("Invalid sequence/supervised token counts")
            seq_total += seq
            target_total += target
            for item in (source, category):
                item["sequence_tokens"] += seq
                item["supervised_tokens"] += target
    if max_sequence_tokens is not None and seq_total > max_sequence_tokens:
        raise ValueError("Selected rows exceed the requested sequence token budget")
    for bucket in [*per_source.values(), *per_type.values()]:
        for stage in ("raw", "train", "deduplicated", "eligible", "sampled"):
            bucket.setdefault(stage, 0)
        bucket["eligible_fraction_of_train"] = (
            bucket["eligible"] / bucket["train"] if bucket["train"] else None
        )
        bucket["sample_fraction"] = bucket["sampled"] / size
    return {
        "rows": selected,
        "report": {
            "schema_version": 1,
            "seed": seed,
            "mode": mode,
            "size": size,
            "weights": dict(weights),
            "effective_weights": dict(effective_weights),
            "sources": bindings,
            "by_source": per_source,
            "by_type": dict(per_type),
            "min_quality": min_quality,
            "difficulties": None if difficulties is None else sorted(difficulties),
            "data_types": None if data_types is None else sorted(data_types),
            "selected_sha256": digest(selected),
            "tokenizer_id": tokenizer_id,
            "max_sequence_tokens": max_sequence_tokens,
            "sampled_sequence_tokens": seq_total if token_counter is not None else None,
            "sampled_supervised_tokens": target_total
            if token_counter is not None
            else None,
            "actual_training_tokens": None,
            "actual_supervised_tokens": None,
        },
    }


def consumed_batch(batch_index, identities, attention_mask, labels):
    """Call from a successful training update, with the collator's unshifted labels.

    Count each non-padding input. Count a supervised causal target at t >= 1
    only if both adjacent positions are real and labels[t] is not ignored.
    The returned event contains IDs and counts, never token text or token IDs.
    """
    if type(batch_index) is not int or batch_index < 0 or not identities:
        raise ValueError("A consumed microbatch requires an index and examples")
    rows = []
    for (source, row_id), mask, target in zip(
        identities, attention_mask, labels, strict=True
    ):
        if hasattr(mask, "tolist"):
            mask = mask.tolist()
        if hasattr(target, "tolist"):
            target = target.tolist()
        if (
            len(mask) != len(target)
            or not mask
            or any(type(x) not in (bool, int) or x not in (0, 1) for x in mask)
            or any(type(x) is not int or (x != -100 and x < 0) for x in target)
        ):
            raise ValueError("Invalid collated attention mask or causal labels")
        count = sum(
            bool(mask[i]) and bool(mask[i - 1]) and target[i] != -100
            for i in range(1, len(mask))
        )
        rows.append(
            {
                "source": _text(source, "source"),
                "id": _text(row_id, "row id"),
                "sequence_tokens": sum(mask),
                "supervised_tokens": count,
            }
        )
    return {"index": batch_index, "rows": rows}


def with_training_consumption(mixture, log_path, *, expected_log_sha256, run_id):
    """Bind a finished trainer's complete sequence of consumed microbatches.

    Logs without this evidence (including legacy aggregate-only logs) leave
    actual_training_tokens unknown. Repeated epochs count repeated consumption.
    """
    _text(run_id, "run ID")
    event = json.loads(_bound_bytes(Path(log_path), expected_log_sha256))
    report = deepcopy(mixture["report"])
    if report.get("actual_training_tokens") is not None:
        raise ValueError("Mixture already has measured trainer consumption")
    selection = digest(mixture["rows"])
    if (
        event.get("schema_version") != "sft-consumption-v1"
        or event.get("completed") is not True
        or event.get("run_id") != run_id
        or event.get("selected_sha256") != selection
        or report["selected_sha256"] != selection
        or not isinstance(event.get("tokenizer_id"), str)
        or not event["tokenizer_id"].strip()
        or report["tokenizer_id"] not in (None, event["tokenizer_id"])
    ):
        raise ValueError(
            "Trainer log does not bind the completed run, tokenizer and selected data"
        )
    batches = event.get("microbatches")
    if (
        not isinstance(batches, list)
        or not batches
        or type(event.get("microbatch_count")) is not int
        or len(batches) != event["microbatch_count"]
    ):
        raise ValueError("Incomplete trainer consumption log")
    lookup = {(row["source"], row["id"]): row["data_type"] for row in mixture["rows"]}
    totals = Counter()
    for i, batch in enumerate(batches):
        if (
            type(batch["index"]) is not int
            or batch["index"] != i
            or not isinstance(batch["rows"], list)
            or not batch["rows"]
        ):
            raise ValueError("Duplicated, unordered or incomplete trainer microbatch")
        for row in batch["rows"]:
            key = (row["source"], row["id"])
            seq, target = row["sequence_tokens"], row["supervised_tokens"]
            if (
                key not in lookup
                or type(seq) is not int
                or type(target) is not int
                or seq < 1
                or not 0 <= target < seq
            ):
                raise ValueError("Unbound example or invalid consumed token counts")
            for bucket in (
                totals,
                report["by_source"][key[0]],
                report["by_type"][lookup[key]],
            ):
                for name, delta in (
                    ("actual_training_tokens", seq),
                    ("actual_supervised_tokens", target),
                ):
                    bucket[name] = bucket.get(name, 0) + delta
    report.update(
        totals,
        training_run_id=run_id,
        training_log_sha256=expected_log_sha256.lower(),
        training_tokenizer_id=event["tokenizer_id"],
        consumed_microbatches=len(batches),
    )
    return report
