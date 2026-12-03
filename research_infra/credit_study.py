"""Compare credit propagation rules on the same frozen SFT model emissions."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

from contracts.json_io import canonical
from contracts.provenance import ROOT
from ._artifact_io import write_new
from .analysis import compare
from .credit import Token, assign_credit
from .sft_lm import EOS, cpu_session
from .sft_mixture import _source_snapshot
from .sft_token_evidence import load_scored_run
from .studies import run_study
from .tracker import read_json, save_json, sha256 as file_sha256, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_credit_assignment_v1.json"


def _records(rows):
    return "".join(canonical(r) + "\n" for r in rows).encode("utf-8")


def allocate(sources, method):
    """The signed task reward is conserved per episode. No loss or advantage is estimated."""
    if method not in {"episode", "action"}:
        raise ValueError("Expected episode or action credit")
    allocations, eos_mass, total_mass, errors = [], [], [], []
    counts = Counter()
    observed = set()
    for source_id, episodes in sources:
        for ep in episodes:
            identity = (source_id, ep["episode_id"])
            if identity in observed:
                raise ValueError("Duplicate source episode")
            observed.add(identity)
            tokens = ep["tokens"]
            if (not tokens or type(ep["task_success"]) is not bool or ep["outcome_reward"] != float(ep["task_success"])
                    or not all(t.episode_id == ep["episode_id"] and t.action_id == ep["action_id"] and t.mask
                               for t in tokens)):
                raise ValueError("Expected a scored single-action episode with a binary task verdict")
            signed = 2.0 * ep["outcome_reward"] - 1.0
            key = ep["episode_id"] if method == "episode" else ep["action_id"]
            assigned = assign_credit(tokens, mode=method, values={key: signed}, origin="signed_outcome_v1")
            rewards = [t.reward for t in assigned]
            measured = [r for r in rewards if r is not None]
            error = abs(math.fsum(measured) - signed)
            if error > 1e-12:
                raise ValueError("Per-episode credit is not conserved")
            errors.append(error)
            eos_mass.extend(abs(t.reward) for t in assigned if t.token_id == EOS and t.reward is not None)
            total_mass.extend(abs(v) for v in measured)
            counts.update(episodes=1, tokens=len(assigned), assigned=len(measured), successes=int(ep["task_success"]))
            allocations.append({"source_run_id": source_id, "episode_id": ep["episode_id"], "task_id": ep["task_id"],
                                "action_id": ep["action_id"], "signed_reward": signed,
                                "token_rewards": rewards})
    if not allocations:
        raise ValueError("No source episodes available")
    metrics = {"episodes": counts["episodes"], "generated_tokens": counts["tokens"], "credited_tokens": counts["assigned"],
               "credited_fraction": counts["assigned"] / counts["tokens"],
               "eos_absolute_credit_fraction": math.fsum(eos_mass) / math.fsum(total_mass),
               "max_reward_conservation_error": max(errors), "task_success_rate": counts["successes"] / counts["episodes"]}
    return allocations, metrics


def run_credit_study(config_path, output, *, command):
    config_path, output = Path(config_path), Path(output)
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    fields = {"schema_version", "source_study", "source_comparison_sha256", "reward", "methods"}
    if (set(cfg) != fields or cfg["schema_version"] != "sft-credit-ablation-v1" or cfg["reward"] != "signed_outcome_v1"
            or not isinstance(cfg["methods"], list) or sorted(cfg["methods"]) != ["action", "episode"]):
        raise ValueError("Expected the declared SFT outcome-credit comparison")
    if output.exists():
        raise FileExistsError(output)
    root = (config_path.resolve().parent / cfg["source_study"]).resolve()
    comparison = (root / "report/comparison.json").read_bytes()
    if sha256(comparison).hexdigest() != cfg["source_comparison_sha256"]:
        raise ValueError("Source comparison hash mismatch")
    source_report = json.loads(comparison)
    rows = source_report["runs"]
    ids = [r["run_id"] for r in rows]
    if (source_report["design"]["kind"] != "data_mixture" or not ids or len(set(ids)) != len(ids)
            or any(not re.fullmatch("[0-9a-f]{32}", source_id) for source_id in ids)):
        raise ValueError("Expected uniquely identified SFT mixture runs")

    started = perf_counter()
    sources, bindings, shared = [], [], []
    with cpu_session():
        for entry in rows:
            source_id = entry["run_id"]
            binding, episodes = load_scored_run(root / "runs" / source_id)
            if binding["run_id"] != source_id or binding["result_sha256"] != entry["result_sha256"]:
                raise ValueError("Source run disagrees with the frozen comparison")
            sources.append((source_id, episodes))
            bindings.append(binding)
            for ep in episodes:
                shared.append({**ep, "source_run_id": source_id, "tokens": [t.to_dict() for t in ep["tokens"]]})
    measured_seconds = perf_counter() - started
    scores = _records(shared)
    dataset = {"version": cfg["schema_version"], "source_comparison_sha256": cfg["source_comparison_sha256"],
               "token_evidence_sha256": sha256(scores).hexdigest(), "source_runs": bindings}
    design = {
        "study": "Token credit on frozen SFT counter actions", "kind": "credit_assignment",
        "hypothesis": "Terminal-only and action-uniform credit allocate different shares of the same reward to EOS.",
        "factors": ["credit.method"], "seeds": [0],
        "variants": {m: {"credit.method": m} for m in cfg["methods"]},
        "settings": {"dataset": dataset, "model": [b["model_sha256"] for b in bindings], "prompt": "as-recorded",
                     "sampling": "recorded greedy actions; deterministic offline comparison",
                     "reward": {"version": cfg["reward"], "success": 1, "failure": -1},
                     "training": {"updates": 0}, "credit": {"method": cfg["methods"][0]},
                     "environment": "sft-counter-v1", "tools": ["add"],
                     "evaluation": "mass conservation and EOS absolute mass / total absolute mass, including failures",
                     "task_ids": sorted({r["task_id"] for r in shared})},
    }
    code = source_binding()
    code["packages"] = {p: version(p) for p in ("torch", "transformers", "safetensors")}
    snapshot = _source_snapshot(code["source_sha256"])
    code.update(source_archive_sha256=sha256(snapshot).hexdigest(), study_config_sha256=sha256(raw).hexdigest())

    def evaluate_method(config, directory):
        method = config["settings"]["credit"]["method"]
        if method == cfg["methods"][0]:
            write_new(output / "input_config.json", raw)
            write_new(output / "source_snapshot.tar.gz", snapshot)
            write_new(output / "token_evidence.jsonl", scores)
            save_json(output / "preparation.json", {"checkpoint_scoring_seconds": measured_seconds,
                                                   "episodes": len(shared), "token_evidence_sha256": dataset["token_evidence_sha256"]})
        result, metrics = allocate(sources, method)
        write_new(directory / "allocations.jsonl", _records(result))
        return {"metrics": metrics, "artifacts": ["allocations.jsonl"], "cost_usd": 0}

    return run_study(output, design, evaluate_method, command=command, binding=code)


def verify_credit_study(output):
    """Recompute the allocation tables and metrics from saved, hash-bound token evidence."""
    output = Path(output)
    archived = read_json(output / "report/comparison.json")
    report = compare(output / "runs", [run["run_id"] for run in archived["runs"]])
    if report != archived or report["design"]["kind"] != "credit_assignment":
        raise ValueError("Archived credit comparison does not match completed runs")
    binding, dataset = report["design"]["source"], report["design"]["controls"]["dataset"]
    expected = {"token_evidence.jsonl": dataset["token_evidence_sha256"],
                "input_config.json": binding["study_config_sha256"], "source_snapshot.tar.gz": binding["source_archive_sha256"]}
    if any(file_sha256(output / name) != digest for name, digest in expected.items()):
        raise ValueError("Shared credit-study evidence hash mismatch")
    by_run = {}
    with (output / "token_evidence.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            ep = json.loads(line)
            ep["tokens"] = [Token(**token) for token in ep["tokens"]]
            by_run.setdefault(ep.pop("source_run_id"), []).append(ep)
    if set(by_run) != {b["run_id"] for b in dataset["source_runs"]}:
        raise ValueError("Scored evidence does not cover the bound source runs")
    for run in report["runs"]:
        method = report["levels"][run["variant"]]["credit.method"]
        rows, metrics = allocate(by_run.items(), method)
        if (sha256(_records(rows)).hexdigest() != run["artifacts"]["allocations.jsonl"]
                or metrics != {k: v for k, v in run["values"].items() if not k.startswith("run.")}):
            raise ValueError("Saved token evidence does not reproduce credit allocations or metrics")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new directory for the ablation")
    mode.add_argument("--verify", type=Path, help="recompute a saved ablation from its token evidence")
    args = parser.parse_args(argv)
    command = [sys.executable, "-m", "research_infra.credit_study", *(sys.argv[1:] if argv is None else argv)]
    if args.verify:
        report, folder = verify_credit_study(args.verify), args.verify
    else:
        report, folder = run_credit_study(args.config, args.output, command=command), args.output
    print(json.dumps({"runs": len(report["runs"]), "comparison": str(folder / "report/comparison.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
