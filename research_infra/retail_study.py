"""Separate tool-access and scripted-role ablations on GoalBench Retail development fixtures."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from contracts.provenance import ROOT
from ._artifact_io import write_new
from .analysis import compare
from .retail_ablation import retail_binding, run_condition, verify_condition
from .sft_mixture import _source_snapshot
from .studies import run_study
from .tracker import read_json, save_json, sha256 as file_sha256, source_binding


DEFAULT_CONFIG = ROOT / "configs/research_retail_factors_v1.json"
BASELINES = {"tool": "all", "agent_role": "proposer_only"}


def _pinned_bytes(content, expected):
    if sha256(content).hexdigest() == expected:
        return content
    lf = content.replace(b"\r\n", b"\n")
    for candidate in (lf, lf.replace(b"\n", b"\r\n")):
        if sha256(candidate).hexdigest() == expected:
            return candidate
    raise ValueError("Retail suite hash mismatch")


@contextmanager
def _bound_suite(path, expected):
    native = path.read_bytes()
    content = _pinned_bytes(native, expected)
    if content == native:
        yield path
    else:
        # Restore the exact frozen byte stream after a Git EOL conversion.
        with TemporaryDirectory() as temp:
            canonical_path = Path(temp) / "tasks.v2.json"
            canonical_path.write_bytes(content)
            yield canonical_path


def _read_protocol(cfg_path, suite_override):
    cfg_path = Path(cfg_path)
    raw = cfg_path.read_bytes()
    cfg = json.loads(raw)
    keys = {"schema_version", "suite", "suite_sha256", "upstream_commit", "seed", "limits",
            "tool_levels", "role_levels", "task_ids"}
    if set(cfg) != keys or cfg["schema_version"] != "retail-tool-role-study-v1":
        raise ValueError("Expected a retail-tool-role-study-v1 configuration")
    if (cfg["tool_levels"] != ["all", "without_product_details"] or
            cfg["role_levels"] != ["proposer_only", "proposer_with_controller"]):
        raise ValueError("Expected the tool and role contrasts with their common baseline")
    if type(cfg["seed"]) is not int or cfg["seed"] != 0:
        raise ValueError("This deterministic scripted benchmark records sample 0")
    if set(cfg["limits"]) != {"steps", "tools", "user_turns", "same_read"} or not all(
            type(v) is int and 1 <= v <= 200 for v in cfg["limits"].values()):
        raise ValueError("Invalid execution limits")
    suite = Path(suite_override).resolve() if suite_override else (cfg_path.resolve().parent / cfg["suite"]).resolve()
    content = _pinned_bytes(suite.read_bytes(), cfg["suite_sha256"])
    ids = cfg["task_ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct development task IDs")
    selected = [t["id"] for t in json.loads(content) if t["domain"] == "retail" and t["split"] == "dev" and t["id"] in ids]
    if selected != ids:
        raise ValueError("Select only Retail development tasks in source order")
    return cfg, raw, suite


def run_retail_studies(config_path, output, *, command, suite_path=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    cfg, raw, suite = _read_protocol(config_path, suite_path)
    with _bound_suite(suite, cfg["suite_sha256"]) as bound:
        return _run(cfg, raw, bound, output, command)


def _run(cfg, raw, suite, output, command):
    runtime = retail_binding(suite, cfg["task_ids"])
    if runtime["upstream_commit"] != cfg["upstream_commit"] or runtime["suite_sha256"] != cfg["suite_sha256"]:
        raise ValueError("Runtime or suite binding disagrees with the protocol")
    sources = source_binding()
    sources["source_sha256"].update(runtime["release_sources_sha256"])
    snapshot = _source_snapshot(sources["source_sha256"])
    sources.update(study_config_sha256=sha256(raw).hexdigest(), source_archive_sha256=sha256(snapshot).hexdigest(),
                   upstream_sources_sha256=runtime["upstream_sources_sha256"], retail_policy_sha256=runtime["policy_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "input_config.json", raw)
    write_new(output / "source_snapshot.tar.gz", snapshot)
    save_json(output / "runtime_binding.json", runtime)
    sources["runtime_binding_file_sha256"] = file_sha256(output / "runtime_binding.json")
    settings = {
        "model": "GoalBench PublicRuleProposer; deterministic scripted engineering mode",
        "dataset": {"suite_sha256": cfg["suite_sha256"], "split": "Retail dev", "label_status": "PROVISIONAL"},
        "prompt": "fixed upstream retail policy and GoalBench public protocol; controller owns its delegated instructions",
        "reward": "none during execution", "training": {"optimizer_steps": 0},
        "sampling": "deterministic; one fresh in-memory episode per task and condition",
        "environment": {"version": "GoalBench RetailDomain", "commit": runtime["upstream_commit"], "limits": cfg["limits"]},
        "evaluation": "GoalBench independent runtime and Retail checks, including REVIEW and NOT_APPLICABLE",
        "tools": {"access": "all"}, "agent_role": "proposer_only", "task_ids": cfg["task_ids"],
    }

    def workload(config, directory):
        role = config["settings"]["agent_role"]
        return run_condition(suite, cfg["task_ids"], tool_access=config["settings"]["tools"]["access"],
                             agent_role=role, limits=cfg["limits"], seed=config["seed"], output=directory)

    studies = {}
    for kind, factor, levels, hypothesis in (
        ("tool", "tools.access", cfg["tool_levels"], "Removing product lookup changes exchange execution on fixed tasks."),
        ("agent_role", "agent_role", cfg["role_levels"], "Delegating proposal and confirmation handling changes execution outcomes."),
    ):
        design = {"study": f"GoalBench Retail {kind} ablation", "kind": kind, "hypothesis": hypothesis,
                  "settings": settings, "seeds": [cfg["seed"]], "factors": [factor],
                  "variants": {level: {factor: level} for level in levels}}
        studies[kind] = run_study(output / kind, design, workload, command=command, binding=sources,
                                  upstream_commit=runtime["upstream_commit"])
    return studies


def verify_retail_studies(output, *, suite_path):
    output = Path(output)
    cfg, _, suite = _read_protocol(output / "input_config.json", suite_path)
    with _bound_suite(suite, cfg["suite_sha256"]) as bound:
        return _verify(cfg, bound, output)


def _verify(cfg, suite, output):
    baseline = {}
    summaries = {}
    for kind, baseline_name in BASELINES.items():
        study = output / kind
        archived = read_json(study / "report/comparison.json")
        report = compare(study / "runs", [r["run_id"] for r in archived["runs"]])
        levels = cfg["tool_levels" if kind == "tool" else "role_levels"]
        if (archived != report or report["design"]["kind"] != kind or set(report["levels"]) != set(levels)
                or report["design"]["upstream_commit"] != cfg["upstream_commit"]):
            raise ValueError("Wrong or incomplete Retail factor comparison")
        binding = report["design"]["source"]
        for name, key in (("input_config.json", "study_config_sha256"), ("source_snapshot.tar.gz", "source_archive_sha256"),
                          ("runtime_binding.json", "runtime_binding_file_sha256")):
            if file_sha256(output / name) != binding[key]:
                raise ValueError(f"Shared artifact hash mismatch: {name}")
        for item in report["runs"]:
            directory = study / "runs" / item["run_id"]
            condition = read_json(directory / "condition.json")
            tool = item["variant"] if kind == "tool" else BASELINES["tool"]
            role = item["variant"] if kind == "agent_role" else BASELINES["agent_role"]
            if (condition["tool_access"], condition["agent_role"], condition["task_ids"], condition["limits"],
                    condition["seed"]) != (tool, role, cfg["task_ids"], cfg["limits"], cfg["seed"]):
                raise ValueError("Retail intervention or task coverage differs from its declared condition")
            check = verify_condition(suite, directory)
            actual = {k: v for k, v in item["values"].items() if not k.startswith("run.")}
            if check["metrics"] != actual:
                raise ValueError("Replayed Retail evidence differs from recorded metrics")
            summaries[f"{kind}/{item['variant']}"] = check["semantic_sha256"]
            if item["variant"] == baseline_name:
                baseline[kind] = check["semantic_sha256"]
    if len(baseline) != 2 or len(set(baseline.values())) != 1:
        raise ValueError("The two independently executed common baselines differ")
    return {"conditions": summaries, "common_baseline_semantic_sha256": baseline["tool"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--suite", type=Path, help="relocated GoalBench suite with the same raw hash")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        print(json.dumps(verify_retail_studies(args.verify, suite_path=args.suite or ROOT / "benchmark_release/modular_data/tasks.v2.json")))
        return 0
    cmd = [sys.executable, "-m", "research_infra.retail_study", *(sys.argv[1:] if argv is None else argv)]
    studies = run_retail_studies(args.config, args.output, command=cmd, suite_path=args.suite)
    print(json.dumps({kind: len(report["runs"]) for kind, report in studies.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
