"""Reproducible local prompt study on a scripted counter agent."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from html import escape
from pathlib import Path

from contracts.json_io import canonical
from contracts.provenance import digest
from contracts.request_ledger import _safe
from .analysis import compare, export_table
from .credit import Token, assign_credit
from .datasets import DatasetRegistry, sample_mixture
from .evaluation import evaluate, evaluate_groups
from .failures import analyze_failures, failure_counts
from .prompts import PromptRegistry, PromptTemplate, run_ablation
from .replay import replay_episode, run_mock_episode
from .rewards import reward_summary, score_episode
from .tracker import Run, read_json, save_json, source_binding, write_new
from .trajectory import read_episodes, write_episodes


CODEC = "synthetic-utf8-bytes-v1"


def _count(text):
    return len(text.encode("utf-8"))


def _example_tokens(row):
    return _count(row["input"] + "\n" + row["target"]), _count(row["target"])


def _credits(ep, score):
    # This codec describes post-hoc encoding of structured mock actions. The
    # counter policy generates no LM tokens, logprobs or provider usage.
    tokens = []
    for step in ep.steps:
        for mask, body in [(False, step.observation), (True, [step.tool_name, step.tool_arguments])]:
            for byte in canonical(body).encode():
                tokens.append(Token(ep.episode_id, step.step_id, step.action_id if mask else None,
                                    len(tokens), byte, mask, CODEC + "/posthoc-counter-json"))
    tokens[-1] = replace(tokens[-1], termination_reason=ep.termination_reason)
    values = {s["step_id"]: s["reward"] for s in score["step_rewards"] if s["reward"] is not None}
    rows = assign_credit(tokens, mode="step", values=values, origin=score["trajectory_sha256"])
    return [row.to_dict() for row in rows]


def _run_condition(run, settings, prompt, mixture, study_config):
    path = run.path
    save_json(path / "input.json", study_config)
    save_json(path / "mixture.json", mixture)
    save_json(path / "prompt.json", {"text": prompt, **settings["prompt"]})
    episodes = [run_mock_episode(episode_id=t["id"], task_id=t["id"], experiment_id=run.run_id,
                                 prompt=prompt, initial=t["initial"], target=t["target"])
                for t in settings["environment"]["tasks"]]
    write_episodes(path / "episodes.jsonl", episodes)
    episodes = read_episodes(path / "episodes.jsonl")
    scores = [score_episode(ep, settings["reward"]["weights"]) for ep in episodes]
    summary = reward_summary(scores)
    save_json(path / "rewards.json", {"episodes": scores, "summary": summary})
    save_json(path / "credit.json", {"codec": CODEC, "origin": "posthoc serialized mock actions",
                                      "episodes": [_credits(ep, s) for ep, s in zip(episodes, scores, strict=True)]})
    replay = [step for ep in episodes for step in replay_episode(ep)]
    save_json(path / "replay.json", replay)
    if any(step["status"] != "MATCH" for step in replay):
        raise ValueError("Mock re-execution differs from recorded result")
    cases = analyze_failures(episodes)
    save_json(path / "failures.json", {"candidates": cases, "counts": failure_counts(cases)})
    metrics = evaluate(episodes)
    save_json(path / "evaluation.json", {"metrics": metrics, "groups": evaluate_groups(episodes)})
    values = {name: entry["value"] for name, entry in metrics.items()}
    values.update(mean_reward=summary["mean"], candidate_failures=len(cases),
                  prompt_codec_tokens=settings["prompt"]["tokens"])
    files = ["input.json", "mixture.json", "prompt.json", "episodes.jsonl", "rewards.json",
             "credit.json", "replay.json", "failures.json", "evaluation.json"]
    run.finish(values, files, cost_usd=metrics["execution_cost_usd"]["value"])
    return {"run_id": run.run_id, "metrics": values}


def _report_html(report):
    selected = {"task_success_rate", "step_success_rate", "mean_reward", "candidate_failures",
                "execution_cost_usd", "prompt_codec_tokens"}
    variants = sorted(report["levels"])
    stats = {(r["metric"], r["variant"]): r for r in report["statistics"]}
    headings = "".join(f"<th>{escape(v)}</th>" for v in variants)
    rows = ""
    for name in sorted(selected):
        cells = "".join(f"<td>{stats[name,v]['mean']:.4g}</td>" if stats[name,v]["mean"] is not None
                        else "<td>unobserved</td>" for v in variants)
        rows += f"<tr><th>{escape(name)}</th>{cells}</tr>"
    refs = "".join(f"<li>{escape(r['variant'])} · seed {r['seed']} · <code>{r['run_id']}</code></li>"
                   for r in report["runs"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Counter study results</title>
<style>body{{font:18px system-ui,sans-serif;color:#172d37;background:#fafbf9;max-width:940px;margin:40px auto}}
h1{{font-size:36px;margin:0}}h2{{font-size:21px;margin:25px 0 8px}}p,li{{line-height:1.45}}
table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:9px 16px;border-bottom:1px solid #cad7d6}}
th{{text-align:left}}td{{font-variant-numeric:tabular-nums}}thead{{background:#dceae7}}code{{font-size:15px}}</style>
<h1>{escape(report["design"]["study"])}</h1><p>{escape(report["design"]["hypothesis"])}</p>
<h2>Measured means across configured seeds</h2><table><thead><tr><th>Metric</th>{headings}</tr></thead>
<tbody>{rows}</tbody></table><p>Scripted CPU runs. Prompt length uses the fixture byte codec.
The policy produced no model token usage. Cost is in USD.</p><h2>Verified runs</h2><ul>{refs}</ul></html>"""


def demo(config_path, output, *, command):
    cfg = read_json(config_path)
    _safe(cfg)
    if cfg["schema_version"] != "counter-study-v1":
        raise ValueError("Unknown demo config version")
    seeds, tasks = cfg["seeds"], cfg["tasks"]
    if not seeds or not all(type(s) is int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct integer seeds")
    task_ids = [t["id"] for t in tasks]
    if not tasks or len(set(task_ids)) != len(tasks):
        raise ValueError("Distinct task identities required")
    template = PromptTemplate(**cfg["template"])
    prompts = {template.render(enabled): (name, enabled) for name, enabled in cfg["variants"].items()}
    if not prompts or len(prompts) != len(cfg["variants"]):
        raise ValueError("Variants must render distinct prompts")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    registry = DatasetRegistry(out / "registry")
    templates = PromptRegistry(out / "registry")
    templates.register(template)
    template = templates.get(template.version)
    for name, rows in cfg["datasets"].items():
        if set(task_ids).intersection(row["task_id"] for row in rows):
            raise ValueError("Demo separates sample preparation from evaluation tasks")
        registry.register_synthetic(name, "v1", rows)
    mix = sample_mixture(registry, **cfg["mixture"], token_counter=_example_tokens, tokenizer_id=CODEC)
    binding = source_binding()
    controls = {
        "model": "scripted-counter-v1", "tools": ["read_counter", "add"],
        "environment": {"version": "mock-counter-v1", "tasks": tasks},
        "dataset": {"version": "v1", "mixture_config": cfg["mixture"], "sources": mix["report"]["sources"],
                    "selected_sha256": mix["report"]["selected_sha256"]},
        "sampling": {"temperature": None, "policy": "deterministic"},
        "evaluation": {"version": "counter-oracle-v1", "task_ids": task_ids},
    }
    run_ids = []

    def dispatch(prompt, locked):
        name, enabled = prompts[prompt]
        seed = locked.pop("seed")
        settings = {**locked, "task_ids": task_ids,
                    "prompt": {"version": template.version, "template_sha256": digest(template.snapshot()),
                               "enabled": enabled, "sha256": digest(prompt), "tokens": _count(prompt), "codec": CODEC},
                    "reward": {"version": "research-reward-v1", "weights": cfg["reward_weights"]},
                    "training": {"method": None, "optimizer_steps": 0}}
        spec = {"study": cfg["study"], "kind": "prompt", "variant": name, "hypothesis": cfg["hypothesis"],
                "factors": ["prompt.enabled", "prompt.sha256", "prompt.tokens"], "seed": seed, "settings": settings}
        with Run(out / "runs", spec, command=command, binding=binding) as run:
            return _run_condition(run, settings, prompt, mix, cfg)

    for seed in seeds:
        jobs = run_ablation(template, cfg["variants"], {**controls, "seed": seed}, dispatch,
                            count_tokens=_count, tokenizer_id=CODEC)
        run_ids.extend(j["result"]["run_id"] for j in jobs)
    report = compare(out / "runs", run_ids)
    export_table(report, out / "report")
    write_new(out / "report/results.html", _report_html(report).encode())
    return {"study": cfg["study"], "runs": len(run_ids), "episodes": len(task_ids) * len(run_ids),
            "variants": dict(Counter(r["variant"] for r in report["runs"])), "report": str(out / "report")}
