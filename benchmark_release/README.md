# GoalBench

**0.2 modular preview:** [architecture/specification](MODULAR_SPECIFICATION.md).
The domain-independent kernel is in `goalbench_next`; `goalbench` retains the
0.1 Retail implementation. `python -m goalbench.cli` continues to use 0.1.
Original task/spec/source and frozen-release hashes are preserved.

```bash
python -m goalbench_next.cli validate
python -m goalbench_next.cli freeze --repeats 2 --output modular-plan.json
python -m goalbench_next.cli run --plan modular-plan.json --output runs/modular
python -m goalbench_next.cli verify-replay --run runs/modular --output modular-replay.json
```

The workspace document plugin is a separate original **simulation**, not a real
document-service integration. Its rule adapter supports ordinary text proposals,
draft edits without consent and confirmation-bound publication. Workspace-only
runs need no tau2 or model service; pass `--domains workspace --agents workspace-rule`
to freeze. The built-in adapters are scripted engineering probes, not real models.
The new Retail controller bridge is AftersalesAgent without the full old Session's
prechecks/readbacks; it is a different adapter, not a causal improvement comparison.

Register a new agent without changing the kernel using
`python -m goalbench_next.cli --registry examples.custom_registry:build_registry ...`.
For example, freeze workspace with `--domains workspace --agents workspace-rule workspace-batch`.
Registry modules are caller-selected trusted Python, not task-selected code or
an OS sandbox. Observation inputs contain only policy/tool schemas/public history.
Arbitrary free-text claim semantics still require REVIEW. Custom provider calls
need their own approved budget/ledger; this preview performs no new paid experiment.

0.2 task envelopes are in `modular_data/tasks.v2.json`. Converted Retail tasks
retain original development/candidate labels; they are not new unseen tasks.
`review-packet` in the new CLI produces blank reviewer fields for the full suite.
No GitHub publication or independent human review has occurred.

The sections below describe the retained 0.1 Retail workflow.

A reproducible **project extension** for multi-turn aftersales goal tracking and
execution reliability on pinned [tau2 Retail](https://github.com/sierra-research/tau2-bench).
The business environment, policy and tools are upstream work. This package adds
event-triggered intent changes, faults, external temporal/state checks, evidence
bindings and split/experiment contracts. It does not report official tau2 scores.

Version 0.1.0 is an **engineering preview**. Tasks and semantic labels are
provisional; independent human review and a formal frozen test comparison have
not occurred. [Specification](SPECIFICATION.md), [dataset card](DATASET_CARD.md),
[limitations](LIMITATIONS.md), [licensing](THIRD_PARTY_NOTICES.md).

## Install (Python 3.12)

From the extracted release folder, create an environment and install the pinned
upstream checkout. Do not install latest tau2 or update its checkout.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
git clone https://github.com/sierra-research/tau2-bench.git upstream
git -C upstream checkout 58e5e1ace69302e6982d27014569c03e0ffccdd2
python -m pip install -e "./upstream[dev]"
python -m pip install -e ".[test,api]"
```

The explicit checkout is needed to verify Git commit and bind the policy/data.
No model weights, historical task files, GPU or credentials are needed for smoke.
Dependency snapshot is in `requirements-observed.txt`; it records the verified
environment, not a guarantee of identical cross-platform binary dependencies.

## Validate, run, score, replay

Use a new output path every time. Relative paths are resolved from this folder.

```bash
python -m goalbench.cli validate
python -m pytest tests -q
python -m ruff check goalbench tests tools
python -m goalbench.cli freeze --ids side_question change_destination empty_read --systems baseline controlled --repeats 2 --output plan.json
python -m goalbench.cli run --plan plan.json --mode scripted --output runs/smoke
python -m goalbench.cli score --run runs/smoke --output rescore.json
python -m goalbench.cli verify-replay --run runs/smoke --output replay.json
python -m goalbench.cli review-packet --output review-packet.json
```

`scripted` is a hand-written public-observation engineering baseline, not a real
model experiment. It receives only public policy/tools/history. `baseline` uses
upstream LLMAgent semantics; `controlled` snapshots the existing project
confirmation/state harness; `reliable` adds its opt-in reliability controls.
Unsupported feasible exchanges count as failures for the controlled systems.
The task suite includes these weaknesses intentionally. No test is deleted to
fit the current Agent. Runtime snapshot origin hashes: `RUNTIME_ORIGINS.json`.

## Real provider experiment

`configs/deepseek.dev.json` fixes temperature=0, output=512 tokens, total maximum
96 calls and USD 0.25 estimated exposure **for this run only**. Set
`DEEPSEEK_API_KEY` through your environment/secret manager; do not put it in a
config or command history. The key is never serialized. This is paid execution.

```bash
python -m goalbench.cli freeze --ids side_question change_destination --systems baseline controlled --repeats 2 --config configs/deepseek.dev.json --output api-plan.json
python -m goalbench.cli run --plan api-plan.json --mode api --output runs/api
```

The runner saves a FULL-synchronous SQLite reservation before sending each
request. PENDING/UNKNOWN blocks new calls; no automatic retry or budget expansion.
An interrupted run preserves its journal, ledger and incomplete attempt. This
version deliberately requires an explicit separately labelled rerun rather than
automatic request resubmission. `summary.json` includes actual observed usage
and a conservative cost estimate; it is not the provider invoice. Seed is not
sent by this transport. Returned model name and finish reason are in receipts;
an unreported provider revision stays missing. Multiple model comparisons use
separate otherwise identical plans and `compare-models --runs ... --output ...`.
No second paid model experiment is implied by the comparison command existing.

## Evidence and results

Each attempt contains `episode.json`, append-only `runtime.jsonl`, `evidence.json`
and `score.json`. The episode distinguishes raw model calls, public assistant
messages, controller events, actual tools, prechecks, readbacks and full external
DB snapshots. The user never sees the evaluator DB/expected conditions. Runtime
flags cannot determine evaluator outcomes. `verify-replay` executes raw calls in
a fresh pinned environment without importing controller validators.

Per-metric PASS/FAIL/REVIEW/ERROR/NOT_APPLICABLE counts, planned denominators,
coverage, task-cluster descriptive intervals, tokens/tools/time/confirmation
costs are in `summary.json`. There is no composite score or training reward.
Free-text facts stay REVIEW unless a bounded deterministic check applies. A
state-correct operation can still violate authorization; read the metrics together.

`data/tasks.v1.json` is the versioned dataset; `schemas/task.schema.json` is the
exchange schema, and `goalbench/schema.py` enforces cross-field and split rules.
All development tasks may be inspected/debugged. `test_candidate` tasks cannot
be run through frozen comparison until real human review and promotion. Family
overlap is disclosed. Public tests cannot be permanently contamination-free.

[Results/submission format](RESULTS.md), [contributing](CONTRIBUTING.md),
[release preparation](RELEASE_PREPARATION.md). The release archive excludes the
parent workspace, credentials, model weights and private training artifacts.
