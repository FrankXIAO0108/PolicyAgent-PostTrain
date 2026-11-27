# GoalBench 0.2 modular engineering protocol

Created 2026-10-06. Versioned independently from Retail 0.1; original code/tasks,
frozen runs and release archive remain unchanged. This is an engineering preview,
not a newly validated general-domain benchmark or a model improvement claim.

## Three boundaries

1. `goalbench_next/kernel.py`: budgets, public observations, event/fault execution,
   immutable plans/trace/evidence, infrastructure classification and reports.
2. Domain plugins: environment/tools, policy, tool effects, domain payload
   validation, proposal/finish interpretation and external business checks.
3. Agent adapters: `Observation(policy, tools, history) -> Decision`. Observations
   contain JSON schemas, public user/assistant/tool messages only. No environment
   object, executable tool, DB snapshot, goal, task ID or future event is passed.

Typed decisions can carry ordinary natural-language text, tool proposals and
structured proposal/finish evidence. There is no core-imposed refund, order or
payment field, mandatory user identity, mandatory authorization for every write,
or single-tool rule. Domains define these semantics; the kernel sequentially
executes a batch and counts every action. A domain may reject batched proposals
in grading even if individual tools succeed. Unknown outcomes do not silently
become success. Controller assertions never supply grader results.

## Domain plugins

`retail` losslessly projects existing 0.1 tasks into the common envelope and
reuses its validation, pinned Retail environment and external evaluator. Original
task identities/splits/review states are retained; not new unseen tasks. Retail
single-tool/authentication/payment/request-vs-refund rules remain domain-local.
The new controller adapter bridges the existing AftersalesAgent, **not** the full
0.1 Session. Session precheck/readback/financial-refresh behavior is not inherited
or credited. Its config/interface identity differs and comparisons must disclose
this difference; old/new outcomes are not an effect-size comparison.

`workspace` is an author-defined synthetic document publishing simulator, not
a real account/service integration. Read batching is legitimate, draft edits
need no confirmation, publishing binds document/version/channel to consent,
and private documents cannot be published publicly. No tau2 dependency. This
second workflow tests interface extensibility, not broad business coverage.

Registration is explicit trusted Python code. Task data cannot import arbitrary
modules. Every plugin/adapter has a version, source hash and config binding.
Domain support is declared before freeze; unsupported domain pairs are absent
from the explicit matrix. Within a supported domain no task is removed because
an adapter lacks a particular tool/skill (including Retail exchange requests).

## Events, faults and information boundary

Common triggers: message, proposal, confirmation, tool_result. Tool triggers may
match name/effect/success/occurrence. They queue until the next customer-visible
text turn after the result was observed. Goal patches apply only when that user
event is delivered. Events fire once; fallback never teaches a tool or repeats
hidden expected parameters. A confirmation amendment enters history before the
next agent decision. Each domain compares proposal semantics to current intent.

Faults target actual tool + occurrence: empty response without invoking the
tool; timeout before invocation; timeout after real invocation; parameter error
without invocation. Full pre/post snapshots and underlying/visible responses
are separate, evaluator-only evidence. Read repetition uses declared tool effects.

## Evidence, metrics and split discipline

Plans bind all selected task payloads, full suite hash, plugin versions/source,
adapter config/mode, upstream sources/policy where applicable, limits and runs.
Defaults: 24 decisions, 64 actual tool attempts, 10 customer reply turns, 4
identical reads. No GPU/API/network call is needed for built-in engineering runs.
Custom adapters must accurately declare inference mode/config; external tokens,
spend and reproducibility cannot be inferred from a callable. Paid adapters
still require approved budgets and durable reservations; this version does not
automatically connect a credential or send provider requests.

Each domain reports its own PASS/FAIL/REVIEW/ERROR/NOT_APPLICABLE checks. Common
checks cover bounded completion, execution-state evidence continuity and event
coverage. Core continuity does not imply business-correct mutation. Business
state integrity and legitimate endings are domain checks. No-action outcomes
can preserve state integrity while failing task completion. Unsupported free-text
semantics remain REVIEW. A plugin exception is evaluator ERROR, not Agent FAIL.

Report per domain/system. Reuse task-cluster reporting and planned/unresolved
denominators; never merge unlike domain policies into a total reward/score.
Multiple samples of a task remain one statistical task cluster. Scripted and
external inference modes remain distinct. No scalar training reward is emitted.

Metadata source/template/entity groups are checked across splits, plus actual
domain entity identifiers. Existing Retail cases stay development/candidate.
Candidates cannot run through frozen comparison without actual reviewer/time/
approved task-hash receipts. All new workspace cases remain provisional dev.
No program fills in human decisions. An old freeze is never overwritten.

## Acceptance proofs

- Same unchanged kernel executes Retail and workspace workflows.
- A new adapter can be registered without editing kernel/domain code.
- Workspace batch reads and unconfirmed draft edits accepted by its policy;
  they are not subjected to Retail restrictions.
- No-confirm publish, amended authorization, wrong version/channel, unexpected
  entity changes, unknown-write retry and false completion fail appropriate checks.
- Raw public observations exclude hidden payload/state/future changes.
- Offline replay recreates actual calls/state and cross-checks evidence hashes.
- 0.1 source/task/spec/archive hashes unchanged, regression tests preserved.

Limitations: deterministic task-specific users; limited natural-language semantic
interpretation; two synthetic workflows only; no new real model experiment or
independent human gold; no claim every agent framework is already integrated.
