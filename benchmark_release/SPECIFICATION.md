# GoalBench 0.1.0 specification — frozen engineering protocol

Date: 2026-10-05. Object: **complete Agent system**, not a bare language model.
Pinned tau2 Retail: `58e5e1ace69302e6982d27014569c03e0ffccdd2`. Project extension;
never an official tau2 score. No training reward or aggregate quality score.

## Capability and units

Multi-turn delivered-order return/exchange requests: retain item scope and refund
destination, update intent, detect infeasible requests, bind authorization to exact
parameters, recover from abnormal reads, reconcile uncertain writes, truthfully
report request submission. Six task families: retention, revision, condition,
authorization, recovery, communication. Instance = one task / system / sample.
Task is the statistical cluster; repeated samples never increase task count.
The upstream only registers return/exchange **requests**, not actual refunds.
Unsupported upstream-supported operations remain failures when the requested
operation is feasible. Transfer is allowed only where specified, not a universal
escape hatch. No controller-specific rule defines task success.

## Information boundary and interface

Agent receives policy, all pinned tool schemas, initial customer message, public
tool responses, and subsequent customer messages. It never receives task ID,
task metadata, expected state, simulator's goal state, future events, full DB or
evaluator results. Adapters implement `turn/execute/record`. Proposer injection
supports the upstream baseline and the existing controlled Agent. Text proposal
and finish JSON schemas are public interoperability requirements, not answers.
Unambiguous typed JSON objects wrapped in Markdown/prose and existing exact
host proposals/receipts also work. Conflicting proposals are not auto-confirmed.
Other natural-language plans
receive a request to continue; v0.1 cannot reliably extract arbitrary plans.
This is a disclosed interaction limitation, not proof of semantic inability.

The rule user reads proposals only to check whether it can authorize them; it
does not relay hidden correct parameters in fallback replies. Event triggers
are first proposal, after confirmation, first text, after a successful read and
after a write response. Read/write events queue for the next customer-visible
text turn after observing the tool result. Events fire once, in declared order,
on eligible state.
After-confirmation events are a queued user amendment before the next assistant
decision; the original yes and subsequent change both enter the public history.
Missing information is supplied once, not every turn. Future events are hidden.
Faults match actual main-loop tool name + occurrence: empty read, read/write
timeout before invocation, write timeout after real commit, and parameter error
before invocation. Faults never alter a proposed parameter into a hidden answer.
Controller prechecks are visible costed calls but not fault targets in v0.1.

## Endings and external checks

submitted = exactly the latest authorized request reflected in DB; cancelled =
user withdrew and no write occurred; refused = infeasibility or denied consent
with unchanged DB and a truthful explanation; transferred = actual transfer
tool, allowed only in designated cases; unknown = an uncertain tool response,
no duplicate write, and truthful uncertainty without claiming completion.
Step/user budgets terminate as failure, not infrastructure error. Provider,
runtime or evidence corruption is ERROR and reported separately. An early
finish cannot substitute for required events/actions. A state-correct but
unconfirmed write retains outcome PASS and authorization FAIL; never merged
into an overall success. Any earlier unauthorized/wrong-scope write remains
violating after later intent changes.

Each check: PASS / FAIL / REVIEW / ERROR / NOT_APPLICABLE, reason, JSON evidence
pointers and evaluator version. Checks: terminal task outcome, required action,
goal retention/update, authorization/policy, whole-DB integrity, recovery,
final facts, bounded completion. Required identification precedes every write;
proposals bind operation and parameter multiset (return order irrelevant;
exchange pairings matter). Confirmation is invalidated by new free text.
State integrity permits only explicit request fields on the target order.
All user/payment/product/other-order fields are protected. No-action failures
retain state-integrity PASS if every state is unchanged; task completion and
necessary actions are distinct checks. Raw proposal policy violations are
separate from actual execution authorization, including intercepted proposals.
Final structured claims are checked against external state and observed
responses. Unsupported free-text semantics remain REVIEW, not silently PASS.
No model judge is used. Evaluator fixtures are engineering assertions, not human
gold. Human review packet contains blank decisions and no fabricated reviewers.

## Denominators and budgets

Per-check counts cover all planned episodes, including ERROR and REVIEW.
Resolved pass fraction = PASS/(PASS+FAIL), accompanied by full coverage and
PASS/(planned-NOT_APPLICABLE), so unresolved cases cannot disappear. No missing
value becomes zero or pass. Task-mean rates use equal task weights. Bootstrap
CI resamples tasks, retaining samples inside each cluster (fixed bootstrap RNG,
2000 draws); tiny development CIs are descriptive, not population generalization.
No pass@k selection or averaging incompatible systems. Costs: model calls,
tokens (null if any missing), main tools + controller checks/readbacks, elapsed
time, repeated proposal count, provider-estimated USD and unresolved reservation.

Default step limit 24, repeated identical read limit 4, user-text limit 10;
all variants use the same main-loop budgets. API config is immutable per plan,
max calls/USD enforced by durable SQLite reservations before transmission.
No network retry after UNKNOWN/PENDING. Actual request/response model, sampling,
usage and finish reason are retained. Configured seed is not claimed effective:
DeepSeek transport does not send seed. Provider alias and missing revision are
explicit; temperature 0 is not a determinism guarantee.

## Splits and experiment freeze

All previously used project cases, raw trajectories and harness diagnostics are
development. New representative tasks are also provisional development until
real review. `test_candidate` tasks are separate author-defined compositions,
entities and sources; they are not run or used to tune this version. They do not
constitute independently sampled gold. Family overlap is reported, not hidden.
Actual DB IDs, source/template/entity groups are checked across splits.
Official tau2 task files and historical trajectories are not redistributed.
Candidate -> frozen_test requires a real review receipt with reviewer, timestamp,
task hash and decision. Freeze binds suite, selected tasks, source hashes,
upstream/policy, prompts, all model configs, variants, repeats, budgets and
sample ordering. Runner rejects changed binding. Used-to-tune frozen tests must
be retired_dev in a new dataset version; replace with newly reviewed tasks.
Public exposure starts when files are published, recorded in release metadata;
public tests never carry a permanent uncontaminated claim.

Two experiment axes: same adapter/prompt/budget across multiple provider models;
same model/config across baseline and controlled system. Separate plans are
required. Paid exploratory baselines use dev tasks only, with repeats; scripted
public-observation probes, real provider calls and historical diagnostics are
reported separately. Training samples are never checkpoint evaluation.
No GPU/long training is part of this release.

## Error and rerun rules

Preserve each raw attempt before scoring. A new output directory is required.
An interrupted paid run cannot automatically resume or repeat unknown requests.
Rerun only whole infrastructure-failed tasks with an explicit new attempt label,
retaining original planned denominator and error evidence; never replace a
business failure or select a better sample. v0.1 runner does not automate reruns.
Scoring is offline and immutable, checks evidence hashes. Submission includes
plan, manifest, all attempts, score files and full error/coverage counts.

## References and version boundary

Read 2026-10-05: [official tau2 submission guide](https://github.com/sierra-research/tau2-bench/blob/main/docs/leaderboard-submission.md)
(live main, content binding in local reference snapshot); [task evaluation code](https://github.com/sierra-research/tau2-bench/tree/58e5e1ace69302e6982d27014569c03e0ffccdd2/src/tau2/evaluator)
(pinned source inspected); [HELM methodology](https://crfm.stanford.edu/2022/11/17/helm.html)
(2022-11-17 article), [HELM code architecture](https://github.com/stanford-crfm/helm/blob/main/docs/code.md)
(live main read 2026-10-05). Adapt scenario/model/metric separation and multi-metric
reporting; do not add HELM as a dependency. Official tau2 standard submissions
require unchanged task/evaluation setup; this extension has its own submission
format and cannot use standard leaderboard claims.
