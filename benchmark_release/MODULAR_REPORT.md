# Modular 0.2 implementation and verification

Date: 2026-10-06. Provisional engineering preview.

Core: domain-neutral events, budgets, faults, evidence, freezing and reporting. Plugins: pinned Retail plus simulated document workspace. Adapters: public rule, AftersalesAgent bridge, ordinary function adapter and separately registered batch-read example. No kernel/validator/scorer modification is needed to add the external example.

Actual tests: **64 passed, 10 subtests passed**; Ruff PASS. **116 scripted episodes**, **116 independent environment replays PASS**. **30 original 0.1 source/task/spec/archive hashes unchanged**. New paid calls: **0**.

| Domain | Agent | Unique tasks | Samples | Terminal PASS | Terminal FAIL | ERROR |
|---|---|---:|---:|---:|---:|---:|
| retail | retail-controller | 20 | 40 | 36 | 4 | 0 |
| retail | retail-rule | 20 | 40 | 38 | 2 | 0 |
| workspace | workspace-batch | 9 | 18 | 18 | 0 | 0 |
| workspace | workspace-rule | 9 | 18 | 18 | 0 | 0 |

Counts are engineering probes, not learned-model outcomes or independent new task samples. Retail still includes all 20 dev cases and its controller capability failures; 4 candidate tests stay inactive. Workspace adds 9 synthetic dev workflows. No population/model-improvement claim. Reports remain domain-separated with no overall reward.

## Concrete extension proofs

Workspace accepts read batches and unconfirmed draft edits but requires fresh publishing consent. Typed evidence can accompany normal text, with no mandatory Retail-shaped JSON. Tests cover missing consent with correct state, channel changes, cancellation, conditional consent, private publication, early false claims, unknown retry, unexpected entities, failed evaluators and missing-check denominators. Hidden payload/state/future events are absent from adapter observations; executable tools are not supplied to agents.

## Compatibility and limits

The new Retail controller is the AftersalesAgent bridge, not the full old Session with prechecks/readbacks. Different adapter identity is explicit; do not attribute old/new differences to model learning. Workspace is a simulation. Free-text semantics outside bounded checks remain REVIEW. In-process trusted registration is not OS isolation. Other SDK/framework integrations require adapters; they are not already verified. No new real-model run, human gold or GitHub publication.

Raw evidence: `evidence/modular-0.2-delivery/run`; replay: `evidence/modular-0.2-delivery/replay.json`; reviewer decisions remain blank in `review-packet.json`. Intermediate protocol/code runs remain in local output and are not pooled with this release run.

## Independent source-distribution reproduction

Fresh Python 3.12.10 virtual environment, with no tau2, OpenAI SDK or Pydantic installed. From the exported copy: 26 modular tests passed, 2 Retail integration tests explicitly skipped; 36 workspace script episodes and 36 replays passed. Tested core/plugin code is identical to delivery source. No paid calls or private modules. Receipt: `evidence/modular-0.2-delivery/isolated-reproduction.json`. This verifies source-CLI independence, not a binary wheel or unimplemented external SDK integration.
