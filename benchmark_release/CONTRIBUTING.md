# Contributing

Define a capability/business constraint first. Add an executable synthetic task
with legal alternative endings, temporal assertions and a provenance/split group.
Do not use a reference action as an exact full-trajectory grading template.
Add positive alternative paths and adversarial evaluator fixtures before running
systems. Validate whole-DB integrity, latest intent, every earlier violation,
information boundaries and missing/ERROR denominators.

Keep raw attempts immutable. Freeze sources/spec/config/tasks before comparison.
No task removal after observing a model failure; mark any test used for tuning
retired_dev in the next version. Run tests and an unpaid smoke first. Proposed
fixtures require human review; a generated review packet is not approval. Real
review receipts must contain reviewer, timestamp, task hash and decision for the
final promoted row. Never let a program fill in a reviewer identity or decision.

Adapters depend on the public interface; evaluators must not import adapter
validators. To refresh the project runtime snapshot, use the explicit allowlist
in `tools/snapshot_runtime.py` from the parent project; no training code/data is
copied. Standalone users need only the checked-in snapshot, not the parent repo.
Changes need new runtime origin hashes and new plans; preserve prior runs.

Paid models require explicit bounded configuration and durable ledger. GPU and
long training are outside this package. Do not commit keys, personal records or
weights. Publish only after license/asset/provenance review.
