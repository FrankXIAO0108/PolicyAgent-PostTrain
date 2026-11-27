# Dataset card — GoalBench tasks v1

0.2 adds a common envelope in `modular_data/tasks.v2.json`: the original 24
Retail rows are lossless projections, plus 9 author-defined simulated document
workflows. Retail identities and development/candidate status are preserved;
the conversion does not create unseen data. Workspace rows are all provisional
development, with synthetic documents/channels only. See `MODULAR_SPECIFICATION.md`.
The remainder of this card describes the retained v1 Retail corpus.

Author-defined synthetic English Retail scenarios, created 2026-10-05. No real
customer account, email, order, payment card or purchase data. `.test` identities
and simulation addresses are demonstrations. No official tau2 task dataset is
included. Entities follow upstream RetailDB schemas and tools execute upstream.

20 development tasks and 4 test candidates. Families and exact counts are
machine-validated in `validation.json`. Scenarios differ by event semantics,
authorization timing, status/availability, fault phase and legitimate ending,
not only by entity names. They still share a narrow shirt/order domain; this is
not a broad commerce benchmark. All tasks are PROVISIONAL. Human author review,
independent gold and evaluator precision/recall/F1 are **not established**.

Historic PolicyAgent cases influenced capability choice and are development
exposure. All new dev cases remain development, including any that resemble the
previous retention/revision/null-read probes. Candidate compositions use distinct
source/template/entity groups and actual DB IDs. Families overlap by design;
this split does not establish family-held-out generalization. Semantic similarity
still requires real review and must not be reduced to hash deduplication.

Release status: unpublished; public exposure timestamp null. The reviewed test
set is not yet activated. Once used for tuning a rule, test cases must change to
retired_dev in a new dataset version with replacements, never rewritten in place.
This package's candidate test set is inspectable and may be contaminated by public
release; reproducibility is the claim, permanent secrecy is not.

Each row records executable DB, public opening, known/missing information,
hidden goal, state-triggered messages, faults, legal endings, required actions,
forbidden effects, temporal constraints, expected state, source/family/entities,
version and split. The hidden task file is available to the evaluator/user only.
It is never a proposer argument. No SFT/GRPO data release is authorized here.

Suggested use: engineering diagnostics and reviewed research comparisons after
review gates. No production readiness, official leaderboard, privacy risk rate
or general model ranking follows from this small synthetic set.
