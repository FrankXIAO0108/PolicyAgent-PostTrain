# Reproduction report — 2026-10-05

Verified from an independent exported copy, with a **new virtual environment**
and a separate local clone of the pinned tau2 source. Public dependencies were
actually installed at the recorded versions, rather than inherited from the
parent virtual environment. The local upstream clone avoids upgrading or
mutating the original checkout.

- Package installation: PASS; dependency conflict check: PASS; Ruff: PASS.
- Focused tests: 36 passed, 2 subtests passed. Reuse regression: 67 passed.
- README-style unpaid run: 12 episodes, 12 terminal PASS, 12 raw replay checks PASS.
- Final model/evaluator code is byte-identical to that tested exported copy.
- No private project modules, checkpoints, historical account data or paid calls.

Machine receipt and original log hashes: `evidence/reproduction.json`.
Raw independent reproduction: `evidence/clean-run`, `evidence/clean-replay.json`.
Complete release smoke and real-provider evidence are separate in `EXPERIMENTS.md`.

GitHub Actions workflow is supplied but has not run online. No repository,
Release or independent human gold has been published. Windows/Python 3.12 is
verified locally; Linux CI/cross-platform binary dependency resolution remains
unverified. The source checkout/data requirement in README is intentional.

Protocol-v2 paid run source is included in `evidence/protocol-v2-source`;
external v1.2 re-scores have separate evaluator source hashes. The initial
pre-repair API interaction is retained as protocol diagnostic evidence and
excluded from corrected model/system results. Its exact pre-repair source is
not the runnable release; original hash bindings remain in its frozen plan.
