# Publication review checklist and proposed Release

0.2 modular preview is prepared separately. Suggested tag `v0.2.0-preview`;
verify `MODULAR_REPORT.md` and the new archive inventory/scan. The original 0.1
archive remains immutable. New workspace examples are synthetic development,
not independent gold. Publication still requires the owner's confirmation.

Suggested tag: `v0.1.0-preview`. Suggested title: **GoalBench Retail engineering
preview: goal tracking and execution reliability**. Scope: extension benchmark,
not official tau2. Link README/spec/dataset card and actual reproduction report.

Before remote creation/push/release, the owner must confirm repository name and
visibility, MIT coverage for the selected owner code/synthetic fixtures, and
publication of the synthetic demo trajectories. The parent project has no root
LICENSE, so this is a concrete ownership/license decision, not a claim that all
existing assets are reusable. Nothing is pushed by the local exporter.

Review exported `FILELIST.json`, `LEAKAGE_SCAN.json`, `RUNTIME_ORIGINS.json`,
`REPRODUCTION.md`, `RESULTS.md`, and `licenses/`. No private weights/data or
parent output directories are in the allowlist. Generated demo evidence is
separate from real historical trajectories. Public exposure timestamp remains
null until publication; then record timestamp, archive hash, tag/commit and any
known model/task exposure. Actual human task review is still pending, therefore
the release must remain a provisional preview and test candidates inactive.

Proposed Release body: Implements synthetic multi-turn Retail extension tasks,
deterministic customer amendments and faults, external per-metric scoring,
independent tool/state replay, frozen manifests and bounded API experiments.
Includes unpaid reproduction and clearly labelled real-provider development
evidence where available. All semantic labels remain provisional; no model
improvement, production readiness or official tau2 score is claimed.
