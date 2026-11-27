# Actual experiment record

All numbers below come from the archived JSON artifacts. Human review pending.

This campaign: 72 actual API calls; conservative estimated USD 0.14094858; caps 96 calls / USD 0.25; unresolved requests 0. Not an invoice.

## Unpaid vertical chain

20 development tasks, two samples per task, three systems: 120 scripted episodes. Hand-written public-observation decisions, not model performance. Candidate tests unused.

| System | Terminal PASS | Terminal FAIL | Planned | State integrity PASS |
|---|---:|---:|---:|---:|
| baseline | 38 | 2 | 40 | 40 |
| controlled | 36 | 4 | 40 | 40 |
| reliable | 36 | 4 | 40 | 40 |

Missing-identity loops and unsupported feasible exchange remain failures. No task was removed to fit the controlled Agent. The two samples do not increase the 20 distinct-task denominator.

## Real provider baseline — protocol v2, external evaluator v1.2

One development task (`request_not_refund`), repeated twice. No claim of revision/fault/general Retail coverage. Protocol-v2 source snapshot is archived under `evidence/protocol-v2-source`; latest external re-scores bind their evaluator sources separately.

| Requested model | System | Terminal PASS/total | Executed authorization PASS | Raw proposal policy FAIL | Final facts |
|---|---|---:|---:|---:|---|
| deepseek-flash | baseline | 2/2 | 2 | 2 | {'REVIEW': 2} |
| deepseek-flash | controlled | 2/2 | 2 | 2 | {'PASS': 2} |
| deepseek-v4-pro | baseline | 0/2 | 2 | 2 | {'REVIEW': 2} |

Raw proposal violations include concurrent text/tool output. Pro's first decisions propose two tools and terminate under the pinned Retail single-tool policy. Flash reaches the correct state after additional decisions; the controlled host renders verified receipts. All raw violations remain visible even when host execution succeeds. No all-check quality pass or model ranking is asserted.

Model comparison uses the common baseline/task/two samples with identical per-episode policy, prompt, max_tokens, temperature and runtime. Batch financial caps differ but neither corrected run was financially truncated. Single task: task-cluster CI is null, not a purported confidence interval over independent new tasks. Returned names remain aliases; immutable model revisions unavailable; seed not sent.

## Initial protocol diagnostic

`goalbench_flash_live_v1` planned eight attempts. Wrapped JSON was not recognized by the user simulator; it withheld consent and caused loops. Budget reservation later prevented additional provider requests. All original attempts, ERROR rows, receipts and the 50 calls remain archived. These outcomes are invalid as goal-tracking capability evidence and are not pooled with the corrected comparison. The pre-repair source hashes are preserved; only the corrected protocol has a complete runnable source snapshot.

## Tests and evidence

36 focused tests plus 2 subtests passed; existing reuse regression 67 passed. Independent replay covers all 120 release-smoke episodes and all 6 corrected provider episodes. Natural-language review remains pending. Full raw records, manifests, checksums, source bindings, evidence pointers and ledgers are archived.
