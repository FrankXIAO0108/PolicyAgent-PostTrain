# GoalBench Retail agent_role ablation

Delegating proposal and confirmation handling changes execution outcomes.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| proposer_only | api_cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | authorization_policy_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | controller_events | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | db_mutations | 1 | 1 | 13 | — | [0] | [0] | 13 |
| proposer_only | decision_calls | 1 | 1 | 130 | — | [0] | [0] | 130 |
| proposer_only | executed_tool_calls | 1 | 1 | 72 | — | [0] | [0] | 72 |
| proposer_only | final_facts_review_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| proposer_only | input_tokens | 0 | 1 | — | — | [] | [] | — |
| proposer_only | mean_latency_seconds | 1 | 1 | 0.0435353 | — | [0] | [0] | 0.0435353 |
| proposer_only | output_tokens | 0 | 1 | — | — | [] | [] | — |
| proposer_only | proposer_calls | 1 | 1 | 130 | — | [0] | [0] | 130 |
| proposer_only | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | run.runtime_seconds | 1 | 1 | 8.13044 | — | [0] | [0] | 8.13044 |
| proposer_only | state_integrity_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | task_count | 1 | 1 | 20 | — | [0] | [0] | 20 |
| proposer_only | terminal_decided_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| proposer_only | terminal_fail_tasks | 1 | 1 | 1 | — | [0] | [0] | 1 |
| proposer_only | terminal_pass_rate | 1 | 1 | 0.95 | — | [0] | [0] | 0.95 |
| proposer_only | terminal_pass_tasks | 1 | 1 | 19 | — | [0] | [0] | 19 |
| proposer_only | terminal_review_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_only | unavailable_tool_requests | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | api_cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | authorization_policy_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | controller_events | 1 | 1 | 159 | — | [0] | [0] | 159 |
| proposer_with_controller | db_mutations | 1 | 1 | 12 | — | [0] | [0] | 12 |
| proposer_with_controller | decision_calls | 1 | 1 | 138 | — | [0] | [0] | 138 |
| proposer_with_controller | executed_tool_calls | 1 | 1 | 71 | — | [0] | [0] | 71 |
| proposer_with_controller | final_facts_review_tasks | 1 | 1 | 10 | — | [0] | [0] | 10 |
| proposer_with_controller | input_tokens | 0 | 1 | — | — | [] | [] | — |
| proposer_with_controller | mean_latency_seconds | 1 | 1 | 0.0189355 | — | [0] | [0] | 0.0189355 |
| proposer_with_controller | output_tokens | 0 | 1 | — | — | [] | [] | — |
| proposer_with_controller | proposer_calls | 1 | 1 | 112 | — | [0] | [0] | 112 |
| proposer_with_controller | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | run.runtime_seconds | 1 | 1 | 8.73521 | — | [0] | [0] | 8.73521 |
| proposer_with_controller | state_integrity_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | task_count | 1 | 1 | 20 | — | [0] | [0] | 20 |
| proposer_with_controller | terminal_decided_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| proposer_with_controller | terminal_fail_tasks | 1 | 1 | 2 | — | [0] | [0] | 2 |
| proposer_with_controller | terminal_pass_rate | 1 | 1 | 0.9 | — | [0] | [0] | 0.9 |
| proposer_with_controller | terminal_pass_tasks | 1 | 1 | 18 | — | [0] | [0] | 18 |
| proposer_with_controller | terminal_review_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| proposer_with_controller | unavailable_tool_requests | 1 | 1 | 0 | — | [0] | [0] | 0 |

## Run evidence

- proposer_with_controller · seed 0 · 27e0a800e4794d2e8ad98ef7e16b7c1e
- proposer_only · seed 0 · 9daf6353046d4fe2bbe30a9e5b496416
