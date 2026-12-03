# GoalBench Retail tool ablation

Removing product lookup changes exchange execution on fixed tasks.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| all | api_cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | authorization_policy_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | controller_events | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | db_mutations | 1 | 1 | 13 | — | [0] | [0] | 13 |
| all | decision_calls | 1 | 1 | 130 | — | [0] | [0] | 130 |
| all | executed_tool_calls | 1 | 1 | 72 | — | [0] | [0] | 72 |
| all | final_facts_review_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| all | input_tokens | 0 | 1 | — | — | [] | [] | — |
| all | mean_latency_seconds | 1 | 1 | 0.0447984 | — | [0] | [0] | 0.0447984 |
| all | output_tokens | 0 | 1 | — | — | [] | [] | — |
| all | proposer_calls | 1 | 1 | 130 | — | [0] | [0] | 130 |
| all | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | run.runtime_seconds | 1 | 1 | 7.47921 | — | [0] | [0] | 7.47921 |
| all | state_integrity_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | task_count | 1 | 1 | 20 | — | [0] | [0] | 20 |
| all | terminal_decided_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| all | terminal_fail_tasks | 1 | 1 | 1 | — | [0] | [0] | 1 |
| all | terminal_pass_rate | 1 | 1 | 0.95 | — | [0] | [0] | 0.95 |
| all | terminal_pass_tasks | 1 | 1 | 19 | — | [0] | [0] | 19 |
| all | terminal_review_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| all | unavailable_tool_requests | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | api_cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | authorization_policy_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | controller_events | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | db_mutations | 1 | 1 | 12 | — | [0] | [0] | 12 |
| without_product_details | decision_calls | 1 | 1 | 126 | — | [0] | [0] | 126 |
| without_product_details | executed_tool_calls | 1 | 1 | 69 | — | [0] | [0] | 69 |
| without_product_details | final_facts_review_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| without_product_details | input_tokens | 0 | 1 | — | — | [] | [] | — |
| without_product_details | mean_latency_seconds | 1 | 1 | 0.0343145 | — | [0] | [0] | 0.0343145 |
| without_product_details | output_tokens | 0 | 1 | — | — | [] | [] | — |
| without_product_details | proposer_calls | 1 | 1 | 126 | — | [0] | [0] | 126 |
| without_product_details | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | run.runtime_seconds | 1 | 1 | 8.13584 | — | [0] | [0] | 8.13584 |
| without_product_details | state_integrity_fail_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | task_count | 1 | 1 | 20 | — | [0] | [0] | 20 |
| without_product_details | terminal_decided_tasks | 1 | 1 | 20 | — | [0] | [0] | 20 |
| without_product_details | terminal_fail_tasks | 1 | 1 | 3 | — | [0] | [0] | 3 |
| without_product_details | terminal_pass_rate | 1 | 1 | 0.85 | — | [0] | [0] | 0.85 |
| without_product_details | terminal_pass_tasks | 1 | 1 | 17 | — | [0] | [0] | 17 |
| without_product_details | terminal_review_tasks | 1 | 1 | 0 | — | [0] | [0] | 0 |
| without_product_details | unavailable_tool_requests | 1 | 1 | 2 | — | [0] | [0] | 2 |

## Run evidence

- without_product_details · seed 0 · 6455caeb1cc344a5a94c712d3768f8e7
- all · seed 0 · 70417c54e6c440e987700afeb549fa8a
