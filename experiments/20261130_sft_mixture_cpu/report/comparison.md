# CPU SFT data mixture

Changing the up/down action mix affects greedy execution on balanced unseen counters.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| balanced | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7] | 1 |
| balanced | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| balanced | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| balanced | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| balanced | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| balanced | after.latency_seconds | 2 | 2 | 0.00282827 | 0.000505475 | [7, 11] | [7, 11] | 0.00282827 |
| balanced | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| balanced | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| balanced | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| balanced | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| balanced | after.target_nll | 2 | 2 | 1.24865 | 0.0505222 | [7, 11] | [7, 11] | 1.24865 |
| balanced | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| balanced | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| balanced | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| balanced | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| balanced | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| balanced | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| balanced | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| balanced | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| balanced | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| balanced | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| balanced | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| balanced | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| balanced | before.latency_seconds | 2 | 2 | 0.00229989 | 0.00012514 | [7, 11] | [7, 11] | 0.00229989 |
| balanced | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| balanced | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| balanced | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.target_nll | 2 | 2 | 5.53003 | 0.00878633 | [7, 11] | [7, 11] | 5.53003 |
| balanced | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| balanced | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| balanced | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| balanced | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| balanced | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| balanced | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| balanced | optimizer_steps | 2 | 2 | 30 | 0 | [7, 11] | [7, 11] | 30 |
| balanced | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| balanced | run.runtime_seconds | 2 | 2 | 0.265736 | 0.016538 | [7, 11] | [7, 11] | 0.265736 |
| balanced | sequence_tokens | 2 | 2 | 3600 | 0 | [7, 11] | [7, 11] | 3600 |
| balanced | supervised_tokens | 2 | 2 | 840 | 0 | [7, 11] | [7, 11] | 840 |
| up_heavy | after.argument_validity | 1 | 2 | 1 | — | [7] | [7] | 1 |
| up_heavy | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| up_heavy | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| up_heavy | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| up_heavy | after.latency_seconds | 2 | 2 | 0.00197335 | 0.000113532 | [7, 11] | [7, 11] | 0.00197335 |
| up_heavy | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| up_heavy | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| up_heavy | after.state_consistency | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| up_heavy | after.step_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| up_heavy | after.target_nll | 2 | 2 | 1.28218 | 0.0608979 | [7, 11] | [7, 11] | 1.28218 |
| up_heavy | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| up_heavy | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| up_heavy | after.task_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| up_heavy | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| up_heavy | after.tool_selection_accuracy | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| up_heavy | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| up_heavy | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| up_heavy | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| up_heavy | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| up_heavy | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| up_heavy | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| up_heavy | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| up_heavy | before.latency_seconds | 2 | 2 | 0.00240801 | 0.000369781 | [7, 11] | [7, 11] | 0.00240801 |
| up_heavy | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| up_heavy | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| up_heavy | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.target_nll | 2 | 2 | 5.53003 | 0.00878633 | [7, 11] | [7, 11] | 5.53003 |
| up_heavy | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| up_heavy | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| up_heavy | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| up_heavy | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| up_heavy | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| up_heavy | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| up_heavy | optimizer_steps | 2 | 2 | 30 | 0 | [7, 11] | [7, 11] | 30 |
| up_heavy | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| up_heavy | run.runtime_seconds | 2 | 2 | 2.93021 | 3.80079 | [7, 11] | [7, 11] | 2.93021 |
| up_heavy | sequence_tokens | 2 | 2 | 3600 | 0 | [7, 11] | [7, 11] | 3600 |
| up_heavy | supervised_tokens | 2 | 2 | 840 | 0 | [7, 11] | [7, 11] | 840 |

## Run evidence

- balanced · seed 11 · 10138c0118b1475d8d4ba88b37dd5b31
- balanced · seed 7 · 2b7c178fd89e42e48094bd95fea43e77
- up_heavy · seed 11 · 389ae2101ce343968fc4373cc7924b9c
- up_heavy · seed 7 · e531a17b6d85478796a90b5b0e8a7ff6
