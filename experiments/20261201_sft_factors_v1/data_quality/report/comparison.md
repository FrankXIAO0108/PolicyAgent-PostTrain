# CPU counter SFT data_quality

Injecting signed-action target errors changes held-out instruction following.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| clean | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| clean | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| clean | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| clean | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| clean | after.latency_seconds | 2 | 2 | 0.00335066 | 4.6834e-05 | [7, 11] | [7, 11] | 0.00335066 |
| clean | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| clean | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| clean | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| clean | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| clean | after.target_nll | 2 | 2 | 1.12694 | 0.0679572 | [7, 11] | [7, 11] | 1.12694 |
| clean | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| clean | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| clean | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| clean | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| clean | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| clean | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| clean | after.up_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| clean | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| clean | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| clean | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| clean | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| clean | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| clean | before.latency_seconds | 2 | 2 | 0.00396289 | 0.000680384 | [7, 11] | [7, 11] | 0.00396289 |
| clean | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| clean | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| clean | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.target_nll | 2 | 2 | 5.53007 | 0.00859674 | [7, 11] | [7, 11] | 5.53007 |
| clean | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| clean | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| clean | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| clean | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| clean | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| clean | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| clean | checkpoint_weight_bytes | 2 | 2 | 91976 | 0 | [7, 11] | [7, 11] | 91976 |
| clean | fit_cpu_seconds | 2 | 2 | 0.109375 | 0 | [7, 11] | [7, 11] | 0.109375 |
| clean | incorrect_training_labels | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | optimizer_steps | 2 | 2 | 32 | 0 | [7, 11] | [7, 11] | 32 |
| clean | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| clean | run.runtime_seconds | 2 | 2 | 4.41381 | 5.71486 | [7, 11] | [7, 11] | 4.41381 |
| clean | sequence_tokens | 2 | 2 | 3840 | 0 | [7, 11] | [7, 11] | 3840 |
| clean | supervised_tokens | 2 | 2 | 896 | 0 | [7, 11] | [7, 11] | 896 |
| clean | trainable_parameters | 2 | 2 | 22624 | 0 | [7, 11] | [7, 11] | 22624 |
| flipped | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| flipped | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| flipped | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| flipped | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| flipped | after.latency_seconds | 2 | 2 | 0.00345609 | 3.30808e-05 | [7, 11] | [7, 11] | 0.00345609 |
| flipped | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| flipped | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| flipped | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| flipped | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| flipped | after.target_nll | 2 | 2 | 1.11786 | 0.0720875 | [7, 11] | [7, 11] | 1.11786 |
| flipped | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| flipped | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| flipped | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| flipped | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| flipped | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| flipped | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| flipped | after.up_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| flipped | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| flipped | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| flipped | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| flipped | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| flipped | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| flipped | before.latency_seconds | 2 | 2 | 0.00423756 | 5.90552e-05 | [7, 11] | [7, 11] | 0.00423756 |
| flipped | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| flipped | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| flipped | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.target_nll | 2 | 2 | 5.53007 | 0.00859674 | [7, 11] | [7, 11] | 5.53007 |
| flipped | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| flipped | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| flipped | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| flipped | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| flipped | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| flipped | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| flipped | checkpoint_weight_bytes | 2 | 2 | 91976 | 0 | [7, 11] | [7, 11] | 91976 |
| flipped | fit_cpu_seconds | 2 | 2 | 0.117188 | 0.0110485 | [7, 11] | [7, 11] | 0.117188 |
| flipped | incorrect_training_labels | 2 | 2 | 4 | 0 | [7, 11] | [7, 11] | 4 |
| flipped | optimizer_steps | 2 | 2 | 32 | 0 | [7, 11] | [7, 11] | 32 |
| flipped | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| flipped | run.runtime_seconds | 2 | 2 | 0.37934 | 0.0171903 | [7, 11] | [7, 11] | 0.37934 |
| flipped | sequence_tokens | 2 | 2 | 3840 | 0 | [7, 11] | [7, 11] | 3840 |
| flipped | supervised_tokens | 2 | 2 | 896 | 0 | [7, 11] | [7, 11] | 896 |
| flipped | trainable_parameters | 2 | 2 | 22624 | 0 | [7, 11] | [7, 11] | 22624 |

## Run evidence

- clean · seed 11 · 4b45ca59d24a44e78ab8ab5cbf90ff23
- clean · seed 7 · 5a28393b79514119918127f1a4f894e1
- flipped · seed 7 · 77e138e52c634d04b48f8b2312783972
- flipped · seed 11 · b79bf0f903bd481aad86f42b9a731636
