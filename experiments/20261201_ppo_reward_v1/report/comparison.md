# Counter PPO training reward

Adding execution feedback changes the training signal on valid wrong-direction actions.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| terminal | after.argument_validity | 1 | 2 | 1 | — | [11] | [11] | 1 |
| terminal | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| terminal | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| terminal | after.latency_seconds | 2 | 2 | 0.00210426 | 0.000143348 | [7, 11] | [7, 11] | 0.00210426 |
| terminal | after.output_tokens | 2 | 2 | 90 | 8.48528 | [7, 11] | [7, 11] | 90 |
| terminal | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| terminal | after.state_consistency | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| terminal | after.step_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| terminal | after.target_nll | 2 | 2 | 1.36079 | 0.0943375 | [7, 11] | [7, 11] | 1.36079 |
| terminal | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| terminal | after.task_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| terminal | after.token_consumption | 2 | 2 | 366 | 8.48528 | [7, 11] | [7, 11] | 366 |
| terminal | after.tool_selection_accuracy | 1 | 2 | 1 | — | [11] | [11] | 1 |
| terminal | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| terminal | after.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| terminal | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| terminal | before.latency_seconds | 2 | 2 | 0.0023775 | 7.58726e-05 | [7, 11] | [7, 11] | 0.0023775 |
| terminal | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| terminal | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal | before.target_nll | 2 | 2 | 1.24864 | 0.0505192 | [7, 11] | [7, 11] | 1.24864 |
| terminal | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| terminal | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| terminal | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| terminal | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| terminal | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal | fresh_generated_tokens | 2 | 2 | 339.5 | 10.6066 | [7, 11] | [7, 11] | 339.5 |
| terminal | fresh_rollouts | 2 | 2 | 48 | 0 | [7, 11] | [7, 11] | 48 |
| terminal | optimizer_response_token_exposures | 2 | 2 | 679 | 21.2132 | [7, 11] | [7, 11] | 679 |
| terminal | optimizer_steps | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal | preference_pairs | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal | run.estimated_compute_cost_usd | 0 | 2 | — | — | [] | [] | — |
| terminal | run.process_cpu_seconds | 2 | 2 | 2.80469 | 3.25932 | [7, 11] | [7, 11] | 2.80469 |
| terminal | run.runtime_seconds | 2 | 2 | 3.57251 | 4.23468 | [7, 11] | [7, 11] | 3.57251 |
| terminal | run.tree_rss_sampled_peak_bytes | 2 | 2 | 451225600 | 43444.6 | [7, 11] | [7, 11] | 451225600 |
| terminal_and_execution | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [11] | 1 |
| terminal_and_execution | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal_and_execution | after.down_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal_and_execution | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal_and_execution | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal_and_execution | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| terminal_and_execution | after.latency_seconds | 2 | 2 | 0.00215089 | 0.000139777 | [7, 11] | [7, 11] | 0.00215089 |
| terminal_and_execution | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal_and_execution | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| terminal_and_execution | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | after.target_nll | 2 | 2 | 1.39315 | 0.170312 | [7, 11] | [7, 11] | 1.39315 |
| terminal_and_execution | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal_and_execution | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| terminal_and_execution | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| terminal_and_execution | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [11] | 1 |
| terminal_and_execution | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| terminal_and_execution | after.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal_and_execution | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal_and_execution | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal_and_execution | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal_and_execution | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal_and_execution | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal_and_execution | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| terminal_and_execution | before.latency_seconds | 2 | 2 | 0.0022804 | 0.000197642 | [7, 11] | [7, 11] | 0.0022804 |
| terminal_and_execution | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal_and_execution | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| terminal_and_execution | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | before.target_nll | 2 | 2 | 1.24864 | 0.0505192 | [7, 11] | [7, 11] | 1.24864 |
| terminal_and_execution | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| terminal_and_execution | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| terminal_and_execution | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| terminal_and_execution | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| terminal_and_execution | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| terminal_and_execution | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| terminal_and_execution | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal_and_execution | fresh_generated_tokens | 2 | 2 | 338.5 | 4.94975 | [7, 11] | [7, 11] | 338.5 |
| terminal_and_execution | fresh_rollouts | 2 | 2 | 48 | 0 | [7, 11] | [7, 11] | 48 |
| terminal_and_execution | optimizer_response_token_exposures | 2 | 2 | 677 | 9.89949 | [7, 11] | [7, 11] | 677 |
| terminal_and_execution | optimizer_steps | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| terminal_and_execution | preference_pairs | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal_and_execution | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| terminal_and_execution | run.estimated_compute_cost_usd | 0 | 2 | — | — | [] | [] | — |
| terminal_and_execution | run.process_cpu_seconds | 2 | 2 | 0.570312 | 0.0110485 | [7, 11] | [7, 11] | 0.570312 |
| terminal_and_execution | run.runtime_seconds | 2 | 2 | 0.644581 | 0.0374988 | [7, 11] | [7, 11] | 0.644581 |
| terminal_and_execution | run.tree_rss_sampled_peak_bytes | 2 | 2 | 451264512 | 695114 | [7, 11] | [7, 11] | 451264512 |

## Run evidence

- terminal · seed 11 · 3e0b1ad4f76941ccbe1c14b02ceea9d7
- terminal · seed 7 · 63156790e4314158850dfd45e03e0c71
- terminal_and_execution · seed 7 · 783cd02a5d6948f9a40a7255a27a6320
- terminal_and_execution · seed 11 · b210a0b1f4564775afbae8f47ce873d6
