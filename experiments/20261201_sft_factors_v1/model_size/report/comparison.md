# CPU counter SFT model_size

Increasing hidden width changes held-out execution at a fixed token budget.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| baseline_width | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline_width | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline_width | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| baseline_width | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| baseline_width | after.latency_seconds | 2 | 2 | 0.0025187 | 0.000612466 | [7, 11] | [7, 11] | 0.0025187 |
| baseline_width | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| baseline_width | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| baseline_width | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| baseline_width | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| baseline_width | after.target_nll | 2 | 2 | 1.12694 | 0.0679572 | [7, 11] | [7, 11] | 1.12694 |
| baseline_width | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| baseline_width | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| baseline_width | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| baseline_width | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| baseline_width | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline_width | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| baseline_width | after.up_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline_width | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| baseline_width | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| baseline_width | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline_width | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| baseline_width | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| baseline_width | before.latency_seconds | 2 | 2 | 0.00405688 | 0.000994328 | [7, 11] | [7, 11] | 0.00405688 |
| baseline_width | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| baseline_width | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| baseline_width | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.target_nll | 2 | 2 | 5.53007 | 0.00859674 | [7, 11] | [7, 11] | 5.53007 |
| baseline_width | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| baseline_width | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| baseline_width | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| baseline_width | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| baseline_width | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| baseline_width | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| baseline_width | checkpoint_weight_bytes | 2 | 2 | 91976 | 0 | [7, 11] | [7, 11] | 91976 |
| baseline_width | fit_cpu_seconds | 2 | 2 | 0.09375 | 0.0220971 | [7, 11] | [7, 11] | 0.09375 |
| baseline_width | incorrect_training_labels | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | optimizer_steps | 2 | 2 | 32 | 0 | [7, 11] | [7, 11] | 32 |
| baseline_width | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline_width | run.runtime_seconds | 2 | 2 | 0.329148 | 0.0561147 | [7, 11] | [7, 11] | 0.329148 |
| baseline_width | sequence_tokens | 2 | 2 | 3840 | 0 | [7, 11] | [7, 11] | 3840 |
| baseline_width | supervised_tokens | 2 | 2 | 896 | 0 | [7, 11] | [7, 11] | 896 |
| baseline_width | trainable_parameters | 2 | 2 | 22624 | 0 | [7, 11] | [7, 11] | 22624 |
| larger_width | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.down_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| larger_width | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| larger_width | after.latency_seconds | 2 | 2 | 0.00277159 | 0.000624299 | [7, 11] | [7, 11] | 0.00277159 |
| larger_width | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| larger_width | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| larger_width | after.state_consistency | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.step_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.target_nll | 2 | 2 | 0.188219 | 0.00227364 | [7, 11] | [7, 11] | 0.188219 |
| larger_width | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| larger_width | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| larger_width | after.task_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| larger_width | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| larger_width | after.up_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| larger_width | before.argument_validity | 0 | 2 | — | — | [] | [] | — |
| larger_width | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| larger_width | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| larger_width | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| larger_width | before.latency_seconds | 2 | 2 | 0.0023835 | 9.88182e-06 | [7, 11] | [7, 11] | 0.0023835 |
| larger_width | before.output_tokens | 2 | 2 | 96 | 0 | [7, 11] | [7, 11] | 96 |
| larger_width | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| larger_width | before.state_consistency | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.step_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.target_nll | 2 | 2 | 5.46371 | 0.0148937 | [7, 11] | [7, 11] | 5.46371 |
| larger_width | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| larger_width | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| larger_width | before.task_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.token_consumption | 2 | 2 | 372 | 0 | [7, 11] | [7, 11] | 372 |
| larger_width | before.tool_selection_accuracy | 0 | 2 | — | — | [] | [] | — |
| larger_width | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| larger_width | before.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| larger_width | checkpoint_weight_bytes | 2 | 2 | 280792 | 0 | [7, 11] | [7, 11] | 280792 |
| larger_width | fit_cpu_seconds | 2 | 2 | 0.117188 | 0.0331456 | [7, 11] | [7, 11] | 0.117188 |
| larger_width | incorrect_training_labels | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | optimizer_steps | 2 | 2 | 32 | 0 | [7, 11] | [7, 11] | 32 |
| larger_width | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| larger_width | run.runtime_seconds | 2 | 2 | 0.309109 | 0.0733128 | [7, 11] | [7, 11] | 0.309109 |
| larger_width | sequence_tokens | 2 | 2 | 3840 | 0 | [7, 11] | [7, 11] | 3840 |
| larger_width | supervised_tokens | 2 | 2 | 896 | 0 | [7, 11] | [7, 11] | 896 |
| larger_width | trainable_parameters | 2 | 2 | 69824 | 0 | [7, 11] | [7, 11] | 69824 |

## Run evidence

- larger_width · seed 7 · 52c9649bddfe401091cb6376646c1d14
- baseline_width · seed 7 · 7fbd9a4d176c4b44a3ec09c286a0318e
- baseline_width · seed 11 · a9673999557e4a75bc7d9de65ceb00c1
- larger_width · seed 11 · f6ff3d41b6fd4e0a9e891653c957860b
