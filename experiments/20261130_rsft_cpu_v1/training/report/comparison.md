# Execution-filtered rejection sampling on a CPU counter student

Fine-tuning on verified student samples changes greedy execution on fresh counter tasks.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| execution_rsft | actual_supervised_tokens | 2 | 2 | 126 | 0 | [7, 11] | [7, 11] | 126 |
| execution_rsft | actual_training_tokens | 2 | 2 | 540 | 0 | [7, 11] | [7, 11] | 540 |
| execution_rsft | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| execution_rsft | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| execution_rsft | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| execution_rsft | after.latency_seconds | 2 | 2 | 0.00192438 | 0.000118381 | [7, 11] | [7, 11] | 0.00192438 |
| execution_rsft | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| execution_rsft | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| execution_rsft | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | after.target_nll | 2 | 2 | 1.13329 | 0.0563093 | [7, 11] | [7, 11] | 1.13329 |
| execution_rsft | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| execution_rsft | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| execution_rsft | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| execution_rsft | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| execution_rsft | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| execution_rsft | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| execution_rsft | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| execution_rsft | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| execution_rsft | before.latency_seconds | 2 | 2 | 0.00202974 | 4.78181e-05 | [7, 11] | [7, 11] | 0.00202974 |
| execution_rsft | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| execution_rsft | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| execution_rsft | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | before.target_nll | 2 | 2 | 1.24864 | 0.0505446 | [7, 11] | [7, 11] | 1.24864 |
| execution_rsft | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| execution_rsft | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| execution_rsft | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| execution_rsft | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| execution_rsft | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| execution_rsft | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| execution_rsft | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| execution_rsft | eligible_unique | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| execution_rsft | optimizer_steps | 2 | 2 | 9 | 0 | [7, 11] | [7, 11] | 9 |
| execution_rsft | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| execution_rsft | run.runtime_seconds | 2 | 2 | 0.173979 | 0.006874 | [7, 11] | [7, 11] | 0.173979 |
| execution_rsft | selected_examples | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| execution_rsft | updates_applied | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | actual_supervised_tokens | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | actual_training_tokens | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| frozen_student | after.latency_seconds | 2 | 2 | 0.00213749 | 0.00019634 | [7, 11] | [7, 11] | 0.00213749 |
| frozen_student | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.target_nll | 2 | 2 | 1.24864 | 0.0505446 | [7, 11] | [7, 11] | 1.24864 |
| frozen_student | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| frozen_student | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| frozen_student | before.latency_seconds | 2 | 2 | 0.00231166 | 0.000117981 | [7, 11] | [7, 11] | 0.00231166 |
| frozen_student | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.target_nll | 2 | 2 | 1.24864 | 0.0505446 | [7, 11] | [7, 11] | 1.24864 |
| frozen_student | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| frozen_student | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | eligible_unique | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | optimizer_steps | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | run.runtime_seconds | 2 | 2 | 0.166524 | 0.0384288 | [7, 11] | [7, 11] | 0.166524 |
| frozen_student | selected_examples | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | updates_applied | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |

## Run evidence

- execution_rsft · seed 7 · 1c7d21f3881e47eab75290eaaf68265a
- execution_rsft · seed 11 · 22a4dc01ec654ebda5f0966b118da102
- frozen_student · seed 7 · 75a6504721ba49c3be7b28103cae4163
- frozen_student · seed 11 · c4fd200627214e498b8f09bafe5c1609
