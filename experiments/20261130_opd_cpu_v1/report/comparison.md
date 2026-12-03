# Local teacher on-policy distillation

Updating on the student's own generated positions reduces divergence from its paired teacher.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| frozen_student | after.argument_validity | 1 | 2 | 1 | — | [7] | [7] | 1 |
| frozen_student | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| frozen_student | after.latency_seconds | 2 | 2 | 0.00223045 | 0.000127144 | [7, 11] | [7, 11] | 0.00223045 |
| frozen_student | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | after.state_consistency | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | after.step_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | after.target_nll | 2 | 2 | 1.28215 | 0.0608585 | [7, 11] | [7, 11] | 1.28215 |
| frozen_student | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | after.task_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| frozen_student | after.tool_selection_accuracy | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | after_fixed_kl | 2 | 2 | 0.0282828 | 0.00944224 | [7, 11] | [7, 11] | 0.0282828 |
| frozen_student | before.argument_validity | 1 | 2 | 1 | — | [7] | [7] | 1 |
| frozen_student | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| frozen_student | before.latency_seconds | 2 | 2 | 0.00234035 | 0.000270527 | [7, 11] | [7, 11] | 0.00234035 |
| frozen_student | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.state_consistency | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | before.step_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | before.target_nll | 2 | 2 | 1.28215 | 0.0608585 | [7, 11] | [7, 11] | 1.28215 |
| frozen_student | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | before.task_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| frozen_student | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| frozen_student | before.tool_selection_accuracy | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | before_fixed_kl | 2 | 2 | 0.0282828 | 0.00944224 | [7, 11] | [7, 11] | 0.0282828 |
| frozen_student | fixed_kl_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | optimizer_steps | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | rollout_tokens | 2 | 2 | 168 | 0 | [7, 11] | [7, 11] | 168 |
| frozen_student | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | run.runtime_seconds | 2 | 2 | 2.92271 | 3.69724 | [7, 11] | [7, 11] | 2.92271 |
| on_policy_forward_kl | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7] | 1 |
| on_policy_forward_kl | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| on_policy_forward_kl | after.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| on_policy_forward_kl | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| on_policy_forward_kl | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| on_policy_forward_kl | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| on_policy_forward_kl | after.latency_seconds | 2 | 2 | 0.00219004 | 0.000229539 | [7, 11] | [7, 11] | 0.00219004 |
| on_policy_forward_kl | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| on_policy_forward_kl | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| on_policy_forward_kl | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| on_policy_forward_kl | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| on_policy_forward_kl | after.target_nll | 2 | 2 | 1.29092 | 0.078804 | [7, 11] | [7, 11] | 1.29092 |
| on_policy_forward_kl | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| on_policy_forward_kl | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| on_policy_forward_kl | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| on_policy_forward_kl | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| on_policy_forward_kl | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| on_policy_forward_kl | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| on_policy_forward_kl | after.up_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| on_policy_forward_kl | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| on_policy_forward_kl | after_fixed_kl | 2 | 2 | 0.0139777 | 0.00399875 | [7, 11] | [7, 11] | 0.0139777 |
| on_policy_forward_kl | before.argument_validity | 1 | 2 | 1 | — | [7] | [7] | 1 |
| on_policy_forward_kl | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| on_policy_forward_kl | before.down_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| on_policy_forward_kl | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| on_policy_forward_kl | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| on_policy_forward_kl | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| on_policy_forward_kl | before.latency_seconds | 2 | 2 | 0.00212826 | 0.000206552 | [7, 11] | [7, 11] | 0.00212826 |
| on_policy_forward_kl | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| on_policy_forward_kl | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| on_policy_forward_kl | before.state_consistency | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| on_policy_forward_kl | before.step_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| on_policy_forward_kl | before.target_nll | 2 | 2 | 1.28215 | 0.0608585 | [7, 11] | [7, 11] | 1.28215 |
| on_policy_forward_kl | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| on_policy_forward_kl | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| on_policy_forward_kl | before.task_success_rate | 2 | 2 | 0.25 | 0.353553 | [7, 11] | [7, 11] | 0.25 |
| on_policy_forward_kl | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| on_policy_forward_kl | before.tool_selection_accuracy | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| on_policy_forward_kl | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| on_policy_forward_kl | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| on_policy_forward_kl | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| on_policy_forward_kl | before_fixed_kl | 2 | 2 | 0.0282828 | 0.00944224 | [7, 11] | [7, 11] | 0.0282828 |
| on_policy_forward_kl | fixed_kl_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| on_policy_forward_kl | optimizer_steps | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| on_policy_forward_kl | rollout_tokens | 2 | 2 | 168 | 0 | [7, 11] | [7, 11] | 168 |
| on_policy_forward_kl | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| on_policy_forward_kl | run.runtime_seconds | 2 | 2 | 0.348825 | 0.00184258 | [7, 11] | [7, 11] | 0.348825 |

## Run evidence

- on_policy_forward_kl · seed 7 · 1f5220b3cbaa4784acd4c1ca11b1e171
- frozen_student · seed 7 · 398a2fbdf02e45558a09e8abcb395057
- on_policy_forward_kl · seed 11 · 4eac1024092c4b469d91266fcf11d901
- frozen_student · seed 11 · 8a8348ed18a042b5b962f6f5c275aeda
