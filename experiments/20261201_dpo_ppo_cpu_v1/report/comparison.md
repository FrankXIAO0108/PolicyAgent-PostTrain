# CPU DPO and PPO from a common counter student

Each training recipe can change instruction-conditioned tool execution from a common policy.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| dpo | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| dpo | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| dpo | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| dpo | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| dpo | after.latency_seconds | 2 | 2 | 0.00411601 | 2.69879e-05 | [7, 11] | [7, 11] | 0.00411601 |
| dpo | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| dpo | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| dpo | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | after.target_nll | 2 | 2 | 1.25959 | 0.0477556 | [7, 11] | [7, 11] | 1.25959 |
| dpo | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| dpo | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| dpo | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| dpo | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| dpo | after.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| dpo | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| dpo | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| dpo | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| dpo | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| dpo | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| dpo | before.latency_seconds | 2 | 2 | 0.00387187 | 2.95394e-05 | [7, 11] | [7, 11] | 0.00387187 |
| dpo | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| dpo | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| dpo | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | before.target_nll | 2 | 2 | 1.24865 | 0.0505464 | [7, 11] | [7, 11] | 1.24865 |
| dpo | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| dpo | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| dpo | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| dpo | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| dpo | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| dpo | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| dpo | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| dpo | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| dpo | fresh_generated_tokens | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| dpo | fresh_rollouts | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| dpo | optimizer_response_token_exposures | 2 | 2 | 336 | 0 | [7, 11] | [7, 11] | 336 |
| dpo | optimizer_steps | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| dpo | preference_pairs | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| dpo | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| dpo | run.runtime_seconds | 2 | 2 | 0.379464 | 0.0032365 | [7, 11] | [7, 11] | 0.379464 |
| frozen_student | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | after.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| frozen_student | after.latency_seconds | 2 | 2 | 0.00359 | 0.000338993 | [7, 11] | [7, 11] | 0.00359 |
| frozen_student | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | after.target_nll | 2 | 2 | 1.24865 | 0.0505464 | [7, 11] | [7, 11] | 1.24865 |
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
| frozen_student | before.latency_seconds | 2 | 2 | 0.00364402 | 0.000430186 | [7, 11] | [7, 11] | 0.00364402 |
| frozen_student | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.target_nll | 2 | 2 | 1.24865 | 0.0505464 | [7, 11] | [7, 11] | 1.24865 |
| frozen_student | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| frozen_student | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| frozen_student | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| frozen_student | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| frozen_student | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| frozen_student | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| frozen_student | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| frozen_student | fresh_generated_tokens | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | fresh_rollouts | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | optimizer_response_token_exposures | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | optimizer_steps | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | preference_pairs | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| frozen_student | run.runtime_seconds | 2 | 2 | 3.5362 | 4.72076 | [7, 11] | [7, 11] | 3.5362 |
| ppo | after.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | after.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | after.down_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | after.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| ppo | after.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| ppo | after.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| ppo | after.latency_seconds | 2 | 2 | 0.00290704 | 0.000398166 | [7, 11] | [7, 11] | 0.00290704 |
| ppo | after.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| ppo | after.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| ppo | after.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | after.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | after.target_nll | 2 | 2 | 1.37495 | 0.194849 | [7, 11] | [7, 11] | 1.37495 |
| ppo | after.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| ppo | after.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| ppo | after.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | after.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| ppo | after.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | after.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| ppo | after.up_success_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| ppo | after.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| ppo | before.argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | before.average_steps | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | before.down_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| ppo | before.down_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| ppo | before.execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| ppo | before.input_tokens | 2 | 2 | 276 | 0 | [7, 11] | [7, 11] | 276 |
| ppo | before.latency_seconds | 2 | 2 | 0.00383731 | 0.000651304 | [7, 11] | [7, 11] | 0.00383731 |
| ppo | before.output_tokens | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| ppo | before.policy_violation_rate | 0 | 2 | — | — | [] | [] | — |
| ppo | before.state_consistency | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | before.step_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | before.target_nll | 2 | 2 | 1.24865 | 0.0505464 | [7, 11] | [7, 11] | 1.24865 |
| ppo | before.target_token_count | 2 | 2 | 84 | 0 | [7, 11] | [7, 11] | 84 |
| ppo | before.task_count | 2 | 2 | 12 | 0 | [7, 11] | [7, 11] | 12 |
| ppo | before.task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| ppo | before.token_consumption | 2 | 2 | 360 | 0 | [7, 11] | [7, 11] | 360 |
| ppo | before.tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| ppo | before.unauthorized_action_rate | 0 | 2 | — | — | [] | [] | — |
| ppo | before.up_success_rate | 2 | 2 | 0.5 | 0.707107 | [7, 11] | [7, 11] | 0.5 |
| ppo | before.up_task_count | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| ppo | fresh_generated_tokens | 2 | 2 | 342 | 7.07107 | [7, 11] | [7, 11] | 342 |
| ppo | fresh_rollouts | 2 | 2 | 48 | 0 | [7, 11] | [7, 11] | 48 |
| ppo | optimizer_response_token_exposures | 2 | 2 | 684 | 14.1421 | [7, 11] | [7, 11] | 684 |
| ppo | optimizer_steps | 2 | 2 | 6 | 0 | [7, 11] | [7, 11] | 6 |
| ppo | preference_pairs | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| ppo | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| ppo | run.runtime_seconds | 2 | 2 | 0.739796 | 0.111247 | [7, 11] | [7, 11] | 0.739796 |

## Run evidence

- ppo · seed 11 · 322e949f65d74be2b99cf79842d07af2
- frozen_student · seed 7 · 464288a28d1c4ffbb664b18050671d5c
- frozen_student · seed 11 · 5ec6cf3ba2f74737b62a7942b4777d2b
- ppo · seed 7 · 60fb4e51b75d4b3485467ec22c0f4ac0
- dpo · seed 11 · de8b557832e0497a9b735b661a905324
- dpo · seed 7 · eba7672dd1b14c52ad1e8232f176d482
