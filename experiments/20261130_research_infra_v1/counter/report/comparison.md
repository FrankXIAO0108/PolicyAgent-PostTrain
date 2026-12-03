# Counter prompt ablation

The scripted policy reaches a wider range of integer targets when it reads the verify-delta instruction.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| baseline | argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline | average_steps | 2 | 2 | 2 | 0 | [7, 11] | [7, 11] | 2 |
| baseline | candidate_failures | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline | execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline | input_tokens | 0 | 2 | — | — | [] | [] | — |
| baseline | latency_seconds | 2 | 2 | 7.0325e-05 | 2.76832e-05 | [7, 11] | [7, 11] | 7.0325e-05 |
| baseline | mean_reward | 2 | 2 | 0.625 | 0 | [7, 11] | [7, 11] | 0.625 |
| baseline | output_tokens | 0 | 2 | — | — | [] | [] | — |
| baseline | policy_violation_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline | prompt_codec_tokens | 2 | 2 | 62 | 0 | [7, 11] | [7, 11] | 62 |
| baseline | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| baseline | run.runtime_seconds | 2 | 2 | 0.0581063 | 0.00315667 | [7, 11] | [7, 11] | 0.0581063 |
| baseline | state_consistency | 2 | 2 | 0.75 | 0 | [7, 11] | [7, 11] | 0.75 |
| baseline | step_success_rate | 2 | 2 | 0.75 | 0 | [7, 11] | [7, 11] | 0.75 |
| baseline | task_success_rate | 2 | 2 | 0.5 | 0 | [7, 11] | [7, 11] | 0.5 |
| baseline | token_consumption | 0 | 2 | — | — | [] | [] | — |
| baseline | tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| baseline | unauthorized_action_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| verify | argument_validity | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | average_steps | 2 | 2 | 2 | 0 | [7, 11] | [7, 11] | 2 |
| verify | candidate_failures | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| verify | execution_cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| verify | input_tokens | 0 | 2 | — | — | [] | [] | — |
| verify | latency_seconds | 2 | 2 | 4e-05 | 9.89949e-07 | [7, 11] | [7, 11] | 4e-05 |
| verify | mean_reward | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | output_tokens | 0 | 2 | — | — | [] | [] | — |
| verify | policy_violation_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| verify | prompt_codec_tokens | 2 | 2 | 125 | 0 | [7, 11] | [7, 11] | 125 |
| verify | run.cost_usd | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |
| verify | run.runtime_seconds | 2 | 2 | 0.0527285 | 0.000300662 | [7, 11] | [7, 11] | 0.0527285 |
| verify | state_consistency | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | step_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | task_success_rate | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | token_consumption | 0 | 2 | — | — | [] | [] | — |
| verify | tool_selection_accuracy | 2 | 2 | 1 | 0 | [7, 11] | [7, 11] | 1 |
| verify | unauthorized_action_rate | 2 | 2 | 0 | 0 | [7, 11] | [7, 11] | 0 |

## Run evidence

- baseline · seed 11 · 1e3492b2171247ff963d749bb79284bc
- verify · seed 11 · 34a578b3ae964bc5a4ebf2ab9f5abc94
- baseline · seed 7 · ec5268c0f99d43949cda88da135d2447
- verify · seed 7 · f1ae725f1bce4710b08e66e6aeba007c
