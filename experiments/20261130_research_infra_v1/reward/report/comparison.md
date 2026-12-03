# Offline reward ablation

Reward composition changes the training signal on identical recorded actions.

| variant | metric | n | runs | mean | sample_sd | measured_seeds | paired_seeds | paired_mean |
|---|---|---|---|---|---|---|---|---|
| terminal | episodes_scored | 1 | 1 | 2 | — | [0] | [0] | 2 |
| terminal | mean_reward | 1 | 1 | 0.5 | — | [0] | [0] | 0.5 |
| terminal | reward_success_r | 1 | 1 | 1 | — | [0] | [0] | 1 |
| terminal | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| terminal | run.runtime_seconds | 1 | 1 | 0.0111119 | — | [0] | [0] | 0.0111119 |
| terminal | variance | 1 | 1 | 0.25 | — | [0] | [0] | 0.25 |
| terminal_and_state | episodes_scored | 1 | 1 | 2 | — | [0] | [0] | 2 |
| terminal_and_state | mean_reward | 1 | 1 | 0.625 | — | [0] | [0] | 0.625 |
| terminal_and_state | reward_success_r | 1 | 1 | 1 | — | [0] | [0] | 1 |
| terminal_and_state | run.cost_usd | 1 | 1 | 0 | — | [0] | [0] | 0 |
| terminal_and_state | run.runtime_seconds | 1 | 1 | 0.0111105 | — | [0] | [0] | 0.0111105 |
| terminal_and_state | variance | 1 | 1 | 0.140625 | — | [0] | [0] | 0.140625 |

## Run evidence

- terminal · seed 0 · 10c1a398cffe4c9da29bb880fa3879a1
- terminal_and_state · seed 0 · e8e118d188244cdebd1272e45bbe5f50
