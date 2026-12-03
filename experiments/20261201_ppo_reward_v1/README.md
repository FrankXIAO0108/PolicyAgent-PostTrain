# 真实 PPO 更新中的奖励配方对照

同一冻结起点、训练提示、优化预算和保留集下，比较仅用终局得分与等权加入执行回执。两种配方都经 Reward Engine 计算，再用 `2 × 单位区间得分 − 1` 送入 PPO。对于可执行但方向错误的动作，前一配方给 −1，后一配方给 0；两者都给任务成功 +1、无法执行 −1。原始 [配置](input_config.json) 和 [对照表](report/comparison.json) 绑定了每次运行的哈希。

| 种子 | 配方 | 新采样 token | 保留任务成功数（训练前 → 后） | 训练后的 12 个贪心输出 |
|---:|---|---:|---:|---|
| 7 | 终局 | 332 | 6/12 → 0/12 | 全部为 `addddddd`，没有 EOS |
| 7 | 终局与执行回执 | 335 | 6/12 → 6/12 | 全部为 `add -1` |
| 11 | 终局 | 347 | 6/12 → 6/12 | 全部为 `add -1` |
| 11 | 终局与执行回执 | 342 | 6/12 → 6/12 | 全部为 `add -1` |

训练初值为 56–61，独立保留初值为 84–89，各有增加和减少两种指令。每个运行有 48 条新采样轨迹和 6 次参数更新。配方改变后，后续轮次从各自的新策略采样，实际 token 数因此可以不同。两个种子的学生都没有按两种指令切换动作，尚不能据此判断广泛的任务收益。

独立程序直接使用原始 PyTorch 模型和 AdamW，重新采样 192 条轨迹，复算 1,356 个生成 token、24 个优化步以及最终策略和价值头的哈希；四个运行的逐步损失最大绝对误差均为 0。[独立核验](independent_check.json) · [核验程序](../../scripts/verify_ppo_reward_training.py)

~~~powershell
python -m research_infra.ppo_reward_study --verify experiments/20261201_ppo_reward_v1
python scripts/verify_ppo_reward_training.py
~~~
