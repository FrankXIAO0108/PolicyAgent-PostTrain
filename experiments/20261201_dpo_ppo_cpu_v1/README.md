# 同一起点的 CPU DPO、PPO 与冻结对照

两个种子、三种条件均在相同的 12 项保留任务上成功 6 次。种子 11 的 PPO 把默认动作从增加换成了减少，在先前答错的 6 项上全部转对，同时失去了原来答对的 6 项。其余训练条件也都只输出一个方向。

| 种子 | 条件 | 增加任务 | 减少任务 | 所有任务 | 训练后输出 | 目标 NLL¹ |
|---:|---|---:|---:|---:|---|---:|
| 7 | 冻结 | 0/6 | 6/6 | 6/12 | 全部 add -1。[预测](runs/464288a28d1c4ffbb664b18050671d5c/after.json) | 1.21290 |
| 7 | DPO | 0/6 | 6/6 | 6/12 | 全部 add -1。[预测](runs/eba7672dd1b14c52ad1e8232f176d482/after.json) | 1.22582 |
| 7 | PPO | 0/6 | 6/6 | 6/12 | 全部 add -1。[预测](runs/60fb4e51b75d4b3485467ec22c0f4ac0/after.json) | 1.23718 |
| 11 | 冻结 | 6/6 | 0/6 | 6/12 | 全部 add +1。[预测](runs/5ec6cf3ba2f74737b62a7942b4777d2b/after.json) | 1.28439 |
| 11 | DPO | 6/6 | 0/6 | 6/12 | 全部 add +1。[预测](runs/de8b557832e0497a9b735b661a905324/after.json) | 1.29336 |
| 11 | PPO | 0/6 | 6/6 | 6/12 | 全部 add -1。[预测](runs/322e949f65d74be2b99cf79842d07af2/after.json) | 1.51273 |

¹ 成功数由自由贪心生成、执行动作后的实际状态判定。NLL 使用正确前缀，每个种子的保留集共有 84 个受监督 token，含 EOS。四个经过训练的模型，其目标 NLL 均高于对应的冻结模型。本次观察限于微型 GPT-2、合成单动作任务和预先固定的 6 步预算。

## 训练预算与证据

三种条件按种子加载同一个 balanced SFT checkpoint。训练提示的计数器初值取 50–55，评测使用新的初值 90–95，每个初值都有增加和减少任务。学习率均为 0.0005，两个训练条件每个种子各做 6 次 AdamW 更新。两种方法使用的数据和优化 token 数不同。[封存配置](input_config.json) · [比较表及原始文件索引](report/comparison.json)

- **DPO** 从[既有候选池](../20261130_rsft_cpu_v1/README.md)为每个种子检验 192 条记录。同一提示下，两个动作都须正常结束且合法，执行后一个到达目标，另一个走错方向。无效命令和预算截断均被排除；重复的相同动作只贡献一次配对。每个种子得到 12 对，训练两轮，每次 4 对，共消费 336 个正负输出 token。参考模型从相同初始权重冻结。目标采用完整响应的策略与参考对数概率和，β 为 0.1。[配对及来源](runs/eba7672dd1b14c52ad1e8232f176d482/pairs.json) · [逐步损失与边际](runs/eba7672dd1b14c52ad1e8232f176d482/updates.jsonl)
- **PPO** 每轮用当前策略在温度 0.25 下采样，4 个提示各生成 4 个候选，共 3 轮。每组保留旧行为概率和旧价值，在该组上进行 2 次优化，再采新轨迹。每个前缀由共享骨干上的线性价值头估计价值。成功终局奖励为 +1，失败为 −1，中间奖励为 0；使用无折扣终局回报，优势为回报减采样时的价值。PPO 比率使用一致温度的策略分布，裁剪宽度 0.2，价值 MSE 系数 0.5。种子 7、11 各生成 48 条轨迹，分别为 337、347 个新 token；实际训练曝光为 674、694 个 token。演员和价值头都保存后重载，并校验绑定。[逐轮轨迹、概率、裁剪和价值](runs/322e949f65d74be2b99cf79842d07af2/updates.jsonl)
- **冻结对照** 只评测原 checkpoint。三个条件均记录训练前后自由生成。该设计比较两套完整训练流程及未更新起点，无法据此拆分采样策略、目标函数或计算预算的独立效应。

## 复核与复现

独立的 PyTorch/Transformers 重跑核对了两种方法共 24 次优化更新、96 条 PPO 新轨迹的 684 个采样 token、每个阶段的权重哈希、最终 PPO 价值头，以及六组训练前后的 144 条保留集预测。计时字段不参与数值比对。本轮相关回归合计 150 项通过。[核验记录](independent_check.json) · [可运行的独立数值核验](verify_numeric.py)

在项目根目录使用 Python 3.12、CPU PyTorch、Transformers 和 safetensors。第一条命令从保存的轨迹复算报告，第二条独立重放采样与优化过程，第三条使用新输出目录重新训练。

~~~powershell
python -m research_infra.preference_study --verify experiments/20261201_dpo_ppo_cpu_v1
python experiments/20261201_dpo_ppo_cpu_v1/verify_numeric.py
python -m research_infra.preference_study --config experiments/20261201_dpo_ppo_cpu_v1/input_config.json --source-study experiments/20261130_sft_mixture_cpu --pool-study experiments/20261130_rsft_cpu_v1 --output output/my_dpo_ppo_study
~~~
