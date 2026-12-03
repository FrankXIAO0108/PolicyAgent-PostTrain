# 本地教师与 CPU On-Policy Distillation

两个种子的学生各做 6 次 AdamW 更新后，在固定前缀上都更接近教师。种子 11 修正了工具名，成功数从 0/12 变为 6/12。两个学生最终对全部任务都输出了同一个动作，仍未学会根据指令区分增加和减少。

| 种子 | 学生条件 | 固定前缀 KL，训练前 → 后 | 工具任务成功数，训练前 → 后 | 训练后实际输出 |
|---|---|---:|---:|---|
| 7 | 冻结对照 | 0.02161 → 0.02161 | 6/12 → 6/12 | 全部 add +1。[逐例记录](runs/398a2fbdf02e45558a09e8abcb395057/after.json) |
| 7 | OPD | 0.02161 → 0.01115 | 6/12 → 6/12 | 全部 add +1。[逐例记录](runs/1f5220b3cbaa4784acd4c1ca11b1e171/after.json) |
| 11 | 冻结对照 | 0.03496 → 0.03496 | 0/12 → 0/12 | 全部 ddd +1，工具名无效。[逐例记录](runs/8a8348ed18a042b5b962f6f5c275aeda/after.json) |
| 11 | OPD | 0.03496 → 0.01681 | 0/12 → 6/12 | 全部 add +1，其中 6 项要求减少。[逐例记录](runs/4eac1024092c4b469d91266fcf11d901/after.json) |

**实验设置。** 教师和学生都是已有的本地微型 GPT-2。相同 SFT 种子下，教师取原 6/6 配比的 checkpoint，学生取原 9/3 配比的 checkpoint。每组冻结对照与 OPD 从完全相同的学生权重开始。教师的角色由配置事先固定，没有针对这批新任务择优。训练提示来自计数器初值 30–35，保留评测初值为 40–45；原 SFT 使用的初值为 0–15 和 20–25。[配置快照](input_config.json) · [源模型与训练记录](../20261130_sft_mixture_cpu/README.md)

**训练信号。** 每轮对 4 条提示从当前学生重新贪心解码，训练函数只接收任务 ID 和提示文本。冻结教师在学生实际生成的每个因果前缀上提供 260 维 logits，计算完整的 forward KL，即 KL(教师分布 ‖ 学生分布)。prompt 不计入损失，生成的 EOS 计入。每个运行实测 24 条单动作 rollout、168 个生成 token。冻结对照执行相同的生成与评分，跳过参数更新。每轮记录输入和生成 ID、mask、所选 token 的底层模型 logprob、逐位置 KL、梯度范数及更新前后权重哈希。[种子 11 的 6 轮记录](runs/4eac1024092c4b469d91266fcf11d901/rounds.jsonl)

**评测口径。** 表中的 KL 使用训练前学生在 12 个保留任务上实际生成的 84 个位置，训练前后严格复用相同前缀，以 token 数为分母。表中的任务成功数来自分别加载初始和最终学生后重新自由解码、执行计数器动作得到的终态。四次运行评估相同的 12 项任务。[两阶段逐位置 KL](runs/4eac1024092c4b469d91266fcf11d901/fixed_kl.json) · [完整指标](report/comparison.json)

**核验。** 使用独立的 PyTorch/Transformers 前向计算与 AdamW 从原始 checkpoint 重跑，核对 96 条训练 rollout 的 672 个生成 token、24 轮损失、两个 OPD 运行的 12 次更新及最终参数哈希。另复算了 96 条训练前后评测记录。新功能和研究平台相关回归合计 118 项通过，全程使用 CPU，本地教师无 API 费用。[独立核验记录](independent_check.json)

在仓库根目录用 Python 3.12、CPU PyTorch 2.12.1、Transformers 4.57.3 和 safetensors 0.8.0 复现。以下命令读取封存配置，可用新输出目录保留各次运行。

~~~powershell
python -m research_infra.opd_study --config experiments/20261130_opd_cpu_v1/input_config.json --source-study experiments/20261130_sft_mixture_cpu --output output/my_cpu_opd_reproduction
~~~
