# 在真实生成 token 上比较两种信用分配规则

四个冻结的微型 GPT-2 checkpoint 各完成同一批 12 个合成任务，共 48 条已记录的单动作决策、336 个生成 token。每条输出都是 6 个字节加 1 个 EOS。对同一串 token 使用同一个有符号终局奖励：成功为 +1，失败为 −1。两个变体只改变奖励传播位置。

| 规则 | 获得奖励的 token 数 | EOS 获得的绝对奖励占比 | 每条轨迹的最大奖励守恒误差 |
|---|---:|---:|---:|
| 只给最后一个动作 token | 48/336 | 100% | 0 |
| 均分给整个动作区间（含 EOS） | 336/336 | 14.29% | 0 |

绝对奖励占比的分子是全部 EOS 所获奖励绝对值之和，分母是全部有效 token 所获奖励绝对值之和。所有输出长度恰好相同，因而两种比例可以手算核对。末 token 规则把所有信号给了终止符；均分规则也奖励或惩罚了工具名和参数中的每个字节。两者都没有定位哪个字节导致任务失败。原始动作成功 18/48，保持冻结，参数更新次数为 0。本实验验证信用分配和记录的正确性，训练收益仍待比较。[对照表](report/comparison.md)

每个生成位置按原 checkpoint 和实际因果前缀复算 log-softmax，并核对记录 token 确实为该位置的 greedy argmax。logprob 属于底层模型分布。环境状态、动作结果与原始任务目标另行核对。每条记录保留输入运行、动作、位置、词表与前缀绑定，未观测的旧策略、教师、参考分、优势和损失保持为空。[共用 token 证据](token_evidence.jsonl) · [独立复查](independent_check.json)

**复核。** 下列命令核对工作文件的哈希，并从同一份 token 证据重新计算分配与指标。使用项目根目录中的配置可重新从源 checkpoint 评分。[源实验](../20261130_sft_mixture_cpu/README.md) · [配置](../../configs/research_credit_assignment_v1.json)

~~~powershell
python -m research_infra.credit_study --verify experiments/20261130_credit_assignment_v1
python -m research_infra.credit_study --config configs/research_credit_assignment_v1.json --output output/my_credit_reproduction
~~~
