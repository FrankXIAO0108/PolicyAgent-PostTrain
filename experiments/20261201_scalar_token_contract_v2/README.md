# 标量 GRPO 的 token 损失记录

本次 4 条合成轨迹包含 12 个动作 token 和 24 个观测 token。原生标量 GRPO 学习器计算一次更新的梯度与组损失，未测得逐 token 的实际训练损失，因此新版 [tokens.json](tokens.json) 中的 36 个 `loss` 均为空。学习器测得的组损失、梯度以及更新前后的参数见 [summary.json](summary.json)。

另有 12 个动作 token 的 SFT 负对数似然专用于诊断，分别等于对应 token 的模型 logprob 取负值。每条通过 episode 和 token 位置关联，单独存放于 [token_diagnostics.json](token_diagnostics.json)，其 `used_for_update` 为 false。

原始 v1 归档的 `Token.loss` 曾使用诊断 NLL；读取该档案时需保留其原有字段解释。新版和旧版的原生梯度均为 −0.011716406718656269，标量参数均由 0 更新为 0.005858203359328134。[旧版运行](../20261130_research_infra_v1/scalar/runs/cb0de9a99ddc438f98e5aacffe26cc74/training/summary.json)

~~~powershell
python -m research_infra.training_demo --seed 0 --output output/my_scalar_token_v2
~~~
