# 商品查询工具与售后控制角色的独立消融

同一批 20 个 Retail 开发任务上，完整工具的脚本提议器达到预期终态 19 次。屏蔽商品详情查询后为 17 次。保留完整工具、把提案和确认交给现有售后控制器后为 18 次。

| 研究与条件 | 终局通过 | 实际工具调用 | 改变数据库的调用 | 不可用工具请求 | 规则提议器调用 | 最终事实需复核 |
|---|---:|---:|---:|---:|---:|---:|
| 工具 · 完整工具 | 19/20 | 72 | 13 | 0 | 130 | 20/20 |
| 工具 · 去掉商品详情查询 | 17/20 | 69 | 12 | 2 | 126 | 20/20 |
| 角色 · 仅提议器 | 19/20 | 72 | 13 | 0 | 130 | 20/20 |
| 角色 · 提议器加售后控制器 | 18/20 | 71 | 12 | 0 | 112 | 10/20 |

**工具。** 实验只移除公开的 get_product_details schema，并在执行入口校验可用工具。原提议器仍在两项换货任务上请求商品查询，两次均在执行前被拦住。可换货的任务没有完成提交，缺货任务也无法确认库存并给出预期的拒绝结论。其余 18 项行为与基线一致。这个规则提议器没有备用查询策略。[逐任务结果](tool/runs/6455caeb1cc344a5a94c712d3768f8e7/condition.json)

**角色。** 两组都使用相同的 PublicRuleProposer 和完整工具。实验组使用现有 AftersalesAgent 的控制角色承担提案、确认与回执处理。该角色连同其公开协议、状态机及支持的写操作一起启用。可换货任务的请求被控制器拒绝，最后耗尽用户轮次预算。另一方面，10 个任务的最终事实自动检查由 REVIEW 变为 PASS。四个条件的授权与状态完整性检查均为 20/20 PASS。各分项来自固定评分器，不能把 REVIEW 当作失败或独立人工判定。[逐任务结果](agent_role/runs/27e0a800e4794d2e8ad98ef7e16b7c1e/condition.json)

**范围与复核。** 使用 GoalBench 中全部 20 个标为 dev/PROVISIONAL 的 Retail 扩展场景。每次从构造的数据库副本启动，调用固定版本 τ²-bench 的真实内存工具与政策。脚本确定性执行，每个条件运行一次，两个矩阵中各自执行的公共基线逐任务一致。没有调用语言模型或产生模型 token。结果只衡量该脚本、控制器与场景的组合。[冻结配置](input_config.json) · [运行环境与政策绑定](runtime_binding.json)

独立复核重新执行 80 条完整 episode，并在新环境中核对 284 次实际工具调用的调用参数、底层及可见回执、前后数据库、故障注入和评测分母。两个基线是同一条件的独立重跑，不增加独立任务数。[独立复核记录](independent_check.json) · [只读复核程序](verify_retail.py)

在已绑定的 tau2 环境中，从项目根目录运行：

~~~powershell
$py = 'D:\tau2-bench\.venv\Scripts\python.exe'
$env:POLICYAGENT_TAU2_ROOT = 'D:\tau2-bench'
& $py -m research_infra.retail_study --verify experiments/20261201_retail_factors_v1
& $py experiments/20261201_retail_factors_v1/verify_retail.py
& $py -m research_infra.retail_study --config configs/research_retail_factors_v1.json --output output/my_retail_factors
~~~
