# 评测与回归

只读结构化轨迹：`python -m evaluation.trace_projection --source <原始轨迹> --output-dir <不存在的新目录>`。
支持Session、RL sidecar、GoalBench、工单与tau2，不调用模型或改变评分；见[Harness Phase 1](../docs/03_执行防护/2026-10-07_Harness_Phase1_Trace投影.md)。

政策 RAG 与 MCP 对照：`policy_benchmark` 冻结/执行 A/B/C，`policy_retrieval` 分离召回与适用性，`policy_report` 汇总证据和 FAIL/REVIEW/ERROR；命令见[政策 Agent](../agent/policy/README.md)。

原始后训练轨迹现可通过`python -m evaluation.historical_diagnostics --output-dir <新目录>`离线接入，复用原工具进行动作回放和诊断，不调用模型。已处理238条历史记录，具体发现、索引和边界见[后训练原始轨迹诊断](../docs/02_评测与失败分析/2026-10-05_后训练原始轨迹诊断接入.md)。

`scenarios.py` 定义扩展探针，`aftersales.py` 评测，`batch.py` 输出报告和 badcase 索引，
`regression.py` 提供封存与模型批测。复用 `src/evaluation` 的严格评测器及 `src/badcases` 的案例库。

```powershell
$py='D:\tau2-bench\.venv\Scripts\python.exe'
& $py -m evaluation.cli batch --output-dir output/my_evaluation
& $py -m evaluation.cli freeze --output output/my_seal.json
& $py -m evaluation.cli batch --seal output/my_seal.json --output-dir output/my_regression
```

本入口不导入训练模块，不自动导出 SFT 候选。`model-batch` 参数沿用原模型批测入口。

`evaluation.resumable_api` 是带持久账本的可选批测入口，仍复用`model_batch`。首次可用`--max-new-tasks 1`暂停；`--resume --execute`恢复同一目录，`--status`只读查询。恢复会校验完成产物和原配置，未完成尝试在新仿真环境中整任务重跑；PENDING/UNKNOWN请求不会自动重发。见[命令与实际验证](../docs/03_执行防护/2026-10-04_批次续跑与持久调用账本.md)。
目录调整会改变代码哈希，旧封存产物保留但不能冒充新代码的回归凭证。

真实模型入口：`evaluation.local_smoke`（本地 CPU）与 `evaluation.api_smoke`（默认只生成计划，`--execute` 才调用 API）。
`rule_user.py` 根据公开对话回应；`admission.py` 将模型批测结果接入待审 badcase 池。

`evaluation.replay` 校验模型输入后重放历史提案，不发新模型请求；`evaluation.comparison` 对比已保存结果，明确区分 FAIL/REVIEW/预算停止。

`evaluation.rescore --run-dir <原模型批测的variant目录> --output-dir <新目录>` 只用新版Verifier重评已保存的开发轨迹，校验原始文件与摘要绑定；不重跑Agent，不覆盖旧结果。`communication_coverage` 检查整个用户可见对话的覆盖情况，未经语义审阅的自然语言为REVIEW。

`configs/aftersales_reliability_protocol_v1.json` 提供七类固定开发场景；`faults.py` 管理独立于模型上下文的故障声明与真实命中证据。具体结果和命令见[故障恢复报告](../docs/03_执行防护/2026-10-04_故障恢复实测与全对话评测修复.md)。
`api_smoke --prepared-plan` 可验证离线固定的计划未漂移。见[10-04 证据与运行命令](../docs/03_执行防护/2026-10-04_重放与配对回归准备.md)。
