# Phase 0 · PolicyAgent-PostTrain 架构审计

2026-11-30，审计基线为 `main@53a733f214a63eac3ff5218670bfab7eaeb4da02`。上游工作目录的 HEAD 实测为 `58e5e1ace69302e6982d27014569c03e0ffccdd2`，其 Python 位于 `D:\tau2-bench\.venv`。工作树开始时已有未跟踪的论文笔记、benchmark_release/evidence 和求职文档。审计按全仓目录枚举、关键调用链源码、代表性原始产物及测试取证。没有逐行审查每一个历史文件。

## 当前架构及证据

| 范围 | 现有实现和数据流 | 复用决定 |
|---|---|---|
| 上游与执行 | 上游提供 Retail tasks、policy、DB、tools、用户模拟器、orchestrator 和 evaluator。`src/run_retail_baseline20.py` 冻结任务、采样与判分参数，每任务保存 returned_results；`agent/runtime.py`、`agent/cases/` 扩展售后状态、确认和故障恢复。 | 保留上游及 Agent 入口。新研究调用者显式绑定 benchmark 与环境版本。 |
| 轨迹 | `contracts/episode.py` 定义证据引用，`contracts/trace.py` 校验 SHA、JSON pointer、事件顺序、因果及可见性。`evaluation/trace_projection.py:project_source` 支持多种原生记录。其事件为部分派生顺序。早期 `src/trajectory/` 解析和导出日志，默认值及覆盖式导出不适于未知指标。 | 只读投影历史数据。建立带版本的研究视图，显式区分终局、动作、缺失值及证据来源。 |
| 回放 | `evaluation/replay.py` 回查录制模型调用，`src/evaluation/replay_evaluator.py` 在固定 tau2 上重放实际/参考操作。`evaluation/case_replay.py` 面向模拟商家。 | 保留不同语义。新增 CPU mock 的独立重执行和逐步状态差分。 |
| 评测与失败 | `src/evaluation/{pipeline,failure_attributor,taxonomy,strict_task_evaluator}.py` 处理终局、动作、状态、严格谓词及归因。`src/badcases/` 提供来源关联及人工复核。`evaluation/comparison.py` 核实配对配置、原始 episode 和评测哈希。 | 继续使用领域裁决。另加可扩展指标、已知分母、缺失覆盖数和跨实验的候选失败统计。 |
| 训练数据 | `src/training/{sft_release,teacher_sft_release,merge_sft_dataset_shards}.py` 管理审阅、修正回放、实体隔离、发布和合并。`contracts/supervision.py` 规定 assistant mask。私有 protocol bridge manifest 含 TRAIN 66 / VALIDATION 22，开发数据；未复制其内容。 | 通过有版本和哈希的发布输入接入。研究采样新增来源、质量、难度、预算和实际计数；继续执行原有准入规则。 |
| Prompt | `src/training/run_retail_agentic_grpo.py` 构造含 Retail policy 与阶段约束的协议。`src/agents/audited_teacher_agent.py` 绑定教师输入。`src/guards/ablation.py` 消融预执行规则。 | 新增独立组件版本、内容哈希、共用控制变量和实验矩阵，保留原驱动器的提示协议。 |
| 奖励 | `src/evaluation/{execution_reward,staged_reward_shadow}.py` 处理特定任务的证据账本、缺失信号及标量分数。`src/training/rollout_diagnostics.py` 在反向传播前约束完整 rollout 组。 | 在研究层实现可组合奖励，并保留原作者的规则与版本；不将重评分回填为原始结果。 |
| 信用与训练 | `posttrain/{sft,grpo}.py` 接原有训练器，`src/training/run_posttrain_stage.py` 支持工程 smoke 的 SFT/DPO/GRPO。`posttrain/token_audit.py` 检查监督 token 边界。独立 `mini-agent-rl/` 有实际动作 token、mask、行为 logprob、GRPO 优势、采样 KL 和 checkpoint。 | 保留原更新实现。增加信息量可验证的教师接口、带来源的信用记录和各算法 CPU 级数据/目标适配。 |
| 运行管理 | `contracts/{json_io,provenance,request_ledger}.py` 提供规范哈希、来源、独占写入与计费账本。`evaluation/resumable_store.py` 的 SQLite 针对售后批次。`experiments/` 与 `reports/` 保存大量任务专用 manifest 及结果。 | 保留原批次续跑。新增跨研究实验索引、可核验产物、多随机种子统计、消融对比和复现登记。 |
| 其他目录 | `benchmark_release/` 是独立 GoalBench 发布包，含 domain/agent 注册、事件与评测。`scripts/` 为训练与诊断脚本，`configs/` 管理冻结配置及 rubric，`data/` 提供公开数据，`diagnostics/`、`refine-logs/`、`docs/` 保存诊断和决策记录。忽略目录包含临时输出、私有模型或运行产物。 | 保留独立发布包及依赖边界；不修改既有实验、私有数据或源码快照。 |

## 数字及判定边界

- [冻结 Trial-1 汇总](experiments/20260722_110504_retail_baseline20_trial1_deepseek/baseline_summary.json)记录开发集 20 个有效结果、16 个终局成功、0 个系统失败，agent/user/judge 合计 0.0447107304 美元。任务 16 终局为 1，参考动作只匹配 8/9。参考动作匹配数不能提供每一步的唯一正确标签。
- [合成训练核验](experiments/20260802_posttrain_cloud_run_v1/verification_report.json)的 verified_complete 为 true，适用范围是隔离工程 smoke。[11 月 SFT 决策记录](https://github.com/FrankXIAO0108/PolicyAgent-PostTrain/blob/53a733f214a63eac3ff5218670bfab7eaeb4da02/docs/04_数据治理与后训练/2026-11-07_新SFT训练与评测结果_简历任务交接.md)另外报告真实开发评测，并记录授权评分缺陷。新基础设施的验收不采用这些数字作为新结果。
- 根 pytest 默认只收集 tests/。审计基线含 186 个受 Git 管理的根 test_*.py 文件，子项目各有测试。测试文件数不能推算语句覆盖率。修改前在固定环境运行轨迹、回放、v7 评测和 badcase 的 6 个测试文件，102 passed。数据发布、合并与 guard 消融 3 个测试文件，16 passed、9 个 subtests passed。

## 需要重构的连接点

1. 同一条轨迹在历史 parser、原生模型和投影视图中有不同粒度。适配层应保存原始身份和来源，缺少状态或标签时返回 null，不能靠工具返回成功补齐。
2. 历史 runner 有本机绝对路径，售后比较器限定 baseline/controlled 两种变体；新平台通过配置和独立运行目录消除这些耦合。修改旧 runner 将影响冻结命令，收益小于引入适配器。
3. 数据发布、模型参数合并、采样权重和训练目标有不同信任边界。数据配比器只读可用的训练行，输出采样视图；实验记录保存配置和上游证据，不能自行签发训练资格。
4. 历史费用和 token 在各格式中按角色归集，工具结果也可能含个人资料。新采集采用最小字段，历史导入默认记录身份、引用和可证明的观测。独立申报模型质量需要另行开展有对照的真实实验。

后续模块依赖、阶段验收与边界见 [实施计划](IMPLEMENTATION_PLAN.md)。
