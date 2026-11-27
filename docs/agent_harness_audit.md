# PolicyAgent-PostTrain：Agent Harness 架构审计与渐进重构设计

审计日期：2026-10-07。审计轮为只读分析；随后经授权完成 [Phase 1只读Trace投影](03_执行防护/2026-10-07_Harness_Phase1_Trace投影.md)、[Phase 2公开上下文等价抽取](03_执行防护/2026-10-08_Harness_Phase2_公开上下文.md) 和 [Phase 3执行前后检查等价抽取](03_执行防护/2026-10-08_Harness_Phase3_执行边界.md)。[Phase 4可选旁路首版](03_执行防护/2026-10-08_Harness_Phase4_旁路收尾与训练证据.md)已离线验证；未改变收尾控制行为，精确训练组/已完成更新关联及真实训练验证仍未完成。

## 0. 结论、范围与证据

**项目已经有 Policy-Constrained Agent Harness，缺的是一致的边界与事件契约，不是一个全新的 Agent 框架。** 当前最值得做的是：统一证据视图、显式区分模型提案与宿主动作、将已有执行前后检查整理成可测试接口，最后才考虑缩减多条运行循环的重复代码。

需要先纠正三个前提：

1. 轨迹并非只有 messages。Session 已记录模型请求、原始提案、控制器事件、执行前后状态和终止原因；RL 有单独的状态证据 sidecar；工单有 SQLite 审计链。问题是格式与关联方法不同。见 [runtime.py](../agent/runtime.py) `Session.record`、[retail_agentic_env.py](../src/rl/retail_agentic_env.py) `_persist_rollout`、[storage.py](../agent/cases/storage.py) `Database.audit`。
2. 最终状态与告知不是完全没有校验。受控写操作有预期订单比对、公开读回、宿主生成的回执；自由文本的完整语义仍常为 REVIEW。见 [stateful.py](../agent/stateful.py) `_observe`、[aftersales.py](../agent/aftersales.py) `write_receipt`、[communication.py](../evaluation/communication.py) `coverage`。
3. `finish_turn()` 不应同时成为隐藏任务成功判定器。运行调度只能依赖公开观察及宿主合法持有的业务证据；benchmark 的隐藏目标、参考动作和答案留给外部 Evaluator。现有 [goalbench_next/contracts.py](../benchmark_release/goalbench_next/contracts.py) `Observation` 已体现这一边界，应复用思想。

### 审计快照

- 主仓库 HEAD：`bce2676da76969011d8651effe995366c4ce8fa2`；工作区有前轮 RAG/MCP 及其他既存改动，全部保留，未提交或推送。
- tau2 固定版本：`58e5e1ace69302e6982d27014569c03e0ffccdd2`，独立 checkout `D:/tau2-bench`。
- Pi 参考 commit：`b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae`；该 commit 的 `packages/agent/package.json` 为 `1.0.4`。这是源码快照，不宣称为某个已发布 npm 包的完整复现。
- 本次复核的全仓非忽略文件清单扫描：3444 文件；主要 Python 包及测试、benchmark 的 AST/符号/哈希索引：496 文件。**这不是“逐行审阅全部 496 文件”的声明**。下文结论来自关键执行链的函数体、调用方、测试及原始产物；模型权重和全部历史轨迹没有逐字阅读。
- 索引与运行证据：`output/harness_architecture_audit_20261007/source_inventory.json`、`git_status_before.txt`、`tests.txt`。Pi 源码只读缓存：`output/harness_audit_pi_b30a6dd/`。这些 output 路径本地忽略，不作为新运行时依赖。
- 复核证据另存 `output/harness_architecture_recheck_20261007/`：新文件索引、真实轨迹适配反例、283 项测试 XML、修改前报告副本及源码未变核验。原审计产物没有覆盖。Pi 四个指定核心文件已通过只读 HTTPS 获取固定提交内容，SHA-256 与缓存逐一一致；不把浮动 main 与该快照混用。
- 本轮没有改业务代码、配置、数据划分、训练或 Reward；只有本报告与忽略的审计产物。

适用约束已读：根 AGENTS.md、易错提醒、README、迁移背景；README 只作导航，不作实现证据。

## 1. 当前项目真实架构

系统不是一条统一循环，而是几条用途不同的执行链。

```mermaid
flowchart TD
    U[真人输入 / 场景用户模拟器] --> D[CLI / run_dialogue / GoalBench episode]
    D --> S[Session.turn]
    S --> A[PolicyAgent / AftersalesAgent / StatefulRetailAgent]
    A --> C[观察状态 + 方案与授权控制]
    A --> P[公开上下文投影 + proposer]
    P --> M[API / 本地 checkpoint / 协议适配]
    M --> R[原始模型提案]
    R --> C
    C --> Q[宿主展示方案 / 等待用户确认]
    Q --> U
    C --> X[Session.execute: 绑定、预查、预算]
    X --> T[本地 tau2 / RetailBusiness / MCP]
    T --> W[实际 RetailDB]
    T --> O[工具返回 + 公开读回]
    O --> S
    S --> H[宿主回执或模型文本]
    H --> D
    S -.记录.-> E[episode + model_calls + events + executions]
    W -.仅取证.-> E
    E --> V[Verifier / 外部状态与回复评测 / 重放]
    V --> B[badcase + 待审数据]
```

这个图不是“每轮都调用模型”。已有方案收到精确确认、接收写返回、人工交接回执时，控制器可直接输出工具调用或文本。[stateful.py](../agent/stateful.py) `_generate_next_message`；[aftersales.py](../agent/aftersales.py) `_generate_next_message`。

另外三条链必须单列：

```text
原生 tau2 实验：tau2 runner / Orchestrator
    → LLMAgent 或注册的 Guarded/Teacher Agent → tau2 Environment → 官方 evaluator

GRPO：run_retail_agentic_grpo → TRL trainer 的生成/工具循环
    → RetailAgenticEnvironment 公共工具 / respond_to_user → tau2 Environment / 用户模拟器
    → get_reward → programmatic/staged/hybrid score → 一个 trajectory scalar → GRPO

持续工单：HTTP/CaseAgent.turn → CaseService → SQLite + 仿真商家
    ← 异步事件/人工结果/对账 → 工单状态与宿主通知
```

依据：[训练入口](../src/training/run_retail_agentic_grpo.py) `run`、[RL 环境](../src/rl/retail_agentic_env.py) `RetailAgenticEnvironment`、[工单对话](../agent/cases/dialogue.py) `CaseAgent.turn`、[工单服务](../agent/cases/service.py) `CaseService`。工单世界不等于 tau2 RetailDB；不可为了统一类名合并其政策和业务状态机。

### 1.1 文件与符号地图

| 职责 | 真实位置与关键符号 | 当前作用 |
|---|---|---|
| 交互循环 | [agent/cli.py](../agent/cli.py) `_interactive_loop`；[dialogue.py](../agent/dialogue.py) `run_dialogue` | 驱动 user→turn→execute→turn；文本后等待用户 |
| 控制与执行 | [runtime.py](../agent/runtime.py) `Session.turn/execute/record/checkpoint/restore` | 预算、实际调用、预查读回、故障探针、保存 |
| 会话状态 | [stateful.py](../agent/stateful.py) `WritePlan/StatefulRetailState` | 用户/订单/商品缓存、计划版本、确认位置、锁定订单、issued_calls |
| 动作控制 | 同文件 `_generate_next_message/_preview/_observe/_issue`；[aftersales.py](../agent/aftersales.py) `AftersalesAgent` | schema、授权、查前置事实、返还业务回执 |
| 模型调用 | [runtime.py](../agent/runtime.py) `_single_propose`；[api_backend.py](../agent/api_backend.py) `DeepSeekProposer._request`；[local_backend.py](../agent/local_backend.py) `LocalCheckpointProposer` | 独立 proposer 注入；捕获实际请求/输出/receipt |
| 模型协议 | [local_backend.py](../agent/local_backend.py) `chat_messages/parse_completion`；[protocol_adapter.py](../agent/protocol_adapter.py) `render_history/CheckpointProtocolAdapter` | 消息转 wire；respond_to_user 显式转换；不复现历史训练提示词 |
| 工具注册/schema | tau2 `environment/toolkit.py:ToolKitBase.get_tools`、`environment/tool.py:Tool.openai_schema`；[MCP business](../agent/mcp_retail/business.py) `schemas`；[CaseTool](../agent/cases/dialogue.py) | 原生函数参数推导；MCP传输字段；工单独立声明 |
| 工具权限/业务能力 | [write_contract.py](../agent/write_contract.py) `READ_TOOLS/SUPPORTED_WRITES`；`AftersalesAgent.supported_writes` | 只开放部分上游动作；换货不在当前受控写集合 |
| 政策 | 固定 tau2 `data/tau2/domains/retail/policy.md`；[corpus.py](../agent/policy/corpus.py) `corpus/applicability`；[cases/policy.py](../agent/cases/policy.py) `eligibility` | 原生条款/检索；项目合成工单规则分域 |
| 确定性业务检查 | [write_contract.py](../agent/write_contract.py) `preview_write/order_matches`；[aftersales.py](../agent/aftersales.py) `preview_aftersales` | 用已观察事实构造预期修改；不是外部任务打分 |
| 实际状态 | tau2 `RetailTools.db/RetailDB`；[MCP business](../agent/mcp_retail/business.py) `_call/snapshot`；[工单 backend](../agent/cases/backend.py) | 世界状态不由模型文本定义 |
| 轨迹 | `Session.record`；[RL环境](../src/rl/retail_agentic_env.py) `_persist_rollout`；[contracts/episode.py](../contracts/episode.py) `EpisodeEvidence` | 原始格式与统一证据包装并存 |
| 终止 | `Session.stop_reason`；CLI、GoalBench `episode`；RL `_require_open_episode/respond_to_user/get_reward` | 回合结束、用户停止、预算、结果成功分层但未统一 |
| Verifier | [policy_grounding_v2.py](../src/verifiers/policy_grounding_v2.py) `verify_trajectory`；[retail_predicates.py](../src/evaluation/retail_predicates.py) `evaluate_retail_predicate` | 轨迹政策诊断、参数化证据谓词；`v6_verifier.py` 是另一旧入口，不应凭文件名当统一最新版 |
| Reward | [retail_agentic_env.py](../src/rl/retail_agentic_env.py) `_calculate_programmatic_reward`；[staged_reward_shadow.py](../src/evaluation/staged_reward_shadow.py) `score_rollout`；[task44_hybrid_reward.py](../src/evaluation/task44_hybrid_reward.py) `hybrid_score` | 多种冻结配置下标量聚合，部分语义提取可选 |
| Evaluation | [strict_task_evaluator.py](../src/evaluation/strict_task_evaluator.py) `aggregate_strict_task_evaluation`；[evaluation/aftersales.py](../evaluation/aftersales.py)；[goalbench/scoring.py](../benchmark_release/goalbench/scoring.py) `score`；[policy_scoring.py](../evaluation/policy_scoring.py) | 独立口径，不统一成一个 reward==1 |
| SFT | [posttrain/decisions.py](../posttrain/decisions.py) `export_decisions`；[policy_decisions.py](../posttrain/policy_decisions.py) `export`；[run_teacher_sft.py](../src/training/run_teacher_sft.py) `build_chat/tokenize_row` | 原始模型决策目标、mask、release gate；不是所有 assistant 文本都可监督 |
| 教师/修正数据 | [teacher_candidate_decision_builder.py](../src/training/teacher_candidate_decision_builder.py) `build_teacher_candidate_decisions`；[sft_decision_builder.py](../src/training/sft_decision_builder.py) `build_sft_decisions` | 人审、修正、来源与划分门禁 |
| Preference | [sft_residual_review.py](../src/evaluation/sft_residual_review.py) `build_preference_review_packet` | 真实配对待审包；`preference_or_rl_release_allowed=false`，不是自动可用偏好金标 |
| GRPO样本 | [run_retail_agentic_grpo.py](../src/training/run_retail_agentic_grpo.py) `build_dataset/run`；RL `reset/respond_to_user/_persist_rollout` | 冻结opening作为输入，训练中在线生成轨迹；不是直接把SFT JSON当GRPO completion |
| 可复现/费用 | [provenance.py](../contracts/provenance.py) `provenance`；[request_ledger.py](../contracts/request_ledger.py) `RequestLedger` | 源码/配置绑定与持久请求账本 |

`src/agents/aftersales_agent.py`、`src/harness/aftersales_runtime.py` 为兼容别名，不是另一个需要合并的实现。`posttrain/sft.py`、`posttrain/grpo.py` 是既有训练入口的薄封装。

## 2. 当前 Agent Loop：按实际时序

1. 驱动器将真人/模拟用户消息交给 `Session.turn`；检查 step budget，记录 incoming。
2. Agent `_observe` 消费且绑定已发工具返回，更新公开事实；失败读取会失效旧缓存；未知写入锁住订单。
3. 若存在待确认方案，只有紧邻该方案、真实 UserMessage 的精确确认才生效。再次 `_preview`，不一致则 SUPERSEDED。非确认的新输入会使旧方案失效。
4. 没有控制器直接路径时才调用 proposer。PolicyAgent 额外把已观察事实和政策证据投影到模型上下文；协议适配可能再转换 wire message。`Session.model_calls` 与 backend receipt 保存两个层次。
5. 模型动作经过工具能力检查、schema校验、身份字段来源验证、preview。写提案先展示，不直接执行；已有确定性前置查询可由宿主替换模型调用。
6. `Session.execute` 再检查 issued call 完整绑定与重复执行，读取最新订单；额外价格/付款重查仅在 `reliability_harness=True` 且为商品修改时运行，然后执行本地或 MCP 工具。它不是所有动作默认拥有的原子金融校验。
7. 规范化读取返回；成功写操作做公开 readback。Agent `_observe` 对照批准的 expected_order，随后宿主输出 write_receipt，或 UNKNOWN回执。
8. 驱动器决定下一条用户输入、预算退出或场景结束；`record` 明示 `turn_end_is_task_success=false`。注意 `Session.record(reason)` 只生成记录，不将 reason 写入 `self.stop_reason`；`run_dialogue` 的 `/stop` 是驱动器退出约定，不是 Session 已具有不可逆用户终止状态。外部评测随后独立检查任务、轨迹和状态。

代码锚点：`Session.turn:163`、`execute:179`、`record:324`；`StatefulRetailAgent._observe:106`、`_generate_next_message:217`；`AftersalesAgent._generate_next_message:177`。行号针对本次 dirty 快照，后续以函数名为准。

## 3. Pi 的可借鉴设计与限制

参考固定 commit 的 [agent-loop.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/agent/src/agent-loop.ts)、[agent.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/agent/src/agent.ts)、[types.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/agent/src/types.ts)、[README](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/agent/README.md)，以源码为准。

- `runLoop` 调度模型、工具、队列与回合收尾；Agent 类负责状态、订阅与取消。`finishTurn` 可要求 continue/end，但 error/aborted 仍硬退出；它本身没有业务成功判据。
- 内部用 AgentMessage；`streamAssistantResponse` 依次执行 `transformContext`、`convertToLlm`、provider调用。前者改上下文视图，后者做协议转换，不等于改原始证据。
- `prepareToolCall` 先解析并验证工具参数，再调用 beforeToolCall；被拦动作转成错误工具结果。`afterToolCall` 可覆盖返回视图，不提供支付事务或业务幂等保证。
- 默认可并行；工具声明 sequential 可使该批串行。并行分支先逐个准备，再并发执行，不是“后一个 preflight 能看见前一个写入结果”。Retail 的授权/版本条件不能直接套用此模式。
- 即使 sequential，低层循环也先收集整批工具结果、再追加到 `currentContext.messages`；不能只靠 hook 的消息数组推断业务最新状态。串行顺序与执行前公开读回是两个不同保障。
- EventStream 是生命周期传递机制，不自动成为可重放、持久、适合训练的轨迹。模型输出截断时，当前源码会拒绝其中的工具调用。

还需区分三个容易误搬的语义：低层 `agentLoop` 的异步事件消费者不构成工具执行前屏障，`Agent.subscribe` 的 awaited listener 才有该屏障；`steer()` 会等当前回合的工具执行完再注入，不等于立即撤销已授权写入；`terminate` 是批次调度提示，只有所有已完成结果都带该提示才提前结束，不是单个工具成功就判任务成功。`AgentToolResult` 的模型可见 `content` 与机器使用的 `details/structuredContent` 也不应合并为同一条原始证据。

Coding Agent 的具体补充也已查看：[agent-session.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/coding-agent/src/core/agent-session.ts) `_installAgentToolHooks/_handleAgentEvent` 将扩展事件、会话保存接到核心；[messages.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/coding-agent/src/core/messages.ts) 转换或过滤自定义消息；[session-manager.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/coding-agent/src/core/session-manager.ts) 用 entry id/parentId 保存分支与上下文投影；[compaction.ts](https://github.com/earendil-works/pi/blob/b30a6dd779340f7bc2f3ffa60f4c0a5f914ba9ae/packages/coding-agent/src/core/compaction/compaction.ts) 管理裁剪边界和摘要；工具目录提供具体工具工厂。

这些实现说明“循环、消息投影、事件与持久化可分开”，不意味着本项目需要引入 TypeScript、Pi依赖、会话树、通用扩展总线或自动LLM压缩。Pi 为 MIT；本次只参考设计与链接，不复制实现。

## 4. Pi → PolicyAgent 对照

| Pi概念 | 当前对应物 | 当前问题 | 是否引入 / 推荐 |
|---|---|---|---|
| AgentLoop | Session＋dialogue/CLI；独立CaseAgent/TRL循环 | “一次turn”与“完整episode”分散 | 保留Session；先写明调度契约，不新造总框架 |
| AgentMessage | tau2消息＋events/plans/receipts | 控制器话术和模型话术均是assistant，靠额外证据辨认 | 引入事件origin及引用；**KEEP AS IS**：tau2消息类型 |
| transformContext | PolicyAgent.propose、Session._with_feedback、CaseAgent上下文 | 多处投影、无统一输入视图版本 | 提取纯公共上下文构建边界，默认字节等价；暂不摘要 |
| convertToLlm | chat_messages、render_history、CheckpointProtocolAdapter | 转换分层存在，导出必须知道实际输入层 | **KEEP AS IS**，补native/adapter/provider三层引用 |
| beforeToolCall | _preview/_issue＋Session.execute precheck＋MCP授权 | 多层检查缺公共Decision；不可删除服务端复核 | 整理proposal/commit两个阶段的结果，保留防御层级 |
| afterToolCall | validate_read_response、readback、_observe、MCP验证 | 原始、规范化、公开返回语义分散 | 返回结构化执行观察；原始返回不可被新视图覆盖 |
| finishTurn | CLI停止、用户模拟器、completion、工单状态 | 缺公开可解释的调度结果；任务成功外部判定 | 新增薄调度Decision，先shadow；不要连接隐藏答案 |
| ToolResult | ToolMessage＋backend_execution＋状态快照 | error布尔不足以表达未执行、已知失败与结果未知 | 新视图区分NOT_EXECUTED/SUCCEEDED/FAILED/UNKNOWN及证据位置；兼容旧ToolMessage |
| EventStream | Session JSONL、events、SQLite journal、GoalBench trace | 多种局部索引，无统一因果ID | 先统一落盘事件，不引异步总线/流式UI |
| Session | StatefulRetailState、checkpoint、CaseService | 当前PolicyAgent/RAG/MCP标准入口禁用旧恢复；通用Session尚无环境transport能力协商；工单与对话生命周期不同 | **KEEP AS IS**：保留入口拒绝；不能扩大为所有MCP组合都已受保护 |
| Trace | episode-v1、rollout-v2、EpisodeEvidence、GoalBench | 尚无共同原子事件；离线结论容易混同运行控制 | 只读适配＋附加事件视图，不覆写原轨迹 |
| tool parallelism | 受控Retail一轮一个工具；Case允许两读但循环执行 | 顺序承载授权、方案、状态语义 | **KEEP AS IS**：默认串行 |
| abort/terminate | 超时、stop_reason、预算、UNKNOWN锁、API账本 | 尚无统一取消接口；取消不保证业务未执行 | 统一reason/执行状态记录，暂不增加并发执行 |

当前还已有 [goalbench_next/contracts.py](../benchmark_release/goalbench_next/contracts.py) `AgentAdapter/Observation/Environment/DomainPlugin` 和 [kernel.py](../benchmark_release/goalbench_next/kernel.py) `execute/score`。它是 benchmark 内核候选，不是生产Harness；本轮RAG比较用的是旧 `goalbench`（见 [policy_suite.py](../evaluation/policy_suite.py) `goalbench`）。后续做外部接线时优先复用其公开观察边界，不再造第三个 benchmark kernel。

实际接线还应分三种：旧 `goalbench.adapters.session` 默认使用冻结 `_vendor` 的 Session；[policy_benchmark.py](../evaluation/policy_benchmark.py) `run` 显式替换该 factory 为当前 Session，并继续使用 v1 episode/scorer，属于另行绑定来源的组合运行；`goalbench_next` 的 `RetailControllerAdapter` 仅桥接 vendor AftersalesAgent，不继承旧 Session 的 precheck/readback。不能将候选 kernel 的可运行性当作当前 Agent 的等价替换证据。

## 5. 当前架构问题：事实、影响与优先级

| 编号 | 已核实事实与依据 | 影响与推荐 |
|---|---|---|
| H1 高 | RL `_call_tool` 计算 `evaluate_retail_actions` 并保存findings，随后直接 `environment.get_response`；不经过Session授权 | 线上 ENFORCE 与训练 AUDIT 不是同一系统。首先在manifest/trace标模式；不能把加拦截后的系统成绩归因于模型 |
| H2 高 | [posttrain/data.py](../posttrain/data.py) `export_candidate` 给所有assistant消息loss_mask=1；较新的decisions导出器只保留原始模型目标 | 旧待审整轨迹包含宿主确认/回执的风险。已有release=false缓解发布风险，但新工作应默认decision导出；不能直接删旧入口或改历史样本 |
| H3 高 | `Session.execute` 同时承担授权执行绑定、预查、fault注入、预算、调用、回读、观测与记录 | 不能安全地通过简单改函数名抽出hooks。先事件投影，再把现有分支移动为私有纯函数并做等价回归 |
| H4 中 | `_generate_next_message` 混合状态观察、确认处理、模型调用、schema、方案及回复；Aftersales又有raw提案转换 | 新类继续叠加会扩大隐式顺序依赖。优先显式阶段与origin；不立即拆十个组件 |
| H5 中 | PolicyAgent._preview检查存在与事实哈希匹配的适用检索证据；具体资格仍靠preview函数 | 检索“有条款”不等于所有限制都覆盖；不能把命中当许可。维持规则执行权，增加检索覆盖的独立诊断 |
| H6 中 | `preview_write/preview_aftersales` 同时检查身份/归属、政策资格、参数、并构造expected_order；MCP复用这些函数 | 是耦合点，但不等于业务控制错误。先输出分项reason/evidence，不复制两套规则；服务端重新校验仍必要 |
| H7 中 | 自由模型文本在常规TEXT路径可以返回；确定性`coverage`只识别部分明确错误及绑定模板 | “Final Claim/State完全解决”不成立；把REVIEW保留给外部语义评审。finish_turn不可把未知语义强判PASS |
| H8 中 | `Session._event` 是简单追加JSONL，execution在调用结束后记录；state.events最终保存；MCP/工单另有事务日志 | 未形成全局event_id/causal引用，进程中断可能只留下模型提案而缺业务结果。先补dispatch/settle事件；UNKNOWN不得反推未执行 |
| H9 中 | Session抓完整DB快照做取证；业务判断主要通过公开订单读取；MCP另外事务校验原生状态 | 函数拥有全DB对象不代表已泄露，但未来build_context不能直接序列化Session。区分控制面、模型公开面、离线评测面 |
| H10 中 | `score_rollout` 同文件计算过程组件、惩罚、cap和终局组合；RL env又负责环境、对话、诊断、reward与落盘 | Reward/Verifier逻辑组织确有混合。首轮不动冻结数学；以后分离fact/decision与scalar reduction，数值逐条严格对照 |
| H11 中 | `one_to_one_action_progress` 及部分 staged规则匹配required动作；GoalBench则组合目标/状态/时序 | 不宜统一成单一golden path，也不能立刻删除上游动作口径。保留官方分数，新增路径无关约束作为独立轴 |
| H12 低 | API与checkpoint已有finish_reason拒绝截断、无自动写重试、请求ledger；MCP明确不同执行状态 | **KEEP AS IS**，无需为引入Pi重新实现这些基础能力 |
| H13 高 | [evidence_adapter.py](../evaluation/evidence_adapter.py) `adapt_source:273–284` 对stateful覆盖model、无条件标ENFORCE，并忽略record原生run_id；[batch.py](../evaluation/batch.py)/[admission.py](../evaluation/admission.py) 对baseline也走此分支 | 已在真实baseline文件复现OFF→ENFORCE、模型→UNKNOWN。Phase 1先修新格式映射的身份真实性；旧case_id不能批量覆盖迁移 |
| H14 中 | [cases/dialogue.py](../agent/cases/dialogue.py) `CaseAgent.turn:97` 持久tool_result只写name/error，call_id仅在临时ToolMessage中 | 重名调用或中断时不能只按工具名称配对。历史关联缺证据则UNKNOWN；新运行需显式持久化调用ID |
| H15 中 | `Session.record` 不改变运行终止状态；driver的/stop与RL `_require_open_episode`是不同生命周期实现 | 新finish_turn先shadow说明归属；真正统一停止边界是独立行为修复，不能夹带进“等价抽取” |

H13 的只读实证：`output/aftersales_dev_20261003_v1/changed_items.baseline.json` 原始 `variant=baseline / guard_mode=OFF / model=offline-probe`，适配结果为 `ENFORCE / UNKNOWN`，原生run_id被文件哈希派生ID取代。证据见 `output/harness_architecture_recheck_20261007/probes.json`。这影响后续分组与归因，但不等于原始轨迹已被修改；本轮没有修业务代码或改真实池。

逐项回答指定检查：policy确实进入prompt，这是基线与模型指导，不应删；权限和业务policy在preview内混合，值得澄清输出；reward和规则判断在训练env/staged scorer内混合，迁移需冻结数值；Final Claim/State有部分检查；轨迹已有结构；pre/post保护已存在，只是没有统一hook接口。依据分别见上表H3/H5/H6/H7/H8/H10。

## 6. Harness / Environment / Policy / Verifier / Reward 边界

| 层 | 拥有的职责 | 不应拥有的职责 | 当前边界判断 |
|---|---|---|---|
| Model | 基于公开上下文生成提案 | 写授权、真状态、评分结论 | proposer可注入，边界基本清晰 |
| Harness | 调度、预算、协议、确认、合法执行、恢复、公共上下文 | 隐藏任务目标、独立gold、训练reward反向指导当前动作 | Session已具备，内部职责集中 |
| Policy | 版本条款、允许条件、规则解释依据 | 库存/到账事实的猜测 | corpus与preview分离但缺统一证据关联 |
| Tool | schema、调用参数、错误返回协议 | 自证用户授权、替代整个案件结局 | schema较清楚；服务端授权需继续保留 |
| Environment | 原生世界转移/可观察读取 | 把Agent文字视为状态；把可调用当政策允许 | tau2固定，Case另域；RL类名下混有训练评分 |
| Context | 公开历史、事实/政策证据投影、实际wire输入 | 原始全DB、隐藏答案、未来用户事件 | 多套投影需审计，不需要另造Memory服务 |
| Trajectory | 原始事件、来源、因果及可重放引用 | 自带默认PASS标签 | 已有多格式；EpisodeEvidence是包装契约，不是通用事件流 |
| Verifier | 证据→分项判断，支持UNKNOWN/REVIEW | 修改环境、替用户确认、自动生成ground truth | 可共享纯谓词；共享代码不能当独立人审金标 |
| Reward | 已有证据/判断→冻结标量，记录composition版本 | 在模型上下文泄露参考答案；冒充过程级advantage | `get_reward`为训练接口，语义应继续独立版本化 |
| Evaluator | 外部任务结果、完整轨迹、成本、分母 | 向当前Agent输送隐藏目标或直接充当控制器 | GoalBench/strict evaluator已可分开；保持 |

“隐藏目标不进入 Agent”不等于“只有 Evaluator 可持有目标”。[goalbench_next/events.py](../benchmark_release/goalbench_next/events.py) 的 `ScenarioUser` 合法持有目标来生成用户回复；世界初始化和外部评测也需要它。限制的是 Agent 的公开 Observation、上下文与模型请求，不能把用户模拟器所需隐藏任务信息直接传入 Harness 的模型公开面。

共享纯规则是允许的。例如 [policy_grounding_v2.py](../src/verifiers/policy_grounding_v2.py) 重放runtime-safe Guard，不等于把Harness当Verifier。但评测若只检查控制器自己的`RESULT_VERIFIED`，会形成自证；仍需独立state delta、参数、授权时序、原始提案和回复证据。[retail_predicates.py](../src/evaluation/retail_predicates.py)、[GoalBench score](../benchmark_release/goalbench/scoring.py) 提供了这一方向。

### Reward 与 credit assignment

`get_reward() -> float`，staged/hybrid最终仍将分项合为trajectory标量；`GRPOTrainer(...reward_funcs=[], environment_factory=RetailAgenticEnvironment)` 使用该环境接口。`summarize_sequential_reward_groups` 计算组内标量标准化。**这不是每个动作拥有独立 advantage 的过程级训练**。记录动作证据可辅助归因，不会自动改变TRL优化目标。[训练入口](../src/training/run_retail_agentic_grpo.py)、[staged scorer](../src/evaluation/staged_reward_shadow.py)。

不能为“统一Harness”把线上拦截后的动作或宿主回执当作模型成功：保留 `raw_proposal`、`intervention`、`executed_action`、`delivered_response` 四层；训练时若ENFORCE，需另立实验协议，单独衡量模型原始违规与系统拦截成功，保持AUDIT历史实验不变。

### 训练证据还有三项硬边界

- **环境轨迹不等于模型轨迹。** RL `_persist_rollout:1600` 从环境 `_messages` 保存宿主greeting、还原后的assistant/user及重编号 `rl-tool-*`；成功telemetry主要是token计数和停止信息。完整 `trainer_messages` 与token IDs在 `rollout_diagnostics.py:1532–1543` 的transport-invalid隔离路径才显式保存；纯采样另有sampling_groups。不能从成功raw反向伪造原始prompt、completion、模型call_id或最后非工具终止文本。
- **组和更新关联不是全部原生落盘。** `rollout_group_index` 实际是 `_generate` 调用索引，单次可能含多个reward组；[accumulation_contract.py](../src/training/accumulation_contract.py) 验证microstep/fresh-rollout计数，但raw/sidecar尚无原生group/sample/update ID。`evidence_sha256`绑定内容，不保证多次相同内容出现的occurrence唯一。旧数据只能有依据地作派生关联，新运行才可完整补原生ID。
- **评分sidecar不等于独立复评。** `_persist_rollout:1643` 的 `terminal_evaluator` 从本次reward_payload复制而来；应标为训练时评分证据。独立严格评测须有独立运行与被评轨迹绑定，不能把同一份评分换字段名算作第二份验证。

## 7. 推荐目标架构与三个接口

**暂不新增 `PolicyAgentHarness` 大类。把它作为 Session＋受控Agent＋执行适配器的逻辑名称即可。** 新接口先用于结构化表达现有检查，避免再增加一层只转发调用的包装。

```text
Driver（真人/模拟用户；分别拥有等待策略）
  → Session（调度/预算/trace）
      → public_context → existing model/protocol adapter → RawProposal
      → before_tool_call(PROPOSE) → 需要信息 / 拦截 / 展示待确认方案
      → 真用户确认 → before_tool_call(COMMIT) → 授权绑定与最新事实
      → Local/MCP executor（服务端仍复核，返回原始receipt）
      → after_tool_call → typed ExecutionObservation + existing state transition
      → finish_turn → CONTINUE / WAIT_USER / HANDOFF / STOP
  → immutable evidence → external Verifier/Evaluator → optional Reward projection
```

### 7.1 before_tool_call：两阶段，不能只调用一次

建议契约（设计，不是本轮已实现代码）：

```python
before_tool_call(phase, proposal, public_facts, capability_set,
                 policy_evidence, consent_record, execution_history) -> GateDecision
# phase: PROPOSE | COMMIT
# decision: ALLOW | NEED_FACTS | NEED_CONFIRMATION | BLOCK | UNKNOWN
# fields: reason_codes, evidence_refs, normalized_arguments_hash,
#         plan_version, rule_version, checks{schema,identity,scope,policy,consent}
```

不传完整benchmark Task；只传允许公开的信息。不用 `authorized: bool`。PROPOSE检查schema、允许能力、身份/归属、当前资格与范围，产生方案；COMMIT绑定真实确认、参数/订单/政策版本并预查最新事实。MCP仍在事务边界复核签名和状态，防止确认到执行之间变化。规范化不得悄悄扩大参数；变动需新方案。复用 `preview_*`、`is_exact_confirmation`、`WritePlan`，不要复制规则。

对被拦的模型提案，首阶段只生成内部GateDecision，并保持现有对用户文本；不能直接在旧消息序列里凭空塞ToolMessage，否则会破坏已绑定call_id与训练协议。以后如要给模型结构化拒绝，需建立真实proposal→result关联及独立协议版本。

### 7.2 after_tool_call：事实观察与运行核验，不是最终评分

```python
after_tool_call(call_ref, raw_return, public_readback, approved_plan,
                execution_receipt) -> ExecutionObservation
# execution_state: NOT_EXECUTED | SUCCEEDED | FAILED | UNKNOWN
# native_invoked, receipt_reused, normalized_result_ref,
# expected_transition_check, observed_state_refs, reason_codes
```

先保存原始返回，再规范化，最后对批准修改与公开读回做比对；不得因hook改了文本就覆盖原始receipt。全DB delta供离线审计，模型仅见授权范围内事实。SUCCEEDED意味着该操作已核验，不意味着整个售后案件结束。超时/取消只表示未取得确定结果，未有证据时保留UNKNOWN；禁止blind retry。现有Session单会话调用与MCP事务回执提供不同级别的保障，不能统称分布式exactly-once。

FAILED只用于已有证据确认的失败结果；不得仅凭ToolMessage.error推断写入未发生。NOT_EXECUTED须有未dispatch/执行前阻断证据。`underlying_result`、`transport_result`、规范化的`result`、附加recovery feedback和读回证据分别保留，不能只留下最终给模型的文本。

### 7.3 finish_turn：调度与告知条件，不读取隐藏task success

```python
finish_turn(public_session_state, outstanding_intents, latest_observation,
            delivered_response, budget_state) -> TurnDecision
# next: CONTINUE | WAIT_USER | HANDOFF | STOP
# stop_reason, unresolved_intents, pending_writes, claim_check
# task_success: NOT_EVALUATED（外部Evaluator另出结果）
```

- 有待确认/缺材料：WAIT_USER，不当作失败或成功。
- 有UNKNOWN写入：仅允许查询/对账/转人工；不能自动生成重复写动作。
- 宿主模板可绑定状态判事实一致；自由语义不确定则REVIEW。第一阶段shadow记录，不根据新语义规则改现有回复。
- 需要继续的合法公开动作且预算允许：CONTINUE；用户主动结束、人工接管或预算到达：明确STOP原因。
- 不允许无限“再想一轮”直到评测成功；任何自动续跑是行为变化，要单独版本与预算。CaseService案件完成由异步业务事件决定，不能与当前对话turn合并。

## 8. 最小 Trace Schema 与兼容策略

不改写 `aftersales-episode-v1` / `retail-agentic-rollout-v2`。新增只读派生文件 `harness.trace.v1.jsonl`；之后的新运行再增量产生同格式事件。复用 `EvidenceRef` 的文件完整性契约和 `canonical_json_sha256`，无需新存储服务。`EpisodeEvidence` 保留为旧候选包装：它限定三种source_format并要求messages/findings，不能将工单审计、GoalBench任意记录强行标成stateful以通过校验。

现有 `EvidenceRef(extra="forbid")` 不接受pointer字段；本次实际校验会抛ValidationError。因此新增小型 `TraceRef(file: EvidenceRef, pointer: str | null, jsonl_line: int | null)`，组合而不扩改旧schema。引用的origin与visibility分开：同一个ENVIRONMENT来源可能包含公开工具结果或私有全DB。Context只消费已验证的public projection，不能直接消费完整Trace。

### 8.1 最小 envelope（示例为设计示意，不是运行数据）

```json
{
  "schema_version": "policy-harness-event-v1",
  "episode_id": "<existing id>",
  "run_id": "<existing or explicitly derived run id>",
  "seq": 7,
  "event_id": "<run id>:<episode id>:7",
  "kind": "tool_result",
  "origin": "ENVIRONMENT",
  "visibility": "RUNTIME_PRIVATE",
  "caused_by": ["<dispatch event id>"],
  "time": null,
  "payload": {
    "call_id": "<native call id>",
    "execution_state": "UNKNOWN",
    "raw_result_ref": "<source ref>",
    "public_result_ref": "<source ref>"
  },
  "source_refs": [{"file": {"path": "episode.json", "sha256": "<actual file hash>", "role": "RAW", "record_index": null}, "pointer": "/executions/0", "jsonl_line": null}],
  "derived": true
}
```

episode级manifest保存task/split、agent/guard_mode、模型/采样、tool/schema/policy/source版本、输入文件哈希；无需每事件重复。采不到时间就null；缺动作顺序时不可编造全序。历史转换的seq只是派生视图排序，另标`ordering=DERIVED_PARTIAL`；新原生seq才是实际追加顺序。指针基于只读原件，不能在迁移时重排原messages后继续复用旧索引。

`visibility`至少区分 `MODEL_PUBLIC / RUNTIME_PRIVATE / EVALUATION_PRIVATE`；混合载荷默认私有，公开字段另作绑定视图。run/episode原生身份与manifest冲突必须报错，无原生身份才显式派生；哈希引用不替代调用occurrence身份。group/sample/update可在manifest中保存明确映射；无对应证据保持null及缺失原因。Session.model_calls与GoalBench trace.audit的重复拷贝归并引用同一事件，不能重复累计模型调用和token。

### 8.2 事件类型与来源

| kind | 记录内容 | 当前可取来源 / 限制 |
|---|---|---|
| user_input / intent_update | 原始输入、结构化目标、修订依据 | messages；/goal明确意图；自由文本不伪造确定性标签 |
| model_request / model_proposal | 实际输入与原始输出引用、usage、finish_reason | model_calls、backend_receipt；适配前后分别绑定 |
| policy_evidence | 条款ID/版本/来源、适用事实哈希 | PolicyState.policy_evidence；合成/原生域区分 |
| policy_decision / consent | 分项许可、绑定方案/用户消息、reason | state.events/plans；不要命名为独立Verifier PASS |
| tool_dispatch / tool_result | exact arguments、call_id、执行状态、raw/public结果 | executions＋MCP records；旧无dispatch时间则UNKNOWN |
| state_delta | before/after引用、改动路径、可观察范围 | Session snapshots；RL evidence sidecar；不能暴露给模型 |
| host_intervention / response | 模型原提案、宿主改写/补查询/回执 | raw_model_proposal/controller_input/returned；禁止全算MODEL |
| turn_decision / terminal | 调度原因、pending/unknown、未解诉求 | completion＋driver stop；案件终局另记 |
| verifier_result | check_id、版本、PASS/FAIL/REVIEW/ERROR及证据 | 外部评分sidecar；origin=VERIFIER |
| reward_component | rule/spec版本、分项值、最终scalar引用 | RL reward sidecar；origin=REWARD；不反馈当前上下文 |

`AssistantReasoning` 不设必填。可记录模型实际公开提供的简短 rationale 或供应商已返回内容的受控引用；不能补写一段“思维链”冒充模型真实推理，也不默认作为SFT目标。公共action和事实依据足以支持本轮工程归因。

### 8.3 各消费者怎么使用

| 消费者 | 输入与约束 |
|---|---|
| error taxonomy | 对MODEL/HOST/TOOL/ENV/VERIFIER分别归因；派生分类仍待审 |
| Verifier | 原始轨迹＋delta＋确认引用；不只信宿主结果标签 |
| SFT | 只选原始模型输出，mask/context绑定实际wire输入；宿主替换单独形成明确标注的教师修正候选 |
| preference | 相同任务/输入、可比预算和scope、真实chosen/rejected人审；不把SYSTEM_ERROR自动当负例 |
| GRPO | 保持旧scalar、模型生成/观察token mask及行为失败轨迹资格；新事件帮助诊断，不自动引入action advantage，也不只保留成功rollout |
| benchmark | hidden goal与轨迹在Evaluator汇合；模型只看public projection |
| replay | 明确MODEL_OUTPUT_REPLAY、NATIVE_TOOL_REPLAY、TRACE_PROJECTION三种，不把重放计新推理 |

旧数据仅有messages时，state_delta/consent validity/执行状态缺失必须UNKNOWN；不能从助手说“完成”补出真实状态。由适配器支持旧输入，不批量重写冻结数据，不提升PROVISIONAL标签。`posttrain/data.py` 保留兼容，文档明确其整轨迹候选不应默认进入模型行为训练。

## 9. 最小重构方案与不应改动的部分

最小方案按顺序只有四件事：**派生Trace → 公共上下文与决策分型 → pre/post执行边界 → shadow收尾与训练模式对照**。前两阶段不改变行动与回复；后两阶段先等价抽取，再单独提出行为修复。

以下 **KEEP AS IS**：

- 固定 tau2、原生工具及DB语义；不修改benchmark答案以适应Agent。
- 既有Session、WritePlan、精确确认、单工具串行、UNKNOWN锁及MCP服务端复核。
- API预算账本、无自动传输重试、输出截断拒绝；不因换框架丢失这些保障。
- 本地/MCP两个适配器、全量policy/RAG两种基线；MCP不是质量提升算法。
- CaseService独立生命周期、事务和异步事件；与tau2只有证据视图共通，不合并模拟业务域。
- 历史 `src/agents` / `src/harness` 兼容入口、frozen manifest、vendor快照和旧评分配置。
- GRPO标量目标和训练AUDIT模式；不得悄悄替换成线上ENFORCE。
- 人审、split/entity leakage、correction replay、loss-mask/token audit与release gate。
- 不引Router/Planner/Multi-Agent、长期记忆、通用事件总线、并行写操作、Pi依赖或新训练实验。

## 10. Phase 1—4 实施计划

Phase 1–3及Phase 4可选旁路首版已实现，具体文件、测试和限制见各阶段实施说明。下列清单保留原计划，实际修改以实施说明为准；不能将Phase 4首版外推为全部训练证据已经完整。

### Phase 1：只读 Trace 投影，先统一证据

- 修改：`evaluation/evidence_adapter.py` 增加按源schema版本选择的显式映射，先处理H13原生model/guard/run身份漂移；`contracts/episode.py` 原严格schema不改语义。
- 新增：`contracts/trace.py`（小型事件契约）、`evaluation/trace_projection.py`、`tests/test_trace_projection.py`；如必要另加使用说明。
- 原因：复用现有episode/rollout/case/GoalBench证据，先解决origin与指针，而不是改Agent动作。
- 风险：历史局部索引错误、伪造全序、重复计数宿主查询、混入隐藏数据。
- 测试：选Session、RL、工单、GoalBench v1/v2各格式原始样本；baseline必须保留OFF、controlled保留ENFORCE，核验model/run与manifest；检查文件哈希、TraceRef指针、工具call/result绑定和重复投影不重复计数；没有call_id不能仅靠同名工具配对；缺证据保留UNKNOWN。隐藏canary不能出现在任何一层模型输入；新事件不放开训练门禁。
- 兼容性：只追加sidecar，旧读者无需变化；不重新命名旧字段。修正身份映射会改变派生binding/case_id的计算输入，因此旧池记录不原地改写，新增投影版本并建立旧新来源关联、保留原审批绑定。已有严格源码哈希封存不会允许新代码冒用旧run manifest，需给新工具自身单独manifest。
- 退出条件：旧评分输入字节不变，投影结果可回指原件，所有origin/visibility/身份可解释或明确UNKNOWN；旧审核记录保持不变。此阶段本身不修运行行为。

### Phase 2：公开 Context 与原始决策契约

- 修改：`agent/policy/runtime.py:propose`、`agent/runtime.py:_single_propose/_with_feedback`；必要时给`posttrain/policy_decisions.py`增加新事件引用。
- 新增：`agent/context.py`（纯投影函数，不持有环境/Task）、`tests/test_context_projection.py`。
- 原因：集中记录agent messages、协议适配输入、最终provider输入与哈希，防止上下文变更破坏监督目标。
- 风险：消息重排、tool_result孤立、用户确认被压缩/改写、RAG事实缓存遗漏、checkpoint协议漂移。
- 测试：先测量实际wire token和冗余，不立即摘要；固定公开前缀比较现旧backend请求完全相同；对`render_history`往返与source mapping检查；运行现有decision/tokenizer审计；不同隐藏Task而公开输入相同，模型请求应相同。授权消息、最新参数、关键工具证据及未完成事项不得因投影丢失。
- 兼容性：默认不改变prompt、历史长度或采样；仍拒绝RAG按旧Session恢复。不顺手实现摘要或新恢复协议。
- 退出条件：相同输入的native/provider请求、模型原始目标、loss mask均等价。

### Phase 3：抽取 pre/post 执行边界，保留服务端职责

2026-10-08实施结果：仅修改`stateful.py`和`runtime.py`接入纯检查函数，新增`execution_checks.py`及两组测试；`aftersales.py`和MCP服务端不需变更。18场景旧新配对、586项相关回归通过；新增日志仅记录局部检查，不替代授权、预期状态验证或外部Evaluator。见本阶段实施说明。

- 修改：`agent/stateful.py`、`agent/aftersales.py`、`agent/runtime.py:execute`；`agent/mcp_retail/business.py`只按需要消费已有规则结果，保留服务端事务/签名。
- 新增：`agent/execution_checks.py`（两个小接口/纯帮助函数，不做插件注册系统）、`tests/test_execution_checks.py`。
- 原因：把已有schema/预查/资格/授权/结果规范化返回成明确GateDecision和ExecutionObservation；消除依赖错误文本的隐式连接。
- 风险：移动检查顺序造成授权绕过；方案变化未重确认；把UNKNOWN变为NOT_EXECUTED；多算/漏算宿主precheck；重复定义两套政策。
- 测试：旧/新实现对同一固定提案流并行独立仿真，比较实际工具序列、参数、许可决定、全DB状态、用户可见文本和成本调用数；覆盖改意、过期方案、空读、写后丢响应、重复call_id、跨用户、只读变异。失败用例必须仍失败，不能只比较成功率。
- 兼容性：等价抽取与新增行为修复分commit/协议；旧fault参数暂由兼容入口处理，不直接删。MCP与本地都过相同业务契约测试，但不取消服务端复核。
- 退出条件：记录新增结构而执行语义不变；不接受“分数相同但调用路径/授权变了”作为兼容证据。

### Phase 4：shadow finish_turn 与训练/评测接线

2026-10-08实施结果：默认关闭的Session旁路收尾、guarded训练生成sidecar、Trace消费与错绑反例通过857项主回归。原driver/vendor、posttrain exporter、Reward/采样/训练资格保持；训练sidecar仅证实batch-row和生成时step，group_id/update_id及final_loss_mask明确未知。未启动GPU或模型API；具体实现与补测跳过范围见阶段说明。

- 修改：`agent/dialogue.py`、`agent/cli.py`、`evaluation/policy_benchmark.py`；`src/rl/retail_agentic_env.py`和`src/training/rollout_diagnostics.py`只为新运行增加trace、原始模型视图、group/sample/update映射与显式AUDIT绑定，不能从旧环境轨迹补造；`posttrain/decisions.py`/`policy_decisions.py`按版本读取新引用。仅在证明需要时对`goalbench_next`新增adapter，不改旧vendor内核。
- 新增：`agent/turn_decision.py`、`tests/test_turn_decision.py`、`tests/test_runtime_training_trace_parity.py`。
- 原因：显式区分WAIT_USER/操作完成/案件完成/用户停止/预算退出；对照训练与部署行为差异。
- 风险：finish读取hidden goal；新增续跑消耗预算；宿主回执被标为模型能力；训练改用ENFORCE改变采样分布；Reward重新归一化改变历史实验。
- 测试：先shadow不控制旧loop；公开输入canary隔离；各种stop/UNKNOWN/待确认/人工交接；回放相同轨迹，旧新reward逐项与scalar相同。SFT保持审核后的原始或明确修正目标与mask；GRPO保持模型生成/观察token的既有mask、普通行为失败的可训练资格和trajectory标量，不因新Trace自动筛掉失败轨迹。生成批次索引不能冒充n条reward组，更新前检查实际归属；评分sidecar不得冒充独立后评测。行为改变需另起开发实验，不能用冻结测试调参。
- 兼容性：RL默认AUDIT、旧配置默认不变；ENFORCE训练若将来启用必须新实验ID、提示词/工具/schema/预算绑定与新对照。本Phase不默认启动GPU训练或付费评测。
- 退出条件：公共收尾不依赖隐藏成功答案；训练与服务差异在manifest中可追溯；旧数据及reward回放保持一致。

## 11. 本轮验证、对抗式自审与 UNKNOWN

初稿记录为227项通过；本次复核重新运行以下现有测试并补入工单与证据完整性用例，**283 passed，1个上游audioop弃用warning**，见 `output/harness_architecture_recheck_20261007/tests.xml`。未新增业务测试或改业务代码：

```powershell
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
& D:\tau2-bench\.venv\Scripts\python.exe -m pytest `
  tests/test_stateful_retail_agent.py tests/test_aftersales_chain.py `
  tests/test_runtime_recovery.py tests/test_decision_export.py `
  tests/test_checkpoint_protocol.py tests/test_retail_agentic_rl.py `
  tests/test_policy_mcp.py tests/test_policy_integration.py `
  tests/test_case_lifecycle.py tests/test_case_adversarial.py `
  tests/test_aftersales_evidence_integrity.py -q
```

这些测试验证既有行为与接口，不证明新架构已经实现。本轮也读取了上一轮 `output/policy_rag_dev96_20261007_v1/summary.json`：288次脚本集成，`real_model_inference=false`；不能拿它作Harness重构收益或LLM能力对照。

对抗式设计检查：

| 反问 | 设计约束 |
|---|---|
| Agent省略动作但初态已满足目标，会不会得高分？ | 保留状态与必要动作两个轴；不同reward模式原口径不改，新增指标单列 |
| 控制器替模型完成了确认/回执，是否算模型能力？ | origin及raw/normalized/executed分离；模型与系统指标分别报告 |
| before hook只信模型authorized或过期状态？ | 两阶段检查，精确用户证据，执行边界再复核 |
| after hook把错误文本改成功能否掩盖失败？ | 原始return不可覆写；真实state/receipt和public rendering分层 |
| finish_turn能偷偷使用任务答案提高完成率？ | API不接受完整Task/expected/reference；gold仅外部评测可见 |
| 迁移能否将无状态证据的旧轨迹补成PASS？ | 缺失为UNKNOWN、保留原格式和哈希，不合成人审与业务状态 |
| Reward分项更多是否代表解决credit assignment？ | 不代表；现有trajectory scalar不变 |
| 统一Loop是否一定减少bug？ | 不一定；训练AUDIT、线上ENFORCE、异步工单保留不同驱动，先共享证据与纯规则 |
| 适配器写了ENFORCE就能相信吗？ | 不能；真实baseline误标反例要求核验源schema、原生字段与manifest，不能靠文件format推断 |
| EvidenceRef中加pointer是否天然兼容？ | 不兼容extra=forbid；新TraceRef组合旧文件引用，不修改冻结schema |
| 相同sidecar哈希是否代表同一次采样？ | 不代表；内容身份和occurrence/组/更新归属分开，缺失不可补造 |
| Pi的steer/abort能否撤销已发送写操作？ | 不能据此保证；保留UNKNOWN与业务对账，不把取消等同未执行 |

仍为 **UNKNOWN/未验证**：完整自然语言意图解析和自由回复事实判断；提议的统一Trace迁移在全部历史产物上的覆盖率；新接口对所有实验的字节/数值等价；重构后的真实模型收益；跨进程取消后第三方业务结果。不能用本次源码分析或现有测试填补这些证据。

原审计建议从Phase 1开始；现Phase 1–3及Phase 4旁路首版已离线交付。精确训练组/已完成更新关联、真实训练验证和策略行为改动另行推进。各阶段成功标准仍是“原始证据不变、归因更清楚”，不是“类更少/更漂亮”或“benchmark分数更高”。
