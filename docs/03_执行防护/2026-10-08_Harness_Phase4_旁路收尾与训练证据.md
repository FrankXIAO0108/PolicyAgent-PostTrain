# Harness Phase 4：可选旁路收尾与训练证据

本阶段交付 **shadow-only 首版**：解释现有控制流并关联新训练证据，不控制 Agent 续跑、不改变 Reward 或训练资格。默认关闭；不合并 Session、原生 tau2、GRPO 与持续工单的运行循环。

## 1. 收尾不是成功判定

[turn_decision.py](../../agent/turn_decision.py) 的 `TurnFacts` 只接收公开回复的形态、已观察的计划状态、待执行/未知调用计数、锁、转人工请求和原始退出标签。它不接收完整 Session、Task、隐藏 goal、DB、参考动作或 Evaluator。

`finish_turn` 返回 `mode=SHADOW`，并始终保留：

```text
task_success = NOT_EVALUATED
case_complete = NOT_EVALUATED
unresolved_requests = UNKNOWN
```

| 已观察情况 | 旁路结果 | 不会自动做什么 |
|---|---|---|
| 已签发工具调用，尚待结果 | CONTINUE_TOOLS | 不额外调用工具 |
| 等待精确方案确认 | WAIT_USER / AWAITING_CONFIRMATION | 不合成用户确认 |
| 写结果未知或订单已锁定 | RECONCILE | 不重试写入、不声称未执行 |
| 已发起人工交接 | HANDOFF | 不声称人工已经处理成功 |
| 本次写操作的宿主回执已验证 | WAIT_USER / OPERATION_VERIFIED_NOT_TASK_SUCCESS | 不抢先结束尚有追加诉求的对话 |
| 普通文本或空输出 | WAIT_USER | 不从“完成了”三个字推断成功，不新增生成重试 |
| 退出、中断、预算、异常、暂停 | STOP 或 PAUSE，附来源原因 | 不抹掉同一时刻的 UNKNOWN/待确认状态 |

`handed_off` 在原调用发出前即可置位，故这里只记录“请求过交接”。自然语言中的全部未完成诉求尚未结构化，保留 UNKNOWN，而不是从隐藏任务补齐。`FINISH` 也只表示 driver 的结束标签。

## 2. 接入和兼容

`Session(..., shadow_turns=True)` 启用：每次 `turn` 正常返回后，追加独立的 `turn_decisions`；`record(reason)` 生成一个收尾快照，不修改列表、`stop_reason` 或会话状态。每项绑定当前 step/message index，控制器标签另关联原 event index。原 `state.events`、messages、model_calls、工具参数及回复均不插入新诊断内容。

`RECORD_SNAPSHOT` 中的 driver reason 来自原 `record` 调用参数（或其默认值），不是额外采集到的用户消息。暂停文件中的同类记录是快照；CLI 的最终暂停状态仍须 checkpoint 与预算 sidecar 回调都成功。回调失败时，最终 episode 按原逻辑记录错误，不冒称完整暂停成功。

入口：

- 普通 `agent.cli chat` / `chat-api` 与 `agent.policy.cli`：显式 `--shadow-turns`。
- `evaluation.regression.model_batch` 的协议和 policy benchmark 配置：可选布尔 `shadow_turns`。
- 现有 `run_dialogue`、GoalBench vendor 循环通过 Session 自动获得旁路记录；未改循环或冻结 vendor。
- checkpoint/restore 保存开启状态和旁路历史；不将旧 non-shadow 快照静默升级。源码 hash 恢复门禁没有放宽。

关闭时不增加 episode/checkpoint 字段；旧调用入口默认不变。已封存的配置与历史产物不原地修改。

## 3. 训练端：捕获真实生成边界，不补造映射

[harness_trace.py](../../src/training/harness_trace.py) 提供独立 JSONL sidecar，配置为：

```json
{"harness_trace": true}
```

此处展示的是新增字段，不是完整训练配置或训练启动授权。仅支持现有 **guarded GRPO 训练路径**；pure sampling 或未启用原生成保护时，在 GPU/API 初始化前拒绝该组合。旧配置默认关闭。

新记录包括：

- runner 创建的 run_id，环境每次成功 reset 的新 episode_id；不能复用环境对象 ID 冒充 episode。
- `_generate` 实际返回的 prompt/completion token IDs、trainer messages 和 `model_observation_mask`。保留原 output 对象与内容，不改采样、tensor 或优化器。
- generation batch index、batch row index、生成时观察到的 optimizer global_step。
- 原始 raw/evidence 或 rejected 日志的字节位置、长度、原始字节 hash 与规范内容 hash。
- 显式 `guard_mode=AUDIT`，指业务规则的训练诊断模式；它不意味着关闭已有传输/预算完整性门禁。

**当前不能宣称已取得的内容：**

- generation batch 不是 GRPO reward group；batch row 不是已经证实的组内 sample ID。
- 生成时 global_step 不是已完成的 optimizer update 收据。
- 来源 mask 标记模型/观察 token，不等于后续全部处理完成的最终 loss mask。

因此 `group_id`、`update_id`、`final_loss_mask` 均保留 null 和缺证据原因。已接通批次行/生成时 step，**精确 reward-group 和已完成 update 的逐条关联仍未实现**，不能拿旁路数据冒充它们。也未将历史环境轨迹重建成原始模型输入。

旧 raw/evidence 先成功写入，才追加新 sidecar；重复 Reward 调用不重复记录。新记录失败只累计诊断 ERROR，不能改 Reward、改变资格或遮盖旧日志写入错误。错误计数跨 reset 保留；runner 还检查整轮数量、原始行引用和重复 occurrence，避免只看最后一批环境对象漏掉早期记录缺口。该状态是证据完整性，不是训练效果。

## 4. 与 Trace、SFT 和评测的关系

`evaluation.trace_projection` 消费 Session/GoalBench 的 `shadow-turn-v1`，输出 `HARNESS / RUNTIME_PRIVATE` 事件，不改成 Verifier verdict。

对已经落盘的 rollout JSONL，可以额外传 `--training-trace <harness_trace.jsonl>`。离线投影校验 sidecar schema、自身 hash、选定 raw occurrence 的准确字节范围，以及环境证据行和原 reward/evidence 绑定。相同内容的两条 rollout 仍是两次 occurrence；训练生成视图留在 `RUNTIME_PRIVATE`，不混入 `public_model_views` 或当前模型上下文。

新 sidecar 正在追加时不声称全文件已冻结。离线投影另外绑定最终文件 hash；文件之后再变动，校验应失败。当前 projector 的 128 MiB 单源上限继续保留；超大日志及 rejected 原始格式不因此获得完整投影支持。

`posttrain/decisions.py` 与 `policy_decisions.py` **没有改动**。已有 source path/hash 可回到新旁路字段，不需要把诊断塞进监督目标。原始输入/目标、审核资格、mask、holdout 隔离及发布门禁保持。训练 sidecar 的 Reward 仍来自同轮评分，不是独立后评测。

## 5. 验证与发现的问题

最终本地 tau2 环境联合回归：**857 passed，0 failures，0 skipped**。包括：

- 10 类 shadow 开/关配对，全部原轨迹字段、工具执行、最终 DB、状态、计数和模型请求一致，只排除耗时及新增旁路列表。
- 待确认、否定/换参数、UNKNOWN、人工交接及失败回执、预算、空输出、异常；CLI 暂停回调失败、退出、中断与恢复。
- 7 条 SFT 候选的原始目标、mask、非空 CharacterTokenizer 标签一致，发布资格仍关闭。该 tokenizer 测试是结构回归，不冒充本轮真实 Qwen 训练。
- 注入式/Terminal/Task113 Staged 的完整 Reward 分项、scalar、旧 raw/evidence 字节一致；n=4 和 8-row batch 的原输出及 mask 不变；普通行为失败没有被新旁路删除。
- Trace 证据错绑、伪造 group/update、公开视图污染、重复记录和新日志 I/O 失败反例。

已有系统 Python 的 CPU 补测：梯度累积 **15 passed**；生成诊断 **82 passed、4 skipped**。4 项跳过均因可选 `_policyagent_audited_trl_loop` 源码测试模块缺失；没有为凑通过率改断言或安装依赖，不声称这 4 项已验证。tau2 主回归唯一 warning 为既有 `audioop` 弃用。

独立对抗审查发现并修复两类缺口：

1. 删除训练 sidecar 引用后，投影还能保留 native 身份声明。现在写出前也重新核对声明来源。
2. raw 绑定已核验但同条环境证据引用没有完整核验。现在读取实际文件与完整行范围，验证字节/内容/self hash 及任务、seed、evidence 绑定。

对应反例先为 11 passed/5 failed，修复后独立 **16/16 通过**。Ruff 和 diff 空白校验通过。本轮按 dev-expert 做分区实现、旧新对照和独立对抗审查；发现证据绑定不完整时先修绑定，不改 Reward 来掩盖问题。

## 6. 实际产物与剩余工作

证据目录：`output/harness_phase4_20261008/`。

- `regression_v1.xml`、`accumulation_cpu_v1.xml`、`generation_cpu_v1.xml`：上述回归结果。
- `binding_fixed_v1.xml`：证据修复后的 45 项聚焦检查。
- `offline_smoke_v1/episode.json` 与 `projection/`：脚本提案驱动真实内存 Retail 工具的退货流程；明确不是模型推理。
- `delivery.json`：版本、源码/证据哈希、测试边界和真实错题池状态。

离线演示四次主工具调用完成身份查询、用户查询、订单查询、退货请求；另有原有执行前预查和写后读回。shadow依次记录工具待返回、待确认、操作已验证、用户退出。这里只证明链路，不能写成 Agent 学会退货或 GRPO 提升。

| 交付类别 | 当前状态 |
|---|---|
| 已运行能力 | 可选 Session 收尾记录、训练旁路捕获、冻结后 Trace 引用及离线退货演示 |
| 测试证据 | 857 项主回归与分环境 CPU 补测；4 项缺可选模块，未验证 |
| 待人工操作 | 真实开发 badcase 仍待人工审阅；没有代填审批 |
| 待训练验证 | 新 instrumentation 未在真实 GPU/TRL 训练上运行；精确组/已完成更新关联待补 |
| 待效果评测 | 未新增模型评测，没有质量提升结论 |

未调用付费 API、GPU 或云资源，未加载模型权重、训练、发布数据或提交/推送 Git。后续行为策略修改和训练实验不自动启动。
