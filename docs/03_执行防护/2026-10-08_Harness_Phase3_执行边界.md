# Harness Phase 3：执行前后检查的等价抽取

本阶段只整理已有检查接口，并为新执行日志增加局部检查结果。没有新增业务规则、改变授权方式或合并运行循环；Phase 4 尚未开始。修改前的工作区副本保存在 `output/harness_execution_phase3_20261008/before/`，包含此前未提交的修改，比较基线不是旧 Git HEAD。

## 职责与接入

新增 [execution_checks.py](../../agent/execution_checks.py)，复用已有严格参数模型、`validate_read_response` 和 `order_matches`，不复制一套政策。

| 函数 | 检查什么 | 谁仍负责实际动作 |
|---|---|---|
| `before_tool_call` | 工具是否可用、参数是否符合原有严格 schema、参数能否规范序列化 | Stateful 控制器继续检查身份、生成方案、取得用户确认并签发调用 |
| `check_issued_call` | 调用与已签发对象是否一致、call ID 是否已执行 | Session 在计数、快照和工具查询之前调用 |
| `check_current_order` | 已执行的公开预查是否匹配用户确认时的订单 | Session 仍发起预查；原金额/价格检查保留原位置 |
| `after_tool_call` | 复用读返回格式校验；或比较写返回与已经获得的公开读回 | Session 仍负责执行、读回和错误处理；Agent `_observe` 仍比对预期状态迁移 |

`GateDecision` 表示单项执行前检查；`ExecutionObservation` 表示单项返回检查。二者序列化均标记 `scope=SINGLE_CHECK_ONLY`。`passed=True` / `verified=True` **不等于写入已授权、任务成功或独立评测通过**。

例如，写返回与读回相同，只证明这两份观察一致；是否完成了授权方案中的正确状态转移，仍由原 `_observe` 检查。业务资格、精确确认、方案版本、UNKNOWN 锁和 MCP 服务端复核没有挪进一个万能 hook。

## 新日志与兼容

仅在 `executions[i]` 顶层增加 `execution_checks`：

```json
{
  "schema_version": "execution-checks-v1",
  "variant": "controlled",
  "commit_binding": {"phase": "COMMIT", "check": "ISSUED_CALL_BINDING", "passed": true,
                     "reason_code": "ISSUED_CALL_BOUND", "reason": null, "scope": "SINGLE_CHECK_ONLY"},
  "current_order": null,
  "read_response": null,
  "write_readback": null
}
```

这是结构示例，不是某条真实轨迹；各字段按实际执行路径填入。`null` 表示该位置没有记录本项检查，不能当作通过；baseline 的 `commit_binding` 仍为 null，不伪造受控授权。提案 schema 的拒绝仍通过原控制器事件记录，未增加会改变审计索引的新事件。

以下语义保持：

- Schema 校验不使用验证后 dump 替换原参数，不注入默认值。
- 未签发或改参调用的拒绝仍发生在计数、DB 快照和预查之前；保留原短路顺序、异常集合与错误文本。
- 已有错误读返回不解析后续 JSON；有效返回保留原对象身份，避免误触发 `transport_result` 分支。
- 写后读回只在原条件下发生；读回不一致、写后超时仍进入原 UNKNOWN 路径，不盲目重试。
- 不变更 `state.events`、`returned`、后训练 `audit_index` 或模型输入；预查、金额查询、读回仍单独计数。
- `aftersales.py`、MCP 事务/签名/幂等回执逻辑、工单状态机、Reward、训练及发布门禁保持原样。

源码与新日志哈希会变化。原暂停快照/训练发布的源码绑定门禁不放宽，不能以“等价抽取”为由绕过旧快照恢复校验；历史冻结文件不重写。

## 验证与反例审查

新增测试共 **47 项**：27 项帮助函数边界测试，18 项旧新实际仿真配对，加 2 项日志/比较器测试。联合已有上下文、Trace、审阅、Agent、工单、协议、MCP 和 RL 环境测试，**586 passed，0 skipped，0 failures**；唯一 warning 为上游 `audioop` 弃用提示。Ruff 与 diff 空白校验通过。

旧新对照动态加载修改前的 Stateful → Aftersales → Session，显式校验继承与工厂绑定，防止两边误用新代码。固定 ID 与消息时间；仅忽略实际耗时和新增的 execution 顶层字段。比较原记录全部字段、实际工具调用顺序/参数、预查和读回次数、用户回复、方案/锁及最终 DB。

覆盖退货、取消、换货品、换意图后重新确认、订单与价格变化、空读、预查/读回超时、写前/写后超时、重复或改参调用、跨用户、只读工具变异、schema 失败及 baseline OFF。仿真测试没有连接真实商家；不是新模型 rollout 或模型效果评测。

独立对抗审查再次检查了局部通过不等于整体授权、结果对象身份、短路异常、UNKNOWN 锁、MCP 回执复用与 native 调用计数，未发现本轮必须修正的行为差异。

测试证据：`output/harness_execution_phase3_20261008/joint_v1.xml`（128 项相关回归）、`regression_v1.xml`（586 项扩大回归）、`equivalence_red.xml` / `equivalence_green.xml`、`delivery.json`（源码与证据哈希、范围核验）。修改前副本是本地忽略产物；干净 checkout 缺失它时，18 项历史对照会明确 skip，不能声称已运行；本次本地没有 skip。

本轮遵循 dev-expert 的小范围抽取、先反例后回归和独立审阅流程，不顺便修复旧业务语义。测试环境的隔离退出问题通过限定为本地离线测试的执行许可解决，最终回归进程 exit=0。

## 交付边界

- 已运行：新检查接口接入受控 Session/Stateful，并通过离线仿真与上述回归。
- 待人工操作：真实开发 badcase 仍待人审，没有代填审批或发布训练数据。
- 待训练验证：本轮未训练，也未修改训练算法、Reward 或数据资格。
- 待效果评测：没有性能或模型质量提升结论；18 场景等价不代表全部输入的形式化等价。
- 待后续阶段：Phase 4 的 shadow `finish_turn` 和训练/评测 Trace 接线未启动。

未调用付费 API、GPU 或云资源，未提交/推送代码，未覆盖冻结产物。
