# Stateful Retail Agent：独立实验版本

## 本轮合同（2026-09-29）

- 用户授权：保留原版，新增业务状态约束下的 ReAct Agent。
- 起点：`main@9bb7aaa893b06834afd56916df47e7869abf865b`，工作区已有修改全部保留。
- 旧 strict-eval P0 计划已为 COMPLETED；本功能是新的独立本地任务，不修改旧任务卡。
- 只新增 Agent、状态/方案检查、测试、本说明和离线示例；不修改原 Agent、Guard、Reward、训练入口、数据或冻结结果。
- 不访问外部 API，不启动 GPU，不提交或推送，不安装依赖。

## 选择与边界

选择独立 `StatefulRetailAgent`，沿用上游 `LLMAgent`/ToolCall 协议。
不直接修改旧 Guard：旧工作区已有未提交修复，且授权生命周期和单次规则判定不是同一职责。
不新增 Planner/LLM Judge：当前要验证的是方案、授权和执行结果的绑定，而不是更换模型。

第一版支持待处理订单的取消、地址修改、商品修改。其他写工具明确阻断，不降级绕回旧版。
查询继续由模型选择。写提案经确定性检查后被替换为系统生成的确认单；用户明确确认后，
提交已展示的原样参数，不让模型在确认后重新生成写参数。

适用：单个 tau2 仿真会话，串行消息/工具执行。旧 Agent 与真实人工后台均不受影响。
本版本内部没有管理员免检入口。它不是生产权限系统，tau2 身份查找不等同于真实身份认证。

### 信任边界

- 用户消息与工具结果由宿主提供；模型只能生成 assistant 消息，不能提交授权记录。
- 授权只接受紧接确认单的完整短肯定答复；条件、追加需求、否定或歧义使待执行授权失效。
- 保守处理也会拒绝部分合法自由表达；这是待测的交互代价，不宣称自然语言授权已被完美解决。
- 价格、商品、订单归属来自已返回的工具证据，不读取任务答案或隐藏 DB。
- 任一写入结果缺失、错误、格式异常或与预期状态不符，进入 UNKNOWN，锁住该订单的后续写入。
- UNKNOWN 不因一句“再试一次”解除；本版没有自动重试或自动对账解锁。
- 本地账本随 Agent state 序列化；不支持拿历史消息直接重建授权。
  宿主若丢失 state，不可在同一已变更环境中新建会话继续写入。
- 宿主负责按序调用，不能并发复用同一 state。生产级事务、跨进程幂等和持久化不在本版范围。

## 验收与验证

1. 原始写提案在未确认时不返回给工具执行器。
2. 修改参数、新需求、撤回、含否定的 yes 均不能复用旧授权。
3. 身份、订单归属、pending 状态、商品对应与费用证据不足时不写入。
4. 已成功的相同方案不重放；UNKNOWN 在新提案下仍保持订单级锁。
5. 记录原始模型提案、控制器决策、最终返回动作和工具结果；不把防护收益记成模型收益。
6. 用 mock 模型和真实 tau2 内存环境验证取消/商品修改；不调用模型服务。
7. 运行新测试，再跑旧 Guard/Agent 回归；检查既有文件 diff 哈希保持不变。

回退：不注册/不选择 `stateful_retail_agent` 即沿用旧入口，无数据迁移。
重新评估条件：误拦截过高、需要支持退换货、需要多订单批量授权或生产持久化。

## 使用方式

原版运行命令、默认注册名和训练环境均不变。新入口必须显式导入、注册和选择：

```python
from src.agents.stateful_retail_agent import register_stateful_retail_agent
from tau2.registry import registry

register_stateful_retail_agent()
factory = registry.get_agent_factory("stateful_retail_agent")
# 在原来构造 Agent 的位置，以 factory(tools=..., domain_policy=..., llm=...) 构造。
# 使用与上游相同的 agent.generate_next_message(message, state) 接口。
# 注册并不发起任何模型调用；真实模型运行仍需单独授权。
```

不注册新工厂即可继续使用 `llm_agent` 或既有 `guarded_llm_agent`。
不要把新 Agent 直接塞入现有 GRPO environment_factory：训练工具循环是另一条入口，本轮未改变它。

### 零模型调用演示

在项目根目录运行（需要既有 tau2 环境，不需要密钥或 GPU）：

```powershell
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
$env:LITELLM_LOCAL_MODEL_COST_MAP='True'
& 'D:\tau2-bench\.venv\Scripts\python.exe' -m src.agents.stateful_retail_demo
```

需要保存原始证据时追加 `--output-dir <新的目录>`。已有目录会拒绝覆盖。
输出含 summary、完整消息与控制器状态、项目/上游提交、源文件/数据库/Policy 哈希。

本轮演示证据：`output/stateful_retail_demo_20260929_v2/`。
这是脚本策略＋真实 tau2 内存工具，不是模型效果评测，也没有开启云 GPU。

## 实现与验收记录

| 文件 | 职责 |
|---|---|
| `src/agents/stateful_retail_agent.py` | 独立 Agent 工厂、身份来源检查、版本化方案/授权、消息循环及决策日志 |
| `src/agents/retail_write_contract.py` | 三类写操作的前置条件、金额预览、预期订单变化与返回核对 |
| `src/agents/stateful_retail_demo.py` | 零 API 的真实 tau2 工具演示和证据保存 |
| `tests/test_stateful_retail_agent.py` | 新功能、反例与真实工具回归 |

状态：`WAITING_CONFIRMATION → SUBMITTED → SUCCEEDED / UNKNOWN`；
非明确肯定、需求修改或观察变化使待确认方案转为 `SUPERSEDED`。
同一订单版本递增，多订单分别保留账本，但一次只展示和确认一个方案。
识别身份必须先有用户提供的查找字段，再绑定相应工具返回；不是模型自己填写 user_id。
工具 ID 由控制器生成，孤立/重放结果拒绝接收。已请求转人工后停止自动动作。

本轮验证命令：

```powershell
& 'D:\tau2-bench\.venv\Scripts\python.exe' -m pytest tests/test_stateful_retail_agent.py tests/test_pre_action_guard.py tests/test_audited_teacher_agent.py -q
& 'D:\tau2-bench\.venv\Scripts\python.exe' -m ruff check src/agents/stateful_retail_agent.py src/agents/retail_write_contract.py src/agents/stateful_retail_demo.py tests/test_stateful_retail_agent.py
```

新旧聚焦测试共 55 项，以及 46 个旧 subtests 通过；Ruff 通过。
演示中 v1 被需求修改作废，v2 经用户确认后仅提交一次写入，真实订单被取消。
测试模型全为替身，并设置意外模型调用断言；真实执行的只有本地仿真工具。
既有 tracked diff 的 SHA-256 在修改前后保持为
`6887e4bc910744bc1cc5771dddb501eb267a78bb95809fd925a235d003a47399`。
原有 12 个已修改文件及其变更未被本轮改写。本轮只新增上述 5 个文件和独立 output 证据。

### 对抗审阅与限制

- 已测：先 yes 后加条件、明确撤回、换参数/换订单、伪造身份字段、其他用户订单、重复写入、
  结果缺失/报错/不符、历史消息冒充授权恢复、结果重放、多工具混发、状态序列化及转人工停止。
- 正式语义判断并未解决：复杂自然语言一律不自动授权，可能带来额外确认。
- 成功只表示“返回的可见订单字段符合预期”，不保证外部支付实际到账，也不等同于全 DB 审计。
- 不验证模型自由文本的所有最终事实声明；原有离线 Verifier 仍需独立使用。
- 预览依赖最近观察；不提供跨用户并发交易、提交前服务端原子版本校验或 exactly-once 保证。
- 当前固定上游商品修改实现对某些多条目组合可能返回错误状态；本版核对预期字段并锁定异常，
  不修改上游，也不能撤销已经发生的错误写入。未做全组合业务验收，不可作为生产安全承诺。
- 没有运行真实模型对照或全量 Retail 评测；无法据此宣称成功率提升或 GRPO 有效。

下一步若需要效果数据，应固定同一模型/任务/预算分别测试旧版与新版，记录原始提案违规率、
实际执行违规率、误拦截、额外确认和任务完成率。本轮不自动启动该实验。
