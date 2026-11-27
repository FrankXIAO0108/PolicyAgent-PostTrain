# 电商售后 Agent

这里放运行时业务代码：`aftersales.py`、`stateful.py`、`write_contract.py`、`runtime.py` 和交互 CLI。
只依赖上游 tau2、通用依赖和 `contracts`，不导入评测或训练模块。

`context.py`提供等价的公开上下文拼接与native/protocol/provider输入证据；不压缩或改变请求。见[Harness Phase 2](../docs/03_执行防护/2026-10-08_Harness_Phase2_公开上下文.md)。

`execution_checks.py`将既有参数、签发绑定、执行前订单预查和返回检查整理为纯函数；单项通过不替代授权或任务评测。见[Harness Phase 3](../docs/03_执行防护/2026-10-08_Harness_Phase3_执行边界.md)。

可选 `shadow_turns=True`（交互CLI：`--shadow-turns`）只记录待确认、未知写入及退出原因，不控制续跑或判任务成功。训练旁路与限制见[Harness Phase 4](../docs/03_执行防护/2026-10-08_Harness_Phase4_旁路收尾与训练证据.md)。

政策检索与独立 MCP 工具入口见 [政策 Agent](policy/README.md)，保留本地直连与全量政策基线。

持续处理跨会话售后案件的新入口见 [工单服务](cases/README.md)：持久案件、证据、版本政策、确认、仿真商家异步履约与对账。旧终端入口保留原有 tau2 行为。

```powershell
$py='D:\tau2-bench\.venv\Scripts\python.exe'
& $py -m agent.cli demo --output-dir output/my_agent_demo
& $py -m agent.cli chat --model-config configs/my_model.json --output-dir output/my_agent_chat
```

`demo` 用固定提案完成真实仿真工具调用，不调用模型；`chat` 需要模型配置和可用推理服务。
会话内 `/pause` 保存；`chat --resume <session.json>` 恢复。权重校验仍可使用
`checkpoint-inspect`、`checkpoint-check` 子命令。模型配置见[纵向链路说明](../docs/03_执行防护/2026-10-03_售后纵向链路.md)。

`Session.record()` 输出轨迹；评测和训练从文件消费轨迹。此目录不负责打分、训练或发布数据。

可选的 `reliability_harness: true` 增加空输出一次恢复、价格证据、显式最低价目标、报价刷新和分类错误恢复。使用及限制见[原始 badcase 驱动的 harness](../docs/03_执行防护/2026-10-05_原始badcase驱动的harness.md)。

`local_backend.py` 支持独立 CPU Transformers 进程；`api_backend.py` 支持带调用预算的 DeepSeek 接入。
两者共用现有 Agent 提案接口，详见[接入与失败恢复](../docs/03_执行防护/2026-10-03_本地模型接入与失败恢复.md)。

旧TRL checkpoint若通过`respond_to_user`输出客户话术，需要显式配置`interaction_protocol: trl_respond_to_user_v1`；`protocol_adapter.py`同时投影模型历史和工具schema、转换输出，保持Session的真实用户确认和业务执行。示例 endpoint 配置仍需自行部署常驻服务。2026-10-06 已通过 CUDA 子进程完成自有 checkpoint 实际回接：三个开发任务各两次，终局 6/6；自由文本严格评价仍待审。详情见[GPU 实际复评与加载兼容修复](../docs/04_数据治理与后训练/2026-10-06_Qwen实际回接与GPU复评.md)。

## 直接与 DeepSeek 售后 Agent 对话

不需要本地模型文件。使用已配置的用户环境变量，创建一个新输出目录：

```powershell
$env:DEEPSEEK_API_KEY=[Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
& D:\tau2-bench\.venv\Scripts\python.exe -m agent.cli chat-api --config configs/aftersales_reliability_20261004.json --budget-ledger output/aftersales_resumable_live_20261004_v1/latest.json --output-dir output/my_aftersales_chat
```

可输入：`My email is aftersales@example.test. Return ext_item_0 from #EXT001 to credit_card_ext.`
这是合成 Retail 账户，操作实际仿真工具，不连接真实店铺。
该账本累计 141 次调用，示例配置的累计上限是 181 次；后续会话应继承最近实际调用产生的预算摘要。可恢复批测的`latest.json`会引用对应SQLite实时账本，不能脱离该数据库使用。

输入 `/pause` 保存会话及预算绑定文件，恢复时自动继承暂停账本：

```powershell
& D:\tau2-bench\.venv\Scripts\python.exe -m agent.cli chat-api --config configs/aftersales_reliability_20261004.json --resume output/my_aftersales_chat/session.json --output-dir output/my_aftersales_chat_resumed
```

API 暂停快照只允许恢复一次；需要再暂停时会生成新快照。缺少凭证等初始化失败不会占用恢复点。
代码或配置变动后不能直接恢复旧快照。输入 `/quit` 结束；调用异常或中断仍保存可获得的轨迹和累计账本，计费不明确时不会继续自动请求。
