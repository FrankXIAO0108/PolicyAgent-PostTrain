# 持续售后工单服务（仿真）

此入口在现有 Agent 包内补充持久案件层。旧 `agent.cli chat` 保持原 tau2 单会话行为；持续工单使用本目录服务。业务后端为本项目新增模拟商家接口，不是上游 tau2 的隐藏能力，也未接入真实平台。

## 启动

先按 [安装说明](../../docs/QUICKSTART.md) 准备固定 tau2 环境。以下是本机 PowerShell 路径示例；其他机器替换项目与 Python 路径，或在已激活的环境使用 `python -m agent.cases.cli ...`。

```powershell
cd D:\PolicyAgent-PostTrain
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
$py='D:\tau2-bench\.venv\Scripts\python.exe'
& $py -m agent.cases.cli init --data-dir output/my_case_service
# 以下公开演示口令仅用于本机合成数据，不用于公网服务。
$env:CASE_SERVICE_AUTH_JSON='{"local-customer":{"tenant":"demo","account":"ext_user","role":"customer"},"local-staff":{"tenant":"demo","account":"operator","role":"staff"},"local-events":{"tenant":"demo","account":"events","role":"backend"},"local-admin":{"tenant":"demo","account":"admin","role":"admin"}}'
& $py -m agent.cases.cli serve --data-dir output/my_case_service --port 8765
```

访问 `http://127.0.0.1:8765/docs` 查看交互式接口。认证头为 `Authorization: Bearer local-customer`，证据审核、业务回调、政策修改分别使用 staff、backend、admin 身份。绑定 localhost、单进程；没有公网部署、用户注册、SSO、限流或商家凭证。

可选接入已有 DeepSeek 模型后端（会发生 API 费用）：

```powershell
$env:DEEPSEEK_API_KEY=[Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
$env:CASE_MODEL_CONFIG='configs/case_service_model_v1.json'
# 再运行上面的 serve 命令
```

示例配置每个数据目录最多 20 次模型请求、USD 0.10 保守预算。`model_requests.sqlite3` 复用项目持久调用账本；重启不清零，PENDING/UNKNOWN 不自动重发。数据目录之间不是全账户统一预算。未配置模型时，结构化工单 API 可用，`/messages` 明确返回 503。

## 最小操作顺序

1. `POST /sessions` 创建会话，保存 `session_id`。
2. `POST /sessions/{sid}/cases`，例如 `{"order_id":"#EXT001","issue":"wrong_item","action":"exchange","item_id":"ext_item_0","target_item":"ext_item_0"}`。这里只登记申请。
3. `POST /cases/{cid}/evidence`：提交 `version`、`mime`、`content_b64`、`note`。PNG/JPEG 最大 1MiB，只做签名检查、保存与哈希关联，不进行视觉判断。
4. staff 调用 `/cases/{cid}/evidence-review`，提交证据 ID、`verified`、原因及最新 version。用户不能自己核验。
5. `/sessions/{sid}/cases/{cid}/quote` 展示政策来源、版本、商品、金额、币种、原支付方式和方案有效期；请求体为最新 `version`。
6. `/sessions/{sid}/cases/{cid}/confirm` 提交 `version`、`plan_id`、唯一 `request_id` 和 `text:"确认"`。仅已向该会话展示的当前方案可执行。
7. backend 向 `/cases/{cid}/events` 提交 `command_id`、唯一 `event_id`、`sequence`、`kind`、`payload`；不能由用户或模型伪造。
8. 用户读取 `/notifications`，收到持久进度通知；`POST /notifications/{notice_id}/ack` 标记已读。也可直接查询 `/cases/{cid}`。

`POST /sessions/{sid}/messages` 是可选单模型提案入口。模型可查订单、查政策、补问、建案/修改和转人工，不能调用确认、退款到账、伪造物流等接口。最多五轮模型决策，至多两个只读查询可在一轮按顺序执行。业务状态告知由后端证据渲染，不直接采用模型自由文本。

## 事件与状态

| 事件 | 必要字段 | 结果 |
|---|---|---|
| return_shipped | tracking | 寄回运输中 |
| return_received | tracking | 等待商家验收；允许无寄回发出通知但有收货证据 |
| inspection_accepted | inspection_reference | 换货等待出库，或退货退款进入处理中 |
| inspection_rejected | inspection_reference | 创建人工工单 |
| manual_inspection_accepted | inspection_reference | 商家人工复核后的结果；仍需人工工单同步 |
| replacement_shipped | tracking | 替换商品运输中 |
| replacement_delivered | 与发出事件相同的 tracking | 完成 |
| refund_settled | amount_cents、currency、payment_method、transaction_id | 精确匹配方案金额/币种/去向后完成 |

事件序号必须连续；重复同 ID 同内容复用结果，不重复效果；同 ID 异内容、乱序或非法状态跳转拒绝，发送方须先补齐前序事件后再交付。没有自动乱序消息缓冲器。

## 恢复与交接

- 新会话通过 `/sessions/{sid}/cases/{cid}/present` 恢复本人案件；数据库保存事实、证据、方案与确认依据。模型只裁剪近期对话，不能裁掉权威工单事实。
- `/cases/{cid}/reconcile` 查询后台命令结果。业务提交前已写 PENDING；超时保持 UNKNOWN。查到结果后继续；查不到仍保持未知，不能据一次空查询推断失败并重发。
- `/cases/{cid}/handoff` 持久化人工票据，包含诉求、事实、证据、已执行操作和未解决问题。`/human-result` 接收工作人员结果；已执行案件须以后台记录同步，不能仅凭一句“已退款”结案。
- `/cancel` 只允许提交前取消。提交后或结果未知需要人工/后台对账；未实现真实平台的撤销物流、撤销支付或退款冲正。
- `cases.sqlite3` 与 `merchant.sqlite3` 分离。模拟后台在同一事务内执行状态检查、权益占用和幂等回执；本地工单在后台操作前先提交命令账本，间隙崩溃通过查询恢复。
- 真实外部写调用的硬超时/进程隔离尚未实现；模拟 timeout_before/after 是确定性故障注入，不代表验证了真实网络超时。新平台适配器必须保证“明确未执行错误”和“结果未知”契约，不能照搬一般异常重试。

## 验证命令

```powershell
& $py -m evaluation.case_demo --output-dir output/my_case_demo
& $py -m evaluation.case_replay --evidence output/my_case_demo/evidence.json --output-dir output/my_case_replay
& $py -m evaluation.case_http_smoke --output-dir output/my_case_http_test
& $py -m evaluation.case_fault_suite --output-dir output/my_case_faults
& $py -m pytest tests/test_case_lifecycle.py tests/test_case_adversarial.py -q
```

demo 使用实际 API 路由、两个 SQLite 库和两次会话，staff 角色由脚本模拟；不是实际人工审核或模型业务成功率。HTTP smoke 另起真实 localhost 服务验证鉴权，结束后自动关闭该测试进程。回放在新模拟数据库重执命令与事件，不重新生成模型对话。

`case_fault_suite` 保存超时前/后、重复事件、用户改意、政策冲突、人工接管和虚假完成告知七类反例。没有已提交业务操作的案例，重放保留 REVIEW，不伪造执行记录。

## 当前边界

业务每案处理一个订单商品权益，支持多个案件，不支持同一 SKU 多数量的拆分退款、差价换货、跨产品换货、真实库存预占/扣减。普通查询与文件上传有基本边界，但没有生产级容量/附件留存治理。政策是有来源与版本的自定义仿真规则，平台/店铺冲突转人工，不冒充真实商家条款。

自然语言提案能力仍需扩展验证。已保留真实模型的澄清、选错动作及等待证据案例；结构化生命周期通过不等于模型能处理全部模糊表述。没有视觉模型、外部邮件/短信推送、真实平台接口验证，也没有新增训练实验。
