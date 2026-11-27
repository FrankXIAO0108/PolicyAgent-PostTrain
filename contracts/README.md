# 共享接口与证据

- `episode.py`：统一 episode、证据引用和候选线索结构。
- `trace.py`：只读派生Trace与JSON/JSONL源指针校验；组合旧EvidenceRef，不改变旧episode schema或审批资格。
- `json_io.py`：保持历史语义的规范 JSON 与 SHA-256。
- `model.py`：模型服务配置、checkpoint 文件身份检查。
- `supervision.py`：发布规范化与SFT共用的逐消息监督标记校验。
- `request_ledger.py`：发送前持久预留、回执结算、未结算阻断及只读预算状态。
- `provenance.py`：版本和源码绑定、不可覆盖的 JSON 写入。

该目录不导入 `agent`、`evaluation`、`posttrain` 或历史 `src` 业务包。
运行来源核验调用时才读取 tau2 版本。Agent 会话只绑定 Agent/共享接口源码；
完整评测封存覆盖四个目录及历史实现，避免仅哈希兼容包装文件。
