# 原始 badcase 驱动的 harness

本轮针对 Task44 训练期轨迹做局部诊断，并补充真实 Retail 工具的脚本回归。没有重新运行 Qwen，没有新训练，没有发布训练数据。原始轨迹保持只读，任务隐藏答案不进入 Agent。

## 实现

- `agent/runtime.py`：显式开启 `reliability_harness: true`。单会话最多一次空输出继续；保存原输出/解析类型/可获得的 finish reason、干预记录和额外调用成本。超时、截断、协议错误不走该恢复。没有把模型 EOS 或已写入状态当成整任务成功。
- `agent/reliability.py`：从公开商品读取计算可用商品最低价，支持选项过滤、并列最低价；缺失价格或无可用选项拒绝计算。对 `min(...)` 等确定性计算器错误提供参数约束，阻止同表达式（忽略空白）再次实际执行，允许模型提出新算式。原有步数/重复读预算继续生效。
- `agent/aftersales.py`、`stateful.py`：用户显式绑定最低价目标后，对商品修改执行约束校验；新自由文本使目标暂停，需要重绑或清除。普通自然语言的 cheapest/最低价类话术，使用观测价格事实替换；原话保留，语义判断仍为 REVIEW。没有实现通用自然语言意图抽取或事实裁判。
- `write_contract.py`：明确正差价 charge、负差价 refund、零差价 no_change。上游零差价仍可能追加金额为零的 refund 交易记录，展示保留该真实记录，不声称发生实际退款。
- 执行前重读用户及商品，核对已确认报价；报价变化或核验失败阻止写入。明确被阻止的写入标记 SUPERSEDED、清除旧事实，可重新报价；真实执行后未知仍标记 UNKNOWN 并锁定，不能自动重试。此为串行模拟环境控制，不保证外部并发系统的原子事务。
- 暂停文件保存目标、失败指纹和空输出恢复额度，恢复不会重置预算。

正常已有接口继续可用；新控制默认关闭。金额方向和更清晰的修改回执属于两组共用的基础修正，不把该变化计为开关对照收益。

## 使用

在 checkpoint 模型配置或 `chat-api` 配置中增加 `"reliability_harness": true`，仍使用 `agent.cli chat` / `chat-api`。批测在协议 JSON 中设置该字段，再用现有 `evaluation.cli freeze` 和 `model-batch --variant controlled`。批测以协议为准，模型配置只负责模型接入；不要用 baseline variant 搭配新控制。

明确目标的 CLI 输入格式：

```text
/goal {"product_id":"6817146515","options":{}}
/goal {"product_id":"6817146515","options":{"color":"white"}}
/goal clear
```

字段来自用户请求或用户自己输入，不从评测答案提取。`/goal` 只设置目标，不授权写入；之后仍需展示具体方案并获得新确认。空 options 表示该商品所有可用变体；带颜色/尺寸限制时必须明确填写。当前这一接口偏工程验证，普通自然语言自动绑定仍待实现。

## 无模型复现

```powershell
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
& D:\tau2-bench\.venv\Scripts\python.exe -m evaluation.reliability_probe --config configs/reliability_harness_diagnostics_20261005.json --output-dir output/my_reliability_probe
& D:\tau2-bench\.venv\Scripts\python.exe -m pytest tests/test_reliability_harness.py -q
```

输出目录必须新建。原始训练产物需存在于配置指定位置且 SHA 匹配。六条选定历史轨迹仅在原前缀分别检查，干预后不继续拼接旧回答，也不计算反事实成功率。四组脚本探针以同样脚本提案比较开关；脚本已写好如何恢复，因此不能证明模型会自行恢复。

实际产物：`output/reliability_harness_20261005_v4/report.md`、`summary.json`、各前缀检查与八个脚本 episode、`manifest.json`。配置、源码和原始输入哈希随 manifest 保留。v1/v2 为开发中间验证，v3 修正脚本探针的价格初始化时机，v4 修正报告表格格式；最终所有价格事实均通过实际工具读入。

相关回归：284 passed，16 subtests passed；修改探针初始化后聚焦测试再次 18 passed，Ruff 通过。日志分别为 `output/reliability_harness_20261005_tests.txt`、`output/reliability_harness_20261005_focused_final.txt`、`output/reliability_harness_20261005_ruff_final.txt`。

## 对抗式自审与剩余工作

- 价格话术规则覆盖有限，可能替换合理陈述或遗漏改写；保留原提案和 REVIEW，不当作正式模型错误率。常见最低价澄清问句有反例测试，但不是完整语义识别。
- 未绑定用户目标时不会把全商品最低价当作用户需求硬拦截。任何新自由文本暂停目标，可能增加交互成本；这是当前保守实现，不能声称已解决一般用户改意理解。
- 空输出继续只处理已完成但无公开动作的生成；没有修改历史训练 Reward 或旧采样器。63 条历史提前 EOS 的具体内部原因仍不能仅凭规范化轨迹确定。
- 已执行但结果未知与明确未执行分开；新增读回/核验记录计入工具成本。
- 用户授权来自真实当前消息；所有新探针用合成账户，历史检查仅用公开工具返回。没有训练发布、冻结测试回流或隐藏答案注入。
- 后续真实比较必须接回同一 Qwen checkpoint，固定任务、用户模拟器、seed、采样与预算，分别报告原始错误、宿主干预、终局成功、误拦截、调用成本。当前仍未部署 Qwen 推理服务，不能提供模型效果对照。
