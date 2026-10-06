# Agent 与持续售后工单：公开工程验证摘要

本目录只发布从实际运行产物提取的非敏感摘要。原始 SQLite、附件、模型权重、SSH 配置及完整本地运行目录不发布；源产物哈希见 `source_bindings.json`。这里不是训练数据发布，也不是独立 benchmark 排名。

| 验证 | 实际结果 | 边界 |
|---|---|---|
| 错发换货完整流程 | 18 个 API 步骤、10 项外部检查通过 | 模拟商家、脚本模拟 staff、无视觉判断 |
| 故障与反例 | 7 类控制预期满足 | 等待/人工状态不是案件完成；虚假完成话术按预期判 FAIL |
| 服务接口 | 实际 localhost HTTP 鉴权和跨账号隔离通过 | 非公网生产部署 |
| 自有 Qwen 回接 | 3 类开发任务各 2 次，终局 6/6；54 次生成 | 贪心重复，非后训练收益对照；话术仍待复核 |
| 新工单模型提案探针 | 3 轮开发记录均保留 | 复杂自然语言全流程尚未验证成功，不能只报告有利结果 |

原始工单控制回归为 149 项通过；这是该功能相关测试组，不是整个仓库测试数量。

推送前另做分环境验证，见 `prepush_validation.json`：固定 tau2 环境主组 1937 passed、10 skipped、120 subtests passed；CPU 训练环境累积检查 15 passed、轨迹诊断 82 passed/4 skipped；绘图 4 passed。最初混用依赖环境的失败未当作通过，分别复查后记录；跳过项不代表验证完成。

## 无 API Key 复现

按 [安装说明](../../docs/QUICKSTART.md) 安装固定 tau2 环境后，在项目根目录执行：

```bash
python -m evaluation.case_demo --output-dir output/my_case_demo
python -m evaluation.case_replay --evidence output/my_case_demo/evidence.json --output-dir output/my_case_replay
python -m evaluation.case_fault_suite --output-dir output/my_case_faults
python -m evaluation.case_http_smoke --output-dir output/my_case_http_test
python -m pytest tests/test_case_lifecycle.py tests/test_case_adversarial.py -q
```

所有输出目录使用新路径。随机工单 ID、时间与源码哈希会随新运行变化；检查条件应一致。后台回放不重新生成模型对话。

## 已知限制

新商家接口是本项目显式新增的仿真实现，不是 tau2 原生支持。未连接真实物流、支付或商家系统；没有视觉分析、定时对账、外部通知推送或生产登录系统。自然语言仍可能需要澄清或选错动作，业务层必须继续核验，不能从一个成功状态推导模型理解正确。
