# 运行归档、断点与 Retail 回放验收

2026-12-01 在本机从 `experiments` 根目录核对 43 个已完成的独立运行 ID。用各表原有的 ID 重新生成 12 张对照表，结果均与归档 JSON 一致。

| 检查 | 实测结果 |
|---|---|
| 研究权重 | 24 次运行保存了权重，6 次冻结对照引用了可核验的源权重，13 次没有权重。30 个可加载条目逐一通过 CPU 重载和模型摘要核对。 |
| 资源 | 4 次新增 PPO 运行有本进程 CPU 时间、墙钟耗时和进程树 RSS 采样记录。其余 39 次沿用历史测量范围。 |
| 精确续训 | 微型 GPT-2 在第 1 次更新保存原生断点，恢复后完成第 2 次更新。与连续训练相比，策略和权重摘要、AdamW 张量、采样与 PyTorch 随机状态及步数均一致。[复核程序](verify_lm_resume.py) · [原始回执](lm_resume_check.json) |
| 拒绝无效续训 | 错配配置、仅有模型权重、移除随机状态后重算摘要的原生断点均被拒绝。缺少随机状态的标量和语言模型断点在检查与恢复两个入口均失败，且未创建续训目录。[管理接口测试](../../tests/test_run_management.py) |
| Retail 回放 | 四个条件各 20 条轨迹。284 个工具动作重执行匹配，18 个记录为未执行，222 个步骤仅回放消息。历史 Trial-1 成功 16/20，Agent、用户与裁判三角色历史费用合计 0.0447107304 美元。210 次 Agent 调用均有输入与输出 token 用量。[逐条件回执及数据摘要](retail_interfaces.json) · [验收测试](../../tests/test_retail_evidence_acceptance.py) |

在仓库根目录运行下列命令。权重重载与续训复核使用本机 CPU 和已有训练依赖。

```powershell
python -m research_infra history --root experiments --status COMPLETED --summary
python -m research_infra checkpoints --root experiments --validate-load
python experiments/20261201_run_management_v1/verify_lm_resume.py
```
