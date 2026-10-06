# 数据与后训练

这里是后训练的独立入口：`data.py` 消费轨迹、导出待审 SFT 候选；`sft.py`、`grpo.py` 调用既有训练引擎。
历史引擎仍保留在 `src/training`、`src/rl`，以保留实验配置、源码引用和旧命令。
这些是兼容保留的训练实现，不是 Agent 的运行依赖。

```powershell
$py='D:\tau2-bench\.venv\Scripts\python.exe'
& $py -m posttrain.cli export-candidate --source output/my_evaluation/return_normal.controlled.json --output output/my_candidate.json
& $py -m posttrain.cli preflight --kind sft --config configs/my_sft.json
& $py -m posttrain.sft --config configs/my_sft.json --validate-only
& $py -m posttrain.grpo --config configs/my_grpo.json --environment-only-preflight
```

`my_sft.json`、`my_grpo.json` 是需要绑定实际模型与发布数据的配置路径，不是内置配置。
正式训练参数与原 runner 一致；本次整理没有运行优化器。
候选不等于已发布数据，原人工审核、修正重放、划分和哈希门禁仍适用。
checkpoint 通过 `contracts/model.py` 接回 Agent，训练端不重写业务执行逻辑。

## 从真实模型决策构造待审样本

受控会话的公开assistant消息包括宿主生成的确认、执行和回执。新增训练视图从每次`model_calls.messages + output`提取，只监督最后的原始模型输出；整轨迹导出保留作审计，不视为模型独立完成的正样本。

```powershell
& $py -m posttrain.cli export-decisions --source output/aftersales_reliability_empty_live_20261004_v2/controlled/0.episode.json --output-dir output/my_decisions
& C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe -m posttrain.token_audit --index output/my_decisions/index.json --tokenizer _local_private_runs/20260903-task44-terminal-grpo-resume40-v1/agentic_grpo_merged --output-dir output/my_token_audit --max-length 8192
```

第二条只使用本地tokenizer；逐token检查上下文不参与loss、生成前缀一致和长度预算。不能据此批准训练，转换协议的模型记录也不会冒充原生模型输出导出。实际缺陷、修复与证据见[决策样本与模型协议对接](../docs/04_数据治理与后训练/2026-10-04_Agent决策样本与模型协议对接.md)。
