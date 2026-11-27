# Harness Phase 1：只读 Trace 投影

本阶段实现统一证据视图，不改变 Agent 决策、工具执行、Reward、模型参数或人工审批。

## 新入口

```powershell
$py='D:\tau2-bench\.venv\Scripts\python.exe'
& $py -m evaluation.trace_projection `
  --source output/aftersales_dev_20261003_v1/changed_items.baseline.json `
  --output-dir output/my_trace_projection
```

输出目录必须不存在。CLI 只读原件，生成 `harness.trace.v1.jsonl` 和 `manifest.json`。manifest 含源文件引用、选中记录哈希、映射/投影版本、投影代码依赖哈希、事件文件哈希；最后来源复核失败时不写完成 manifest。

RL JSONL 可加 `--record-index 0 --evidence <rollout_evidence.jsonl>`，可选 `--manifest <来源manifest.json>`；不因文件名猜模型或guard模式。缺失留 UNKNOWN，明确冲突拒绝。

支持：Session `aftersales-episode-v1`、RL `retail-agentic-rollout-v2`、GoalBench v1/v2、工单 evidence export，以及 tau2 simulations。所有模型、环境、工具和评分都不重新运行。

## 实现与关键逻辑

| 文件 | 职责 |
|---|---|
| `contracts/trace.py` | TraceRef组合既有EvidenceRef；事件/manifest合同；严格JSON Pointer、物理JSONL行、文件hash和因果引用校验 |
| `evaluation/evidence_adapter.py` | `resolve_episode_metadata`与显式`metadata_version="native-v2"`；源身份和manifest核对 |
| `evaluation/trace_projection.py` | 按真实源schema只读投影、公开模型输入核验、不可覆盖导出与CLI |

关键区别：

- model_calls中的请求/原始提案与宿主事件、执行证据、环境消息分开。不能将所有assistant文本都标为MODEL。
- visibility与origin独立。`public_model_views`仅允许各源schema实际记录的模型请求路径，拒绝把`/final_state/messages`改标签后当成公开输入，也不能混用两次调用的messages/tools。它是离线检查接口，不是新的Agent上下文构造器；不会抹去已经发生在原始请求中的泄漏。
- `source_record_sha256`在读取/落盘前与唯一RAW记录重新绑定；tau2外层holdout和内部记录都检查。
- 工具返回明确错ID，保留MISMATCH/UNKNOWN且不建立虚假因果；只有同名而无ID的工单结果不强行配对。
- 显式UNKNOWN不升级为成功；普通`error=false`仅单列为reported_error，不证明业务状态正确。
- GoalBench两份model_calls先按occurrence核对，再避免重复计数；内容冲突拒绝。
- 事件序号表示派生视图顺序，`ordering=DERIVED_PARTIAL`，不是捏造的真实时间全序。
- 所有投影固定`training_release_allowed=false / review_status=NOT_REVIEWED`。没有“生成Trace即获准训练”。

## 身份兼容策略

新投影默认使用native-v2：真实baseline保留OFF，controlled保留ENFORCE，并保留原生model/run/episode。session_id与episode_id是不同作用域；不能要求两者相等。缺原生episode时才显式派生并区分记录位置。

旧`adapt_source`默认仍为legacy-v1，输出与旧case ID保持不变。新版只能显式启用；本轮没有迁移旧SQLite案例、审批或冻结manifest。旧历史封存需要旧代码解释，新投影以新manifest记录自身版本。**这不是宣称所有旧调用方的错误身份字段已被自动纠正。**

## 测试与实际历史样本

新增三类测试及对抗补测：合同、身份、格式投影、隐私/错绑边界；专属测试最终95项通过。加上既有Agent、RL、工单、审阅、lineage与协议回归，最终联合结果为 **454 passed、1个上游audioop弃用warning**；Ruff与diff whitespace检查通过。记录见本地 `output/harness_trace_phase1_20261007/regression_final.xml` 与 `delivery.json`，不是全仓所有训练依赖测试通过的声明。

实际只读投影7份已存在开发产物：

| 原件 | Trace事件 | 可核对的模型请求 | 身份结果 |
|---|---:|---:|---|
| Session baseline | 63 | 10 | 原生run/episode，offline-probe，OFF |
| Session controlled | 70 | 8 | 原生run/episode，offline-probe，ENFORCE |
| Task113 n4评测中的一条RL轨迹＋sidecar | 9 | 0 | 无完整原始模型视图，保持UNKNOWN |
| GoalBench v1历史API轨迹 | 53 | 5 | 保留deepseek-flash与OFF |
| GoalBench v2历史controller轨迹 | 45 | 5 | 源未声明的模型/guard保持UNKNOWN |
| 工单timeout-after历史证据 | 11 | 0 | 保留工单身份，不编造模型调用 |
| tau2 Task46历史轨迹 | 33 | 0 | 保留simulation身份，不用环境messages伪造模型请求 |

这些数字是投影覆盖，不是新评测分数。原文件、关联sidecar及已有score文件hash均不变；重复投影结果一致。证据：`output/harness_trace_phase1_20261007/final_smoke/real_projection_report.json`。

## 明确限制与后续

- 当前单输入文件上限128 MiB，采用有界整文件读取；1.2GB的完整Task113训练sidecar尚未接入流式投影。本轮验证了较小的已冻结n4评测sidecar，未切割或改写大文件。
- 历史模型视图、group/sample/update或call_id缺失仍然缺失，不补造。事件时间默认不构造新壁钟时间，原生时间可从源引用查看。
- manifest目前直接归一化运行身份；采样参数、政策/工具与划分声明保留在受hash约束的源record/来源manifest引用中，未统一成另一套配置对象。缺失信息不能从文件名或目录猜测。
- 不判定任意自然语言的意图/最终声明，不重新打分，不复现模型推理，不授予人工审批。
- 本阶段结束时Phase 2–4尚未实施；2026-10-08后续完成[Phase 2公开上下文](2026-10-08_Harness_Phase2_公开上下文.md)。pre/post hook、shadow finish_turn及新运行原生trace接线仍需后续分别验收。

工程纪律：使用已有tau2环境，无新依赖、无API/GPU/云调用、无真实业务写入、无Git提交推送。dev-expert流程用于反例先行、兼容回归及独立对抗复核，不引入额外运行框架。
