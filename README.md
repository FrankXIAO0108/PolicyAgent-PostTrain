# PolicyAgent-PostTrain

**电商多步工具智能体的后训练与可靠性评测。**

[快速开始](#快速开始) · [系统设计](#系统设计) · [训练与评测](#训练与评测) · [技术报告](TECHNICAL_REPORT.md) · [文档](docs/README.md)

PolicyAgent-PostTrain 基于 [τ²-bench Retail](https://github.com/sierra-research/tau2-bench)，围绕订单取消、商品修改、退换货与退款等场景，连接教师轨迹构造、多步 SFT、在线 GRPO 和失败分析。

项目同时检查 **任务是否完成、写操作是否获得授权、最终告知是否符合真实状态**。一次工具调用返回成功，并不足以回答这三个问题。

售后交互、扩展故障探针、轨迹导出与模型回接入口见[售后纵向链路](docs/03_执行防护/2026-10-03_售后纵向链路.md)，设计参考及版本边界见[开源参考记录](docs/03_执行防护/2026-10-03_开源参考与兼容边界.md)。

日常开发按职责进入：[Agent](agent/README.md) · [评测](evaluation/README.md) · [后训练](posttrain/README.md) · [共享接口](contracts/README.md)。[目录拆分说明](docs/03_执行防护/2026-10-03_目录拆分与依赖边界.md)记录新命令和旧入口兼容边界。

最新开发验证：[真实配对回归与方案修改闭环](docs/03_执行防护/2026-10-04_真实配对回归与方案修改闭环.md)已完成正常退货/改意的两组配对运行，并验证已展示方案修改后重新确认、仅执行新版。结果只代表当前开发用例。

后续[故障恢复实测与全对话评测修复](docs/03_执行防护/2026-10-04_故障恢复实测与全对话评测修复.md)覆盖拒绝授权、空读/超时、写后未知和重复请求；明确区分终局成功、自动检查与自然语言待审。

[决策样本与模型协议对接](docs/04_数据治理与后训练/2026-10-04_Agent决策样本与模型协议对接.md)将原始模型提案与宿主动作分开，实测token监督边界，并补充历史`respond_to_user`模型接入当前Agent的显式协议适配。

[批次续跑与持久调用账本](docs/03_执行防护/2026-10-04_批次续跑与持久调用账本.md)已通过进程强退与真实API续跑验证：完成任务校验后复用，中断尝试保留，未结算请求阻止继续调用。

[后训练原始轨迹诊断](docs/02_评测与失败分析/2026-10-05_后训练原始轨迹诊断接入.md)已接入238条历史记录、32个任务，定位提前结束、最便宜选项判断、金额方向告知和错误恢复问题。此结果是离线诊断，不是重新运行模型得到的成绩。

[badcase 驱动的 harness](docs/03_执行防护/2026-10-05_原始badcase驱动的harness.md)补充空输出有界恢复、价格证据与显式目标约束、执行前报价刷新、分类错误恢复；提供原始前缀检查和真实仿真工具脚本对照，不等同于 Qwen 效果提升。

[Qwen 实际回接与 GPU 复评](docs/04_数据治理与后训练/2026-10-06_Qwen实际回接与GPU复评.md)已使用原有 GRPO 合并权重完成三个开发任务各两次运行，终局 6/6。修复并记录了跨 Transformers 版本的 RoPE 配置读取问题；此为实际模型工程回接验证，不是后训练收益对照。

## 核心能力

[政策 RAG 与 MCP 工具](agent/policy/README.md)复用现有授权控制与轨迹接口，提供 BM25/本地 Dense 检索、独立 stdio MCP 服务及 A/B/C 开发比较。新增运行证据与边界见[升级记录](docs/03_执行防护/2026-10-07_政策检索与MCP升级.md)。

[持续售后工单服务](agent/cases/README.md)新增错发换货的持久生命周期、证据与政策版本、角色隔离、异步事件、退款对账及人工交接；新业务接口目前为明确标注的模拟商家后端，未接真实平台。

已安装固定 tau2 环境后，可直接运行无需 API Key 的完整演示：

```bash
python -m evaluation.case_demo --output-dir output/my_case_demo
python -m evaluation.case_fault_suite --output-dir output/my_case_faults
```

本轮可公开的验证摘要见[工单服务与模型回接证据](experiments/20261006_case_service_delivery/README.md)。完整本地运行目录、模型权重和数据库不随 Git 发布。

| 能力 | 实现 |
|---|---|
| 教师数据构造 | 模型与 Retail 环境交互生成轨迹，经审阅、修正重放、去重与数据划分后进入训练 |
| 多步 SFT | 保留工具调用和真实工具结果，桥接用户交互协议，对 assistant 目标进行 LoRA / QLoRA 监督训练 |
| Agentic GRPO | 在独立环境中生成完整多轮轨迹，进行组内相对奖励优化，支持参考模型 KL、梯度累积和运行完整性检查 |
| 可靠性评测 | 结合数据库状态差分、任务 Rubric、授权顺序和事实声明，输出可追溯的判定及失败原因 |
| 轨迹诊断 | 保存 Reward 分项、advantage、工具行为与训练日志，定位误判、提前结束、错误写入和重复调用 |
| 执行前防护 | 对模型的工具提案进行规则检查；Guard 与训练 Reward、离线评测使用独立入口 |

## 系统设计

```mermaid
flowchart LR
    T["任务 · Policy · DB · Tools"] --> D["教师交互与轨迹采集"]
    D --> Q["审阅 · 修正重放 · 数据划分"]
    Q --> S["多步 SFT"]
    S --> P["能力与奖励预检"]
    P --> R["在线 GRPO"]
    R --> E["固定协议评测"]
    S --> E
    E --> B["失败轨迹分析"]
    B --> Q
```

τ²-bench 提供业务任务、数据库、工具、用户模拟器框架和基础评测。本仓库实现数据工作流、训练接入、状态重放、规则验证、执行防护及实验诊断；训练底层使用 PyTorch、Transformers、PEFT 和 TRL。

### 评测与奖励

- **终局结果**：检查必要操作及最终环境状态。
- **过程约束**：检查身份、用户意图、参数绑定、写前确认和非预期写操作。
- **结果告知**：检查交互是否完成，以及订单、金额、退款等声明是否有证据支持。

严格评测保留 `PASS / FAIL / REVIEW / ERROR / NOT_APPLICABLE` 等状态，区分模型错误与证据不足。训练支持 Terminal Reward 和分层 Reward；后者将多个过程检查汇总为**轨迹级标量**，不等同于逐动作 reward-to-go。具体公式与判定规则见[技术报告](TECHNICAL_REPORT.md)。

## 快速开始

Python 3.12。从公开仓库中的冻结证据运行一个离线示例，无需 GPU、模型权重或 API Key：

```bash
git clone https://github.com/FrankXIAO0108/PolicyAgent-PostTrain.git
cd PolicyAgent-PostTrain
python -m src.project_summary
```

示例展示 Retail 基线、状态差分、失败归因和 Guard 的离线检查，并输出源文件哈希。也可以导出 JSON：

```bash
python -m src.project_summary --format json --output output/demo/summary.json
```

需要实际重放工具、运行测试或训练时，继续阅读[安装与运行](docs/QUICKSTART.md)。

## 训练与评测

| 环节 | 代码入口 | 配置与说明 |
|---|---|---|
| 教师轨迹 | [教师生成](src/training/run_tau2_teacher_trajectory_smoke.py) | [配置导航](configs/README.md) |
| 数据发布 | [审阅后发布](src/training/release_owner_reviewed_teacher_batch.py) | [数据治理文档](docs/04_数据治理与后训练/) |
| SFT | [教师 SFT runner](src/training/run_teacher_sft.py) | [配置导航](configs/README.md) |
| GRPO | [Agentic GRPO runner](src/training/run_retail_agentic_grpo.py) | [运行说明](docs/QUICKSTART.md#训练入口) |
| 严格评测 | [任务评测器](src/evaluation/strict_task_evaluator.py) | [任务 Rubric](src/evaluation/task_rubric.py) |
| 训练曲线与审计 | [脚本导航](scripts/README.md) | [GRPO 审计](src/evaluation/grpo_training_audit.py) |

已完成的开发实验包括 Qwen3-4B 教师 SFT 与真实 Retail 在线 GRPO。技术报告提供模型起点、数据划分、训练参数、曲线和轨迹案例。目前尚未建立可信的 GRPO 业务提升结论；实验完成与效果验证分别报告。

完整训练需要另行准备模型、已发布的数据及用户模拟器凭证。仓库公开代码、配置和部分冻结证据，模型权重与完整云端产物不随 Git 分发。

## 可复现性

每轮实验绑定代码与上游版本、配置和数据哈希、模型 checkpoint、任务集合及采样参数。训练日志、原始轨迹和评测输出分别保存；失败分析可回到具体工具调用和状态变化。

Terminal 与 Staged 的比较应固定模型、任务、opening、采样预算和评测协议。不同 Reward 的训练分数不直接横比，最终比较任务完成率与过程违规情况。

## 目录

```text
agent/               售后 Agent、状态、工具执行与交互
evaluation/          扩展用例、评测、badcase 与回归
posttrain/           数据导出与 SFT/GRPO 入口
contracts/           共享轨迹、模型和来源接口
src/                 历史训练/评测实现、Guard 与兼容入口
configs/             版本化配置与任务 Rubric
data/                公开合成样本、数据划分与 opening
tests/               单元测试与环境集成回归
scripts/             运行、绘图与诊断工具
docs/                使用说明、设计与实验文档
experiments/         冻结实验及审计证据
reports/             公开评测报告
TECHNICAL_REPORT.md   技术细节、实验分析与证据索引
```

## 参考

- [τ²-bench](https://github.com/sierra-research/tau2-bench)：Retail 交互环境与评测基础。
- [TRL](https://github.com/huggingface/trl) 与 [PEFT](https://github.com/huggingface/peft)：后训练与参数高效微调。
- [CommerceAgentBench](https://github.com/Accio-org/CommerceAgentBench)：业务工作流评测与任务级 Verifier 的设计参考。
