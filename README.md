# PolicyAgent-PostTrain

**多步工具 Agent 的后训练、轨迹回放与可靠性评测。** 项目研究一个具体问题：电商 Agent 即使把订单改对了，它是否也取得了对该订单和操作参数的授权，并向用户准确说明了结果？

[快速开始](#快速开始) · [系统架构](ARCHITECTURE.md) · [实验与验收](EVALUATION_REPORT.md) · [文档导航](docs/README.md)

业务环境、数据库、工具和基础评测来自 [τ²-bench Retail](https://github.com/sierra-research/tau2-bench)。本仓库实现售后控制器、轨迹审阅与修正、训练接入、执行奖励及受控实验管理。一次工具调用能沿着同一条轨迹追到调用前的授权、执行后的数据库、最终回复和评分依据。

## 已经验证了什么

| 问题 | 实测结果 | 证据 |
|---|---|---|
| 多轮 SFT 改善了哪些行为？ | Qwen3-4B 在 18 个固定开发任务上每任务执行 4 次。任务成功从 Base 的 32/72 提高到 SFT 的 43/72，超窗结束也从 0 增至 5。授权评分存在证据缺陷，授权改善尚无可靠结论。 | [训练配置](configs/retail_sft_restart_qwen3_4b_20261107_v1.json) · [配对评测记录](EVALUATION_REPORT.md#11-月-retail-配对开发评测) |
| 任务执行成功是否足以评价回复？ | 对 48 条取消订单轨迹离线重评，47 条执行正确，其中 15 条仍有回复或中间叙述问题。因此执行奖励只考核可验证的写操作，自由回复质量另行评测。 | [48 条轨迹重评](docs/04_数据治理与后训练/2026-11-09_执行奖励边界与48条离线重评.md) |
| 工具结果能否复现？ | 同一批 20 个 GoalBench Retail 开发任务运行 4 个工具或角色条件，共 80 条脚本轨迹。284 次实际派发的工具调用在固定环境中重执行，结果全部匹配。 | [实验设计与结果](experiments/20261201_retail_factors_v1/README.md) · [回放记录](experiments/20261201_run_management_v1/retail_interfaces.json) |
| 奖励配置能否真正改变训练？ | 两种奖励配方、两个种子共完成 4 次 CPU PPO 训练。独立程序复现了 192 条新采样轨迹、24 个更新步及最终权重。两个种子均未学会按指令切换动作方向。 | [训练对照与独立复算](experiments/20261201_ppo_reward_v1/README.md) |

截至 **2026-12-03**，研究平台归档 **43 次运行、12 张可复算对照表**，覆盖 9 类消融。SFT、拒绝采样微调、DPO、PPO 和在线蒸馏（OPD）在微型 GPT-2 上完成了 CPU 参数更新，GRPO 在标量策略上完成更新。真实 Retail GRPO 的业务收益仍待可比的冻结后测。清理旧入口后，原有 226 项相关回归全部通过，另有 160 项针对受影响模块的检查通过。[阶段进度](IMPLEMENTATION_PLAN.md) · [验收范围](EVALUATION_REPORT.md)

## 快速开始

在仓库根目录使用 Python 3.12、Git 和 Pydantic 2。下面两条命令都可在没有 GPU 或模型 API 凭据的情况下运行。

```shell
python -m research_infra history --status COMPLETED --summary
python -m research_infra demo --config configs/research_counter_v1.json --output output/my_counter_study
```

第一条读取已有实验并校验归档。第二条在两个计数器任务上比较两种提示设置，生成 4 次运行、8 条轨迹。打开 `output/my_counter_study/report/results.html` 查看结果，逐步轨迹和奖励分解在各运行目录下。再次运行时指定新的输出目录。

要重放一次真实 Retail 工具调用，或启动带权重更新的 CPU 实验，见[安装与运行](docs/QUICKSTART.md)。Qwen 训练另需相应的模型、已发布数据和 GPU 环境。

## 代码入口

| 要做的事 | 从这里开始 |
|---|---|
| 执行售后任务、检查写前授权与故障恢复 | [Agent 运行时](agent/README.md) · [工单服务](agent/cases/README.md) |
| 从轨迹构造训练数据、运行 Retail SFT 或 GRPO | [后训练入口](posttrain/README.md) · [配置导航](configs/README.md) |
| 核对任务终态、授权证据与最终回复 | [评测模块](evaluation/README.md) · [共享数据契约](contracts/README.md) |
| 改变一个实验因素，比较多个种子，追溯配置与权重 | [研究平台](research_infra/) · [实验管理与断点恢复](experiments/20261201_run_management_v1/README.md) |
| 深入某一版奖励公式或失败案例 | [Retail 训练与评测技术报告](TECHNICAL_REPORT.md) · [后续实验与证据索引](docs/README.md) |
