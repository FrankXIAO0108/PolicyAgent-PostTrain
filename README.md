# PolicyAgent-PostTrain

**电商多步工具智能体的后训练与可靠性评测。**

[快速开始](#快速开始) · [原提示词进度](IMPLEMENTATION_PLAN.md) · [系统设计](#系统设计) · [训练与评测](#训练与评测) · [技术报告](TECHNICAL_REPORT.md) · [文档](docs/README.md)

PolicyAgent-PostTrain 基于 [τ²-bench Retail](https://github.com/sierra-research/tau2-bench)，围绕订单取消、商品修改、退换货与退款等场景，连接教师轨迹构造、多步 SFT、在线 GRPO 和失败分析。

项目同时检查 **任务是否完成、写操作是否获得授权、最终告知是否符合真实状态**。一次工具调用返回成功，并不足以回答这三个问题。

## 核心能力

- **研究实验**支持数据配比、Prompt 和奖励消融、逐步回放、Token 信用分配与多种子比较。[架构与指标口径](ARCHITECTURE.md)
- **Retail Agent** 支持售后交互、政策检索、写前授权和故障恢复。[运行时](agent/README.md) · [政策与工具](agent/policy/README.md) · [工单演示](agent/cases/README.md)
- **后训练与评测**覆盖教师轨迹、数据发布、多步 SFT、在线 GRPO 和失败分析。[后训练](posttrain/README.md) · [评测](evaluation/README.md) · [共享接口](contracts/README.md)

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

严格评测分别检查终局状态、过程授权和最终告知，证据不足时保留待审状态。训练中的 Terminal Reward 和分层 Reward 按轨迹计分。公式与案例见[技术报告](TECHNICAL_REPORT.md)。

## 快速开始

### 研究平台

在项目根目录使用 Python 3.12、Git 和 Pydantic 2。已有固定 tau2 环境时可直接运行。新环境先执行以下安装命令。

~~~powershell
python -m pip install "pydantic>=2,<3" pytest
~~~

~~~powershell
python -m research_infra demo --config configs/research_counter_v1.json --output output/my_counter_study
python -m research_infra history --root output/my_counter_study/runs --status COMPLETED
python -m research_infra training-demo --output output/my_scalar_update --seed 0
python -m pytest -q tests/test_research_integration.py
~~~

第一次命令生成逐步 JSONL、工具回放、奖励分解、token 信用、失败候选和检验分母，以及 report/ 下的 HTML、JSON、CSV 和 Markdown。training-demo 使用独立 mini-agent-rl 的标量策略执行一次 CPU 更新，保留采样时的真实 logprob。重复实验时指定新目录。

**运行一次真实的 SFT 数据配比对照。** 在装有 PyTorch、Transformers 和 safetensors 的 CPU 环境执行以下命令。它从零初始化微型 GPT-2，对两种来源配比做等预算训练，再加载各自的 checkpoint，在相同保留任务上自由生成并执行工具动作。全程可离线运行。[配置](configs/research_sft_mixture_v1.json) · [实测结果](experiments/20261130_sft_mixture_cpu/README.md)

~~~powershell
python -m research_infra.sft_mixture --config configs/research_sft_mixture_v1.json --output output/my_sft_mixture
~~~

对已封存的 SFT 模型输出，使用以下命令比较末 token 与动作区间的奖励分配。核验命令直接从归档的 token 证据复算两个结果表。[实验与分母](experiments/20261130_credit_assignment_v1/README.md)

~~~powershell
python -m research_infra.credit_study --config configs/research_credit_assignment_v1.json --output output/my_credit_study
python -m research_infra.credit_study --verify output/my_credit_study
~~~

用同一批本地 checkpoint 做 **On-Policy Distillation（OPD）** 时，学生每轮重新生成动作，冻结教师在学生实际访问的前缀上给出完整词表分布。下列 CPU 实验同时运行冻结学生对照，并在新任务上比较工具执行成功率和师生分布差异。[实测与复现](experiments/20261130_opd_cpu_v1/README.md)

~~~powershell
python -m research_infra.opd_study --config configs/research_opd_cpu_v1.json --output output/my_cpu_opd
~~~

**拒绝采样微调（RSFT）** 会从本地学生实际采样，重新执行工具检验成功候选，去重后直接训练原始生成 token。以下命令用同一份候选池运行 RSFT 和冻结学生对照。[配置](configs/research_rsft_cpu_v1.json) · [实测结果与候选去向](experiments/20261130_rsft_cpu_v1/README.md)

~~~powershell
python -m research_infra.rsft_study --config configs/research_rsft_cpu_v1.json --output output/my_cpu_rsft
~~~

**DPO 与 PPO 的配对实验**从同一 SFT checkpoint 分别训练，使用相同保留任务。DPO 消费已执行的偏好对，PPO 在线采样并更新策略和价值头。训练步数、生成 token 和优化 token 曝光分别记录。[对照结果与复核命令](experiments/20261201_dpo_ppo_cpu_v1/README.md)

~~~powershell
python -m research_infra.preference_study --config configs/research_dpo_ppo_cpu_v1.json --output output/my_dpo_ppo
~~~

**四类单因素消融。** 第一条命令在 CPU 上分别改变训练标签质量和微型 GPT-2 宽度；第二条用固定 tau2 环境，在 20 个脚本售后开发任务上分别改变工具和角色。新实验使用新目录。[SFT 结果](experiments/20261201_sft_factors_v1/README.md) · [Retail 结果](experiments/20261201_retail_factors_v1/README.md)

~~~powershell
python -m research_infra.sft_factors --config configs/research_sft_factors_v1.json --output output/my_sft_factors
& 'D:\tau2-bench\.venv\Scripts\python.exe' -m research_infra.retail_study --config configs/research_retail_factors_v1.json --output output/my_retail_factors
~~~

取得已有 run 的轨迹后，可对同一份数据重算奖励或检查某一步。

~~~powershell
$run = (Get-ChildItem output/my_counter_study/runs -Directory | Select-Object -First 1).FullName
python -m research_infra reward-ablation "$run/episodes.jsonl" --weights configs/research_reward_ablation_v1.json --output output/my_reward_study
python -m research_infra replay "$run/episodes.jsonl" --task-id plus-three --step-id 1
~~~

真实历史回放需安装固定版本的上游环境，见[安装与运行](docs/QUICKSTART.md)。以下示例只读取原文件，所有新文件写入 output。

~~~powershell
$py = 'D:\tau2-bench\.venv\Scripts\python.exe'
$env:POLICYAGENT_TAU2_ROOT = 'D:\tau2-bench'
$raw = 'experiments/20260722_110504_retail_baseline20_trial1_deepseek/task_59/returned_results.json'
& $py -m research_infra import-tau2 $raw --output output/task59_projection.jsonl
& $py -m research_infra replay output/task59_projection.jsonl --source $raw --step-id 0
~~~

### 跨实验查询、资源与 checkpoint

在项目根目录可直接检索 experiments 下各层的研究运行。历史记录会核对产物哈希。下面的第二条命令在 CPU 上实载 PPO 策略与对应价值头。

~~~powershell
python -m research_infra history --summary
python -m research_infra checkpoints --run-id 322e949f65d74be2b99cf79842d07af2 --validate-load
~~~

历史输出保留各自原有的测量口径。新运行在 result.json 的 resources 中记录进程 CPU 时间和采样内存；安装 psutil 时可观察进程树 RSS。带优化器、随机数状态和进度的 mini-agent-rl 原生断点支持 inspect-checkpoint 与 resume。只有权重的产物可重新加载用于评测。[能力、计费口径和续训命令](ARCHITECTURE.md#实验及证据)

固定的 Retail 环境也可直接处理原生 GoalBench 压缩轨迹。这里筛选一条换货任务并重放实际派发的工具调用。

~~~powershell
$native = 'experiments/20261201_retail_factors_v1/tool/runs/70417c54e6c440e987700afeb549fa8a/retail_episodes.jsonl.gz'
& $py -m research_infra query $native --task-id feasible_exchange
& $py -m research_infra replay $native --task-id feasible_exchange
~~~

奖励配方可直接送入 PPO 进行参数更新和重评。整段黑盒反馈则有独立的 episode 文本入口，普通供应商可返回 UTF-8 纯文本或配置路径下的 JSON 字符串。相关命令见[训练奖励配方对照](experiments/20261201_ppo_reward_v1/README.md)和[整段文本教师](experiments/20261201_episode_teacher_v1/README.md)。

架构、依赖图、算法接口与指标口径见 [ARCHITECTURE.md](ARCHITECTURE.md)。实际运行、截图、测试结果和已验证边界见 [EVALUATION_REPORT.md](EVALUATION_REPORT.md)。

### 原项目冻结证据演示

在仓库根目录运行 `python -m src.project_summary`，即可查看冻结的 Retail 基线、状态差分、失败归因与 Guard 检查。JSON 导出、环境安装与回放命令见[安装与运行](docs/QUICKSTART.md)。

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

实验记录绑定代码、配置、数据、模型和随机种子。跨版本比较的条件见[研究架构](ARCHITECTURE.md)，冻结输入和实测结果见[文档与证据导航](docs/README.md)。

## 参考

- [τ²-bench](https://github.com/sierra-research/tau2-bench)：Retail 交互环境与评测基础。
- [TRL](https://github.com/huggingface/trl) 与 [PEFT](https://github.com/huggingface/peft)：后训练与参数高效微调。
- [CommerceAgentBench](https://github.com/Accio-org/CommerceAgentBench)：业务工作流评测与任务级 Verifier 的设计参考。
