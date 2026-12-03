# 研究基础设施验收报告

本轮接口修复另有[主动 PPO 奖励训练](experiments/20261201_ppo_reward_v1/README.md)、[标量 token 损失语义](experiments/20261201_scalar_token_contract_v2/README.md)、[整段文本教师](experiments/20261201_episode_teacher_v1/README.md)、[统一 Retail 接口](experiments/20261201_run_management_v1/retail_interfaces.json)和[断点恢复](experiments/20261201_run_management_v1/lm_resume_check.json)的实测记录。研究运行总数为 43，资源字段只对新采集的运行报告。

本轮相关回归按测试项去重，共 **226 项通过**。固定 tau2 环境的基础设施与运行管理组 79 项、CPU 训练组 100 项、HTTP 教师组 37 项、Retail 原始证据专项 10 项。另从全局归档复算 12 张对照表，并逐一重载 30 个有权重来源的运行条目。[全局核验与复现命令](experiments/20261201_run_management_v1/README.md)

2026-12-03 在清理后的本地工作区按上述四组重跑，分别通过 79、100、37、10 项。另跑 8 个受清理影响的测试文件，160 项通过，其中两个测试还分别核对了 20 个陈述与订单状态案例、18 个操作参数确认案例。两组案例直接调用现役判定函数。历史交付核验再次得到 Trial-1 成功 16/20，任务 59 的 5 次工具调用均回放匹配。

原始提示词逐阶段的当前完成情况见[进度对照表](IMPLEMENTATION_PLAN.md)。下文的 7 次运行是首次交付的验收批次。后续另有 [4 次 CPU SFT 训练](experiments/20261130_sft_mixture_cpu/README.md)、[2 次真实 token 信用分配](experiments/20261130_credit_assignment_v1/README.md)、[4 次 OPD 与冻结学生对照](experiments/20261130_opd_cpu_v1/README.md)和[4 次 RSFT 与冻结学生对照](experiments/20261130_rsft_cpu_v1/README.md)。

2026-12-01 新增 [6 次 DPO、PPO 与冻结学生的配对运行](experiments/20261201_dpo_ppo_cpu_v1/README.md)。六种训练适配器均已完成首版的小规模真实参数更新验证。

同日封存[标签质量和模型规模的 8 次 CPU 训练](experiments/20261201_sft_factors_v1/README.md)、[工具与角色的 4 次 Retail 执行](experiments/20261201_retail_factors_v1/README.md)。九种研究消融都可以追溯到配置、原始观测和对照表。相关回归 190 项通过，包含固定 tau2 环境下的 74 项、模型与训练侧的 95 项、HTTP 教师的 21 项。另有[本机 HTTP 工程验收](experiments/20261201_http_teacher_v1/transport_check.json)及一条基于既有 DPO 运行的公式级核验，范围见[总进度](IMPLEMENTATION_PLAN.md)。

2026-11-30，Windows，Python 3.12.10，Pydantic 2.12.4。交付包含 7 次有独立 manifest 和结果哈希的离线运行，以及对历史 Retail Trial-1 的只读复核。新实验的外部模型调用为 0，API 费用为 0 美元。

## 11 月 Retail 配对开发评测

11 月 7 日的 Qwen3-4B 实验使用 18 个固定开发任务，每个模型、每个任务各执行 4 次。Base 成功 32/72，SFT checkpoint-100 成功 43/72。按相同任务、种子、开场和初始数据库配对，双方都成功 27 组，仅 SFT 成功 16 组，仅 Base 成功 5 组，双方都失败 24 组。SFT 的超窗结束从 0 增至 5。授权评分存在证据校验缺陷，此结果仅支持这批任务上的成功率比较。

本次核对依据为本地归档 `sft_paired_eval_20261107/analysis/comparison.json`，对应协议 SHA-256 为 `d057311bee9328017e9e5ca43a32e4f90819c1a6e23dde1e128dfac24b44fa70`。仓库提供[训练配置](configs/retail_sft_restart_qwen3_4b_20261107_v1.json)，完整配对轨迹保存在本地。该实验独立于 12 月统计的 43 次研究平台运行。

## 首批研究平台实验结果

| 验证 | 实际输入 | 实际结果 |
|---|---|---|
| 数据准备 | 两个合成来源共 3 行，手动配比 50% / 50% | 去重后 3 行，通过筛选 3 行，实际各选 1 行。按示例 UTF-8 编码，输入加目标 53 个字节 token、监督目标 11 个。此批次用于演示数据准备，训练消费量为空。 |
| Prompt 消融 | 两个任务、两个组件设置、seed 7/11，共 4 次运行、8 条轨迹 | 每个 seed 的 baseline 终局成功 1/2，逐步成功 3/4；verify 为 2/2 和 4/4。两个 seed 均复现相同结果。 |
| 失败与回放 | baseline 在 plus-three 写入 delta=1，目标是从 2 加到 5 | 每个 baseline 运行产生 1 个 step 1 的状态跟踪候选。所有 8 条轨迹的 16 个工具动作均可原样重放，包括没有达成目标的那步。 |
| 奖励重评分 | 固定 seed 7 的两条 baseline 轨迹，共 2 次评分运行 | 单用终局奖励，平均值 0.5。等权加入逐步状态分后是 0.625。任务结果和动作完全相同。 |
| 真实采样信号 | 既有 mini-agent-rl 标量策略，同一任务 4 条 rollout，seed 0 | 实际奖励为 [1, 0, 1, 1]，读到 12 个动作 token 的行为 logprob，24 个环境 token 被 mask。一次原生 SGD 更新将 Bernoulli logit 从 0 调到 0.0058582033593。 |
| 历史导入 | 20 份冻结的 Retail returned_results.json | 终局成功 16/20，301 个 assistant 动作，其中 184 次工具调用。已判定的逐步成功数分母为 0，返回 null。4 个失败只有终局证据，失败步骤保持未知。 |
| Retail 工具复现 | 冻结任务 59，固定上游 commit 的内存数据库 | 5 个真实记录的工具动作在本地重执行后返回值匹配；另 5 个消息步骤仅展示记录。未重新生成用户或模型回复。 |

计数器的 verify 开关直接改变脚本如何计算 delta，参照目标由环境单独判定。上表的差异验证了控制变量、记录和评分链路。两个 seed 的确定性重复不能估计语言模型能力或不确定性。标量更新验证了真实策略信号与更新接口，六类 CPU 目标的验证范围见[训练适配说明](ARCHITECTURE.md)。

运行证据见[逐项对照与各次运行 ID](experiments/20261130_research_infra_v1/counter/report/comparison.json)、[奖励对照](experiments/20261130_research_infra_v1/reward/report/comparison.md)、[标量更新及文件摘要](experiments/20261130_research_infra_v1/scalar/runs/cb0de9a99ddc438f98e5aacffe26cc74/training/summary.json)和[历史复核结果](experiments/20261130_research_infra_v1/verification_after_privacy_fix.json)。

![Edge 渲染本次实际结果页，包含四个运行 ID 和六个指标](experiments/20261130_research_infra_v1/counter/report/actual-results.png)

图为本机 Edge 对本次[HTML 结果页](experiments/20261130_research_infra_v1/counter/report/results.html)的真实截图，尺寸 1200 × 850。浏览器渲染输入取自生成页的实际字节。表格和运行 ID 已与 JSON 对照。

## 各阶段测试

| 阶段 | 使用的证据 | 实测 |
|---|---|---|
| 0 修改前审计 | 原轨迹/回放/失败 102，原数据发布/消融 16，原奖励/token/smoke 48 | 166 passed，数据组另有 9 个通过的 subtests |
| 1 契约与 tracker | test_research_trajectory、test_research_tracker。覆盖旧版本、重复、类型、准入、篡改、隔离与中断状态 | 4 + 6 passed，tracker 文件还覆盖阶段 10 |
| 2–4 回放、指标、失败 | test_research_replay、evaluation、failures。覆盖真实工具前缀、零分母、七种候选、复核与原文绑定 | 3 + 2 + 9 passed |
| 5–6 配比与 Prompt | test_research_datasets、prompts。覆盖精确采样数、预算、跨 split、trainer 实际消费、外部文本输入、组件隔离 | 12 + 3 passed |
| 7–9 奖励、信用、训练 | test_research_rewards、credit、training。覆盖缺证、组合、组内归一、模型/词表/因果前缀不匹配、教师能力和真实 CPU 更新 | 7 + 9 + 6 passed |
| 10–11 研究管理、集成 | tracker 文件中的配对种子统计、结果导出、论文登记；test_research_integration 从 CLI 执行数据准备直到结果核验，并重评分 | 端到端 1 passed；tracker 的 6 项已在阶段 1 计数 |

新增测试合计 **62 passed**，Ruff 通过。阶段计数按测试文件划分，一个参数化测试可以产生多个测试项。测试日志见[最终测试记录](experiments/20261130_research_infra_v1/final_tests.txt)。

旧仓库回归使用固定 tau2 环境和本机已有的可选依赖。首次整批收集缺 matplotlib；拆出绘图测试后，主体运行得到 2551 passed、23 skipped、123 failed、72 errors，另有 120 个通过的 subtests。定位到了两个环境问题：Windows 的 unittest 环境恢复会移除空 Git 配置值，以及固定 tau2 环境缺少部分训练依赖。195 个失败或错误的测试项全部通过了分组复跑。134 项在新进程的固定 tau2 环境通过，61 项在兼容的本机训练依赖环境通过。绘图单测 4 项通过。此计数保留首跑和重跑的区别；可选组的更广泛复测与这些记录有重叠。见[逐项重跑摘要](experiments/20261130_research_infra_v1/legacy_retry_summary.json)。

## 对抗式复核与运行边界

- 检查了跨实验混入不同控制项、重复 seed、缺失指标使用不同 seed 子集、直接修改结果、未授权字段持久化和写入中断。实现会核实来源和覆盖范围，拒绝不符合声明的数据。只有符合配对口径的 seed 进入 paired_mean。
- 实际 Retail 回放时发现上游调试日志会打印数据库对象。最终调用将上游置于独立进程，父进程只读取结构化摘要。修复前后的 20 任务复核 JSON 逐字节一致。Windows 报告发布也改为继承项目目录权限；屏幕截图已通过实际读取核验。七次已归档运行保留生成时的 [回放源码](experiments/20261130_research_infra_v1/replay_at_run.py.txt)和[导出源码](experiments/20261130_research_infra_v1/analysis_at_run.py.txt)，与当时的 manifest 哈希一致。
- 多模型 GPU 训练、PPO/OPD 大模型权重更新、付费教师服务和真实论文效果复现均未在本次交付中执行。TPE、进化搜索及梯度重加权有权重适配接口，还需接入相应优化器。历史业务数据继续使用原有审阅、回放和发布门禁。

### 复核命令

~~~powershell
$py = 'D:\tau2-bench\.venv\Scripts\python.exe'
$env:POLICYAGENT_TAU2_ROOT = 'D:\tau2-bench'
$tests = Get-ChildItem tests -Filter test_research_*.py | Select-Object -ExpandProperty FullName
& $py -m pytest -q -p no:cacheprovider @tests
& $py -m scripts.verify_research_delivery
& $py -m ruff check research_infra scripts/verify_research_delivery.py @tests
~~~

核验脚本读取七次运行的配置、结果和绑定产物，重算两张对照表，核对运行源码或归档快照，再读取历史原始记录并重放任务 59。运行新实验的安装及命令见 [README](README.md)。
