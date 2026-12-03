# Agent Training, Evaluation & Research Infrastructure

第一版在原仓库增加离线研究层。它能够运行受控实验、核对真实历史轨迹、计算训练信号并链接到原始证据。默认示例使用 CPU。工程依赖、历史能力和实现选择记录在 [架构审计](ARCHITECTURE_AUDIT.md) 和 [实施计划](IMPLEMENTATION_PLAN.md)。

## 数据如何流动

~~~mermaid
flowchart LR
  Config[假设 / 配置 / 种子] --> Tracker[实验管理]
  Data[版本化数据与配比] --> Agent[工作负载 / Agent]
  Prompt[Prompt 组件与固定控制] --> Agent
  Tracker --> Agent
  Agent --> Raw[原始轨迹与证据]
  Historic[冻结的 Retail 文件] --> View[版本化 episode / step]
  Raw --> View
  View --> Replay[工具重执行 / 状态差分]
  View --> Eval[评测与失败候选]
  View --> Reward[奖励分量]
  Reward --> Credit[动作 / token 信用]
  Credit --> Train[训练目标适配器]
  Raw --> Train
  Replay --> Files[每次运行独占的产物]
  Eval --> Files
  Train --> Files
  Files --> Compare[配对对照 / 多种子统计 / 论文复现记录]
~~~

## 模块依赖

~~~mermaid
flowchart TD
  CLI[research_infra CLI] --> Demo[demo / studies]
  CLI --> History[trajectory / replay]
  Demo --> Inputs[datasets / prompts]
  Demo --> History
  Demo --> Outputs[evaluation / failures / rewards]
  Demo --> Signal[credit / teacher / training]
  Demo --> Runs[tracker / analysis]
  Signal --> Mini[mini-agent-rl / 既有 GRPO 组归一化]
  History --> Old[evaluation.trace_projection / historical_replay / tau2]
  Inputs --> Gate[已发布的 SFT manifest / tokenizer]
  Runs --> Contracts[contracts 哈希与来源接口]
  Old --> Contracts
~~~

### 实验及证据

每次运行有独立 ID。manifest 记录研究假设、实验/变体、完整 settings、因子、seed、argv、项目提交、实际工作源码哈希和环境版本。上游 commit 按工作负载填写；纯 mock 对上游没有运行时依赖，该字段为 null。result 记录状态、实测耗时、成本、指标和产物 SHA-256。读取器核对配置、结果摘要和每一项文件哈希。哈希用于检查数据一致性，真实性来自可信发布的外部摘要或原始证据。进程被杀时目录可能只含 STARTED，读取结果不能推断进程仍在运行。

九类研究实验共用 [run_study](research_infra/studies.py)。design 指定 study、kind、hypothesis、settings、factors、seeds 和 variants。每个 variant 用配置路径给出因子的新值，其余设置被冻结。runner(config, directory) 执行该变体并返回 metrics、artifacts 和 cost_usd。自建模型、数据包或 trainer 应将版本及额外源文件摘要放入 settings 或 binding。成对的质量/规模实验和工具/角色实验各有一个重复执行的公共基线，可分别核对权重与行为一致性。[全部实验的验收索引](IMPLEMENTATION_PLAN.md)

比较器校验同一研究、源码、控制项、指标集合、变体一致性与 seed 集合，拒绝将同一变体的重复 seed 当成独立观测。每项指标给出可计算 seed、均值、样本标准差（n < 2 时为空）和所有变体共同有值的 seed/均值。原始运行、失败文件及其摘要都能从 comparison.json 找到。CSV/Markdown 供查阅。基准数据有自己的训练、开发、冻结评测边界。

history 默认递归检索 experiments 下由 tracker 创建的运行，可按研究、类型、状态与 run ID 过滤。指定 --root 可查询其他输出目录；相同 ID 的相同副本只计一次，冲突副本报错。compare 与 register-paper 也接受跨目录的根，并继续校验各自的配对和证据条件。

新运行的 result.resources 记录 wall_seconds、本进程所有线程的 CPU 时间、采样次数及进程树 RSS 采样峰值。RSS 需要 psutil，采样值可能遗漏短时峰值或重复计入共享页。若当前进程已初始化 PyTorch CUDA，记录按设备采样的 allocated/reserved bytes；GPU 利用率和未观测设备保留 null。API 费用保存在 cost_usd。只有显式提供 settings.resources.compute_usd_per_wall_hour 才会按时长生成计算费用估算，历史结果保持原值。

checkpoints 列出已绑定的本地策略、价值头、引用的起始 checkpoint 或无权重记录，并标明能否重载和续训。inspect-checkpoint 可直接检查研究权重目录，或用原配置核对 mini-agent-rl 原生断点；resume 将受支持的原生训练恢复到新目录。例如使用原始配置与已完成更新的原生 scalar 断点执行下列命令。研究 safetensors 权重不包含优化器状态，不能据此精确续训。[实现](research_infra/checkpoints.py)

~~~powershell
python -m research_infra inspect-checkpoint --checkpoint $checkpoint --config $originalConfig
python -m research_infra resume --checkpoint $checkpoint --config $originalConfig --output $newDirectory
~~~

### 轨迹及评测

研究 JSONL 每行是一条 episode。experiment_id + episode_id 唯一标识记录，step_id 从零连续编号，action_id 在 episode 中唯一。记录时间、终止、模型、动作、工具、状态、奖励、费用等可观测字段。未测量的数值为 null。默认存储身份、原文件摘要和指针，隐藏自然语言、工具参数和状态原文。计数器使用整数字段白名单。自定义工作负载可通过 PayloadProfile 明确允许保留的数值、布尔值和枚举；未列出的字段在写入时移除。schema_version 标识格式，读取器另外识别本仓库旧的未版本化 JSONL，拒绝未知版本。

mock 回放从初始状态重执行工具，单步模式先重建前缀。Retail 导入复用旧 projector，投影后的 action 维度对应 assistant 消息或每个实际 tool call。仅有记录时展示 RECORDED_ONLY。提供原始文件时核对内容绑定并用固定 tau2 内存环境重执行工具。不同类型的消息和缺失的历史快照可能只支持观察。回放中的 MATCH 表示复现了记录的动作结果。

统一读取器也接受 GoalBench Retail 原生 gzip；导出的 v2 记录绑定压缩文件 SHA、行号和事件指针。专用裁决保留在 episode 层并带 PROVISIONAL 状态，未派发请求和已执行工具分别统计。tau2 原始模拟的 agent/user 费用来自各自原始记录；judge 费用另与对应模拟的调用回执、任务汇总逐项核对。三方证据齐全时给出总费用。Agent 输入与输出独立统计已测调用数及小计；缺少某方向回执则该方向完整总量为空。经固定版本、模拟模式和消息特征证实的编排器开场消息不进入模型调用分母。[角色账单](research_infra/tau2_accounting.py) · [原生轨迹投影](research_infra/goalbench_trajectory.py)

| 指标 | 计算单位和分母 |
|---|---|
| task_success_rate | 有终局裁决的 episode，成功数除以已判定数 |
| step_success_rate | 有独立步骤裁决的动作，成功动作数除以已判定动作数 |
| tool_selection_accuracy / argument_validity | 分别按有工具选择参考或参数校验的工具调用统计，两种证据独立 |
| policy_violation_rate / unauthorized_action_rate | 分别统计有 policy 或 authorization 裁决的动作，包括相应违规数和分母 |
| state_consistency | 有预期状态对照的动作中，通过对照的比例 |
| average_steps / latency_seconds | 每 episode 的动作数均值；耗时只取有实测值的 episode |
| execution_cost_usd / input_tokens / output_tokens / token_consumption | 覆盖当前整个组的已记录成本或模型用量；有缺项时总量为空，并给出部分观测小计和覆盖数 |

每个指标保存 numerator、denominator、missing、scope、unit 和 aggregation。对跨组分析使用 evaluate_groups。插件实现 Metric.observations，逐个返回实测值或 None。参考动作对齐和自动规则只能提供对应规则的结果。失败定位按版本化优先级每一步生成一个主要候选，保留所有触发字段。终局失败且没有已定位的步骤时，step_id 为空。review_finding 输出单独的人工记录，原始规则结果仍可核查。

### 数据、Prompt 和奖励

- DatasetRegistry 接收合成样本及有 SHA-256 绑定的发布输入。Retail 接入既有 manifest；研究视图仅采样训练 split，核对任务/实体/内容跨 split 重叠。难度和类别来自显式标签。质量筛选使用已提供的分数以及确定性的结构、重复与泄漏检查。未评分样本用 null。sample_mixture 提供行均匀、不放回的固定比例以及随机加权三种方式。WeightAdapter 接受来源容量及 seed，返回来源权重；TPE、进化搜索及梯度重加权可独立接入。不同 run 记录数据预算与选中行摘要。
- 样本数、序列 token、监督 token 和训练器实际消费量分别记录。真实 chat-template 数据使用 released_token_counts。需要核对训练消耗时，用 consumed_batch 从 collated batch 的 attention_mask 和 labels 记账，再以 with_training_consumption 绑定已完成 run 的完整日志。多轮训练中的重复曝光计入实际消费。模型合并参数由原模型合并工具管理。
- PromptRegistry 保存版本化模板，component_variants 生成单项/组合，run_ablation 为每个变体提供新的控制配置副本。结果含实际文本、模板与 prompt 哈希及计数所用 tokenizer。默认计数器使用明确标识的 UTF-8 字节编码；真实模型统计需要该模型 tokenizer 或服务端 usage。
- score_episode 组合终局、工具、参数、政策、状态、证据和效率七类信号。分量记录输入、版本、触发条件、范围、权重及策略。任何有权重且缺失的分量都会令组合奖励为空。reward_summary 报告分布、总体方差、与终局的配对相关性及高奖励失败样本线索。该线索需要人工调查。在线 Retail 奖励仍由其原有专用规则和 transport gates 决定。

### Token、模型监督与目标函数

Token 保存位置、ID、可选文本、episode/step/action、mask、终止原因和每个已计算数值的来源。教师观测可以是文本、选中 token 的分数、top-k 或全量 logits。完整 KL 要求同一词表、同一因果前缀与双方全量分布。冻结的本地 GPT-2 为每条学生序列做一次前向计算，按位置返回观测。[本地教师](research_infra/local_teacher.py)

HttpTeacher 通过项目协议 policyagent-teacher-score-v1 向配置的评分端点 POST 精确的提示和已生成 token IDs。客户端核对整份请求摘要、服务声明的模型版本、词表、能力以及逐位置前缀摘要。响应只提供文本时保留原文；top-k 未包含所选 token 时对应分数为空。只有完整 logits 才可用于全词表 OPD。回环端点与直连教师的数值及实际单步更新已比对；第三方公网服务另需按其能力和协议验收。[客户端与协议](research_infra/http_teacher.py) · [可复跑的本机 HTTP 验收](experiments/20261201_http_teacher_v1/verify_loopback.py)

EpisodeTextTeacher 用普通供应商请求体发起一次同步请求，保留整段文本以及源 episode、请求体和原始响应的摘要。回复可以是纯文本、JSON 字符串或嵌套 JSON 中指定的文本字段。没有供应商回显的身份信息留空，token 对齐、概率和训练信号留空。[接口及验收](experiments/20261201_episode_teacher_v1/README.md)

| 信号 | 来源或计算 |
|---|---|
| logprob / old_logprob / reference_logprob | 当前模型、采样时行为策略、参考模型对实际 token 的测量；模型、角色和前缀单独绑定 |
| reward | 来自显式评分；episode 规则仅给最后一个动作 token，step/action 规则按该区间的有效 token 数均分，token 规则精确定位。观测 token 被 mask |
| advantage | outcome 使用经计算的组相对优势；process 只在有局部奖励且有对齐基线的位置做减法 |
| loss | 由具体算法计算。SFT 在被监督动作位置使用负对数似然；研究目标计算与参数更新分开记录 |

稀疏终局归因会遗漏早期动作，按跨度均分会降低长动作的单 token 权重。组优势无法独立定位因果责任，过程优势依赖基线准确性。更换信用规则时保留同一份原始 logprob 及原奖励。

| 适配器 | 输入、采样与训练反馈 | 当前可执行范围 |
|---|---|---|
| SFT | 已选监督 token、模型 logprob、mask | CPU NLL / 逐 token 损失；真实权重训练见 posttrain.sft |
| RSFT | 学生独立采样，按工具执行结果筛选，保留原始输出 token 及来源 | CPU 去重、预算检查、真实 SFT 更新与重载执行评测。保留完整候选池供复核。[实测](experiments/20261130_rsft_cpu_v1/README.md) |
| DPO | 同一提示下两条通过执行复核的相反动作，按策略和冻结参考的完整回复 logprob 计算偏好目标 | CPU AdamW 参数更新、候选来源核验、模型重载与新任务评测。[实测](experiments/20261201_dpo_ppo_cpu_v1/README.md) |
| GRPO | 同题、同组、同采样策略的完整 rollout 和 reward | 组优势与 clipped objective；已有 Retail 训练器，另有实测 CPU 标量策略更新 |
| PPO | 当前行为策略的真实温度采样、终局回报、冻结的旧概率与价值；每轮在该批轨迹上优化后重新采样 | CPU actor/critic 共同更新、独立保存并绑定价值头、重载策略和执行评测。[实测](experiments/20261201_dpo_ppo_cpu_v1/README.md) |
| OPD | 每轮当前学生自由生成动作，冻结教师对相同前缀评分 | 已接通 CPU AdamW 更新、checkpoint 重载和工具重评。全词表 KL 按生成 token 加权，训练前后另用同一组保留前缀比较。[实测](experiments/20261130_opd_cpu_v1/README.md) |

以上适配器共享 evaluate_objective 及外部 episode 评测。训练算法的业务收益须由另行绑定的训练产物和冻结评测验证。旧模型的 checkpoint 与资源统计继续由原训练器、mini-agent-rl 的 checkpoint/observability 模块管理。

PPO 的实际更新已接入 score_episode。配置中声明分量、权重及可选步数预算，训练器保留逐分量证据，再把单位区间分数映射为有符号终局反馈。每个采样轮次使用当前学生，复评使用共同冻结任务。标量 GRPO 的 v2 导出仅在实际测得时才填写 Token.loss；用于比较的 SFT NLL 明确存入独立诊断文件。[奖励训练验证](experiments/20261201_ppo_reward_v1/README.md) · [token 字段说明](experiments/20261201_scalar_token_contract_v2/README.md)

### 论文复现登记

register-paper 将论文标题、URL、方法、原假设/设置/结果与本地复现配置、差异、本地观测、改进实验、未验证主张及结论分字段保存。每条本地结果需给出已完成运行的 run_id 和实测指标，登记器保存相应配置及结果摘要。修订生成新记录。DPO 示例用实际训练中的策略和参考 logprob 重算论文公式 (7)，另行标注原论文基准成绩未复现。[已绑定的 DPO 登记](experiments/paper_registry/5c00b70a7f6e47a2091b2b4c31fab1226607539fb0f72e9e314029963214d902.json) · [原论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/a85b405ed65c6477a4fe8302b5e06ce7-Paper-Conference.pdf)
