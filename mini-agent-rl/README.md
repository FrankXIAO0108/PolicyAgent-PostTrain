# Mini Agent RL

一个从CPU开始学习单卡Agent RL基础设施的独立项目骨架。

**当前提供标量教学闭环，以及本地因果语言模型的采样/GRPO链路。** 标量路径支持标准库解析梯度和PyTorch自动微分；语言模型路径保留实际生成token、执行JSON工具调用、计算组内奖励并执行全参数AdamW更新。语言模型链路目前只用本地微型GPT-2协议夹具在CPU验证。CUDA适配和计时代码已实现、尚未上卡验证；预训练模型效果、LoRA、异步调度和Retail均未验证或接入。

默认示例固定执行 `lookup → add → submit`，只学习提交正确答案还是错误答案的概率。它没有学习工具选择或数学能力，不能作为LLM训练成果。

## 立即运行

要求Python 3.11及以上。默认示例及基础测试只用标准库；PyTorch测试在依赖缺失时明确跳过，不自动安装或回退。

```powershell
cd D:\PolicyAgent-PostTrain\mini-agent-rl
python -m mini_agent_rl demo --config configs/toy.json --output runs/demo
python -m unittest discover -s tests -v
```

默认3次更新、每组4条轨迹。输出目录必须不存在；再次运行请使用新目录。`pyproject.toml`提供独立打包元数据，直接运行无需安装本包。

整个目录可复制到其他位置运行。测试包含“复制到临时目录、移除PYTHONPATH、使用 `python -S` 禁用site-packages”的独立运行检查。项目不导入父仓库代码；默认解析Learner不需要tau2、TRL或torch。

## PyTorch自动微分与对照

使用已有PyTorch环境执行；所有tensor强制在CPU上，使用float64进行数值核对：

```powershell
python -m mini_agent_rl demo --config configs/toy_torch.json --output runs/torch-demo
python -m mini_agent_rl verify-autograd --output runs/autograd-parity
```

`verify-autograd`覆盖3个初始参数、3个随机seed，每个配置两种Learner各运行4次更新，并检查PyTorch断点恢复。它输出原始轨迹、逐更新指标、checkpoint和误差报告。训练目标与环境保持相同，不是性能benchmark或模型提升实验。

当前机器上已有PyTorch的解释器为 `C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe`；tau2专用venv不含torch。可将上述命令的 `python` 换成对应解释器。若沙箱临时目录不可写，先将 `TEMP` 和 `TMP` 指向项目内新建的 `runs/test-temp`，再运行测试。验证范围见 [自动微分验证记录](docs/AUTOGRAD_VALIDATION.md)。

## 本地语言模型采样与GRPO

`configs/local_lm_cpu.json` 是配置模板，`model_path` 必须换成已经存在的本地模型目录（config、fast tokenizer、safetensors权重）。它不会下载模型。当前使用float32、全参数训练、每组完整采样后一次更新；模型必须能遵循项目的 `json-tools-text-v1` 文本协议。

```powershell
# 以下命令会实际运行所选本地模型；先配置路径和资源预算。
python -m mini_agent_rl llm --config configs/local_lm_cpu.json --output runs/lm-sampling --sample-only
python -m mini_agent_rl llm --config configs/local_lm_cpu.json --output runs/lm-training
python -m mini_agent_rl llm --config configs/local_lm_cpu.json --output runs/lm-resumed --resume runs/lm-training/checkpoints/update-0001
```

纯采样不建optimizer、不更新参数、不保存训练checkpoint。真实训练保存actor/reference safetensors、AdamW state、RNG和消费水位。配置中的 `updates` 在纯采样模式表示采样组数，在训练模式表示更新次数；一组对应一次更新。

### 单卡准备与只读预检

```powershell
# 只读元数据，不加载模型、不探测CUDA；需先配置已有的本地模型路径。
python -S -m mini_agent_rl preflight --config configs/local_lm_cpu.json
```

`configs/local_lm_cuda.json` 提供单卡模板。CUDA必须显式指定 `device=cuda:0` 并在执行时传入 `--allow-gpu`；仅写配置不会启动GPU。`profile_gpu=true` 开启CUDA Event分阶段记录及显存峰值。CPU默认路径不创建CUDA Event。具体计时含义、运行步骤、预算和验收标准见 [单卡准备说明](docs/GPU_PREPARATION.md)。本轮未启动CUDA执行。

离线测试命令（需要已有torch/transformers/safetensors/tokenizers，不联网）：

```powershell
python -m unittest discover -s tests -p test_llm.py -v
```

测试夹具由一层微型GPT-2加一个人工构造的输出头组成，用于稳定覆盖三轮工具协议；它不是预训练模型能力评测。采样确实经过模型logits与multinomial，训练确实经过模型forward/backward和AdamW；不会用脚本结果冒充模型生成。详见 [本地语言模型验证](docs/LOCAL_LM_VALIDATION.md)。

## 三种采样缓存模式

语言模型配置可选 `cache_mode`，默认 `none`，保持旧配置行为：

| 配置值 | 行为 |
|---|---|
| `none` | 每个生成token重新forward完整prefix，作为正确性参照 |
| `turn` | 一次回复内复用KV，EOS后释放；下一轮重新prefill完整历史 |
| `trajectory` | 一条轨迹内跨工具轮复用KV，只forward尚未处理的EOS和工具/宿主后缀 |

缓存按候选独占，绑定backend、sample ID、策略摘要和参数版本。历史必须append-only；结束、异常、预算耗尽、训练更新或checkpoint恢复时清理缓存。Learner仍使用 `use_cache=False`，训练token/mask/reward公式不变。

已完成CPU微型GPT-2三模式等价验证，并对照原生 `Transformers.generate(use_cache=True)`；随机微型Qwen2另覆盖RoPE/cache_position。没有GPU性能结论。详见 [缓存验证记录](docs/CACHE_VALIDATION.md)。

本地数值对照入口（每种模式采样后做一次CPU诊断更新，仅允许≤100万参数的小模型）：

```powershell
python -m mini_agent_rl verify-cache --config runs/local-lm-smoke-20261019-v2/config.json --output runs/cache-parity-new
```

上例复用此前生成的本地测试模型，不下载模型。输出包含三模式原始轨迹、缓存工作量/存储计数、loss/gradient/参数误差；它不是吞吐Benchmark。对预训练模型应使用显式配置的 `llm --sample-only`，在预算批准后另做真实基准。

## 完整闭环

```mermaid
flowchart LR
    T[Task与随机种子] --> C[Controller]
    C --> R[RolloutWorker]
    R <--> E[独立Environment]
    R --> B[完整组Buffer]
    B --> L[ToyGRPOLearner]
    L --> W[WeightPublisher]
    W --> R
    L --> K[Checkpoint]
    B --> K
    C --> O[Events与Manifest]
```

同步执行顺序：冻结本组policy → 收集4条轨迹 → 验证组/版本/mask → 领取组 → 更新参数 → 发布新版本 → 确认消费 → 保存checkpoint。下组采样使用新版本。

## 代码导航

| 文件 | 输入→输出 | 当前能力 |
|---|---|---|
| `contracts.py` | task/action/observation → immutable trajectory/group | token、mask、logprob、终止及身份校验 |
| `interfaces.py` | Protocol定义 | Environment、Policy、Learner接入边界 |
| `environments/arithmetic.py` | Task/Decision → StepResult | 私有状态、reset、三步工具任务 |
| `policies/toy.py` | observation + snapshot + RNG → Decision | 脚本前两步，末步Bernoulli采样 |
| `rollout.py` | task + policy + seeds → group | 顺序采样、步数/token预算、异常中止、环境关闭 |
| `buffer.py` | 完整group → leased group → ack | 容量背压、重复消费与旧版本拒绝 |
| `learner.py` | group → metrics + 新snapshot | 标量SGD、GRPO优势、采样KL及clipped loss |
| `torch_learner.py` | 同一group → tensor loss/backward/SGD | CPU float64自动微分；old/ref/advantage显式detach |
| `learner_factory.py` | config/checkpoint → Learner | 可选后端、运行版本与optimizer/reference恢复检查 |
| `llm/model.py` | 本地模型目录 → actor/reference与采样器 | local-only加载、完整词表采样、精确因果logprob |
| `llm/rollout.py` | task → 带prompt和tokenizer绑定的轨迹 | 真实token拼接、JSON工具执行、传输失败隔离 |
| `llm/learner.py` | 完整组 → 真实模型参数更新 | 组内advantage、模型token loss、reference KL、微批累积 |
| `llm/checkpoint.py` | 模型/optimizer/消费水位 → 原子目录 | safetensors及安全optimizer加载、恢复前哈希检查 |
| `llm/cache.py` | 候选历史 → 增量forward与KV生命周期 | 三模式、位置/mask、版本/前缀/候选隔离 |
| `llm/verify_cache.py` | 固定小模型配置 → 数值与工作量对照 | token/logprob/梯度/参数校验，不宣称实测加速 |
| `llm/preflight.py` | 本地配置及权重文件头 → 存储/采样规模估算 | 标准库只读，无模型加载或GPU探测 |
| `llm/profiling.py` | CUDA阶段边界 → event区间与allocator峰值 | 已实现，CPU替身测试；真实CUDA尚未验证 |
| `weights.py` | 新snapshot → 下一组policy | 同进程版本发布；不是GPU通信 |
| `checkpoint.py` | 完整更新状态 → 原子文件 | 校验摘要、配置/源码绑定、边界恢复 |
| `observability.py` | 阶段边界 → JSONL | CPU墙钟及错误事件，无GPU指标 |
| `controller.py` | config →完整运行产物 | 串起全部模块，独立输出目录 |

## 查看哪些产物

运行后的 `runs/demo/`：

```text
manifest.json                  配置、源码摘要、seed、运行范围
trajectories.jsonl              每条候选的动作/观察/token/mask/reward
updates.jsonl                  reward、advantage、loss、gradient、参数更新
events.jsonl                   各阶段墙钟、task与种子、版本/提交事件
checkpoints/update-0001.json    更新完成后的状态、RNG、消费记录
checkpoints/update-0002.json
checkpoints/update-0003.json
summary.json                   完成次数、最终参数与checkpoint路径
```

异常时另存 `failure.json`。已生成的候选日志不代表已训练，更不代表checkpoint已经提交。日志中run_id标识逻辑训练，attempt_id区分恢复尝试；重算的逻辑sample ID可以相同，不能把不同尝试的raw日志直接拼成训练数据。

## 练习断点恢复

```powershell
python -m mini_agent_rl demo --output runs/part --stop-after 1
python -m mini_agent_rl demo --output runs/resumed --resume runs/part/checkpoints/update-0001.json
```

恢复仍使用原配置的总更新数3，因此只执行余下2次更新。配置和核心源码必须与checkpoint一致；改动后应开启新运行。

当前支持**更新边界的确定性恢复**，测试比较了与不中断运行的最终参数和reward序列。没有实现中途GPU恢复、Adam状态、跨进程事务、自动崩溃恢复或分布式exactly-once。checkpoint之后未提交的raw后缀必须排除并重算。

## 学习路径与下一阶段

按 [学习路线](docs/LEARNING_PATH.md) 从一次轨迹开始，逐步走到更新、版本、恢复与性能。接口及算法边界见 [架构说明](docs/ARCHITECTURE.md)，已有/未有能力和原项目抽取关系见 [实现边界](docs/STATUS.md)。

标量解析梯度与PyTorch自动微分对照、微型因果语言模型的真实生成/更新链路已经实现。CUDA适配/计时已补齐本地代码；下一阶段是在明确资源预算后进行单卡正确性smoke和真实模型协议适配，再测三模式收益。Retail最后作为环境与Reward适配器接入。新增代码使源码摘要发生变化，旧版本checkpoint按原规则拒绝直接恢复，历史产物保留。

本骨架没有引入Ray、verl、slime、vLLM或SGLang。后续按测量结果选择适配，不以框架数量衡量完整性。
