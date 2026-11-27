# 单卡CUDA准备与验证边界

日期：2026-10-20，版本0.5.0。本轮只运行CPU测试、CPU微型夹具和只读预检。未安装依赖、未下载模型、未调用付费API、未启动GPU。测试机为torch 2.12.1+cpu，无法提供CUDA实测结论。

## 已实现的接口

- `llm/config.py`：CPU或单张`cuda:0`；CUDA运行额外要求CLI `--allow-gpu`。未授权会在创建输出目录、模型读取和CUDA可用性查询之前拒绝。
- `llm/model.py`、`cache.py`、`rollout.py`、`learner.py`：actor/reference、输入、attention/position、候选Generator、mask/old/advantage使用同一device；float32全参数AdamW，eager attention，microbatch=1。不引入混合精度、LoRA或异步。
- `llm/checkpoint.py`：保持原子目录提交，增加device/dtype绑定与所选CUDA设备的RNG状态。源码/配置变化拒绝续跑。CUDA恢复尚未实测，不承诺跨GPU架构逐位一致。
- `llm/preflight.py`：不导入torch，读取config/tokenizer文件存在性及safetensors文件头；支持标准单文件/分片索引，拒绝目录外分片及索引不一致。不会读完整权重来做完整性验证，也不会构造模型或检查硬件。
- `llm/profiling.py`：按阶段记录CUDA Event；CPU路径为no-op。GPU运行是否成功、模型是否适配工具协议，均不能从预检成功推导。

存储估算基于序列化tensor元素数N：FP32采样actor约4N字节；训练actor+reference+梯度+Adam两个moment约20N字节。共享权重和buffer可能影响该估算；还需额外容纳激活、logits、KV、临时分配及碎片。**不是显存峰值预测或24GB装载保证。**

## 计时如何解释

| 记录 | 含义及边界 |
|---|---|
| `span` | 原有CPU墙钟；CUDA算子提交可能异步，不能直接当GPU计算时间 |
| `cuda_span` | generation_prefill/decode、reference_forward、policy_forward、backward、optimizer_step的同stream Event区间 |
| `cuda_memory` | allocated/reserved及累计peak，单位字节；初始化actor/reference后重置peak，保留常驻基线，不覆盖加载瞬态峰值 |
| summary的`run_wall_seconds_including_load` | 从模型加载之前到末次checkpoint之后 |
| `workload_wall_seconds_including_checkpoints` | 模型/恢复初始化之后，包含采样、校验、更新、profiling读取及checkpoint |

每轮工具响应的首个forward计为prefill，后续forward计为decode；`none`模式的decode仍然重复计算完整前缀，不代表增量解码。各阶段只覆盖相应forward或更新，不包括全部采样分布计算、loss构造、梯度校验、哈希、文件IO。

CUDA Event在rollout组结束及learner更新结束后统一synchronize并读取，待处理上限4096；超过上限会提前flush并标注`event_capacity`。峰值是本次运行累计峰值，不是分阶段峰值。Event区间可能含host launch间隙，不等于纯kernel总耗时或GPU利用率。当前仍有`.item()`、有限值校验和权重哈希带来的同步/CPU传输成本，不用Event之和代替端到端吞吐。

采样/训练失败会尝试写出已记录的计时；计时本身失败时保留原始异常。OOM后可能无法获取完整GPU计时，不能将缺失项补成0。

## 后续上卡顺序（本轮未执行）

1. 在已有环境中完成只读预检。先使用现有tiny夹具确认CUDA设备、cache三模式、behavior/scoring一致性、更新与checkpoint恢复，再换预训练模型。CPU与GPU随机抽样序列不要求逐token相同；数值验证应固定token序列进行replay。
2. 真实模型先纯采样1组×4条、上下文512、每轮最多64新token，最多3轮。检验实际EOS、JSON工具协议、截断和有效组率。当前使用`json-tools-text-v1`，不是模型原生chat template，可能需要另行适配；不要把协议失败当作缓存性能问题。
3. 只有有效组与behavior logprob检查通过后，再做1次GRPO更新和边界恢复。原有logprob阈值1e-4保留，CUDA差异若越界先定位precision/attention/cache，不能为了跑通直接放宽。
4. 正确性通过后，比较none/turn/trajectory：每模式2组热身+5组测量，每组4条，3个seed，共252条（含72条热身）。纯采样固定同一初始权重；各模式/seed使用独立进程和输出目录，轮换模式顺序。短上下文先测，再将context上限升到1024单独消融；上限变大不代表实际历史变长，报告实际token长度分布。
5. 单独比较`profile_gpu=false/true`的端到端耗时，量化埋点开销。调试计时带额外barrier；最终吞吐以关闭详细计时的可比运行作为主结果，阶段分析使用开启计时的配对运行。

执行模板（仅在具体GPU任务获准后使用）：

```powershell
python -S -m mini_agent_rl preflight --config configs/local_lm_cuda.json
# 需先将模板模型路径改为本地模型，并按上述smoke规模缩减配置。
python -m mini_agent_rl llm --config configs/local_lm_cuda.json --output runs/cuda-sample-new --sample-only --allow-gpu
# 去掉sample-only会实际执行训练，不属于只读预检。
```

原始证据由manifest、model_binding、trajectories、updates、events、checkpoints、summary保存。运行时记录torch/transformers、CUDA runtime和GPU名称；正式可比实验还须记录driver、精度设置、实际空闲显存和其他GPU进程。当前没有自动NVML采集。

## 预算与判断标准

- 首轮单卡24GB；FP32模型规模以预检和smoke峰值为准，先从已有的小于或约0.5B模型评估，不以参数量保证适配。8GB可先使用tiny夹具验证代码，不承诺真实0.5B全参数训练可容纳。
- 付费API预算0；租卡尚未授权、未产生费用。建议首轮人工硬上限30分钟：10分钟内完成正确性smoke，余下20分钟用于小样本测量；若协议或OOM失败则停止，不扩大规模。这是运行上限建议，不是预计完成时间；租费需按确认后的小时单价×0.5计算。**CLI尚未实现超时自动停机，不能依赖它执行预算上限。**
- 正确性：组内权重/version一致、cache隔离和失效、mask/因果logprob、reference不变、有效参数更新、恢复消费边界全部通过。GPU恢复用相同设备/软件/精度设置验证，记录误差。
- 性能：报告轨迹/秒、模型token/秒、prefill/decode区间、更新墙钟、端到端墙钟、峰值allocated/reserved、失败/截断数及长度分布。P50/P95报告样本数；每模式60条测量轨迹只能作为初步分布，P95不作稳定结论。
- 缓存采样会出现不同数值路径，不能保证同seed同输出。若轨迹长度/任务成功率明显不同，先固定token replay验证等价，再分析吞吐；不把输出变短当成加速。
- 三seed端到端提升方向一致、幅度超过配对运行波动、正确性通过且显存可接受，才支持缓存优化结论；否则报告没有测到稳定收益。此时不推进异步调度。

## 反向审查

这些变化解决“代码硬编码CPU、无法区分CUDA阶段、上卡前缺少廉价预检”的问题，没有证明GPU瓶颈已解决。最简单的下一步是单卡同步基线与缓存对照，不需要Ray或新的训练框架。真实模型工具协议、FP32内存开销、逐候选权重哈希、同步校验都有可能比KV缓存更决定吞吐，必须实测后排序。

## 本轮验证产物

- 新增13项针对性测试通过；完整75项通过。标准库模式27项通过、48项可选依赖测试明确跳过；Ruff通过。
- 原有预算溢出测试调整为合法配置（单轮3token、总预算3token），仍检验工具结果放不下时的异常和cache释放，没有取消该拒绝路径。
- `python -S`只读预检通过；CPU微型夹具完成8条轨迹、2次更新，两次参数均改变、reference均不变。不是预训练模型能力证明。
- CUDA计时器使用Mock进行记录/flush/失败路径测试；不证明真实CUDA数值或性能。CPU训练测试允许PyTorch内部查询CUDA可用性，但拒绝Event、synchronize及CUDA RNG操作。
- [测试和产物摘要](../runs/cuda-prep-20261020-v1/verification.json)、[完整测试日志](../runs/cuda-prep-20261020-v1/tests-final.txt)、[预检结果](../runs/cuda-prep-20261020-v1/preflight.json)、[CPU smoke结果](../runs/cuda-prep-20261020-v1/cpu-smoke/summary.json)。

测试摘要绑定当前包源码SHA、依赖版本和原始产物SHA。记录中保留初轮失败日志及修复后的最终日志，不覆盖先前版本的实验目录。没有修改父项目既有业务代码。
