# 三种KV缓存模式与本地正确性验证

日期：2026-10-20；版本：0.4.0。本轮仅本地代码与CPU测试，没有下载模型、使用GPU或调用付费API。

## 1. 交付范围

在 `llm` 采样链路增加可选配置 `cache_mode`：

- `none`：保留原完整prefix重算，默认值。
- `turn`：标准轮内KV复用，每次工具交互后重新prefill。
- `trajectory`：跨工具轮保留候选专属KV，增量处理新增上下文。

无缓存、轮内缓存、跨轮缓存使用同一个temperature/full-vocabulary采样逻辑与candidate RNG。训练目标、Reward、loss mask、reference和微批累积没有改变。训练阶段不使用KV cache。

## 2. 关键实现

代码：`mini_agent_rl/llm/cache.py`、`model.py`、`rollout.py`。

| 边界 | 实现与验证 |
|---|---|
| 最后生成的EOS尚未在KV中 | 单独记录processed cursor与完整已发出历史；下一轮输入包含pending EOS |
| 追加工具观察 | 只forward未缓存的EOS及工具/宿主后缀，实际生成token不重新编码 |
| 位置与attention mask | mask覆盖缓存+新增token；cache_position及position_ids使用绝对未padding位置 |
| 候选隔离 | 每candidate独立session/cache tensors；错误backend/sample身份拒绝借用 |
| 历史变化 | append-only校验覆盖尚未缓存的EOS，前缀修改会清理并拒绝 |
| 权重/版本变化 | 版本摘要及参数修改计数绑定；训练更新、checkpoint恢复前使所有session失效 |
| 异常与预算 | 正常结束、异常、token/context/observation预算耗尽均释放KV |
| 训练边界 | actor/reference评分和backward前向始终use_cache=False |

缓存不序列化到checkpoint，恢复后重新prefill。相同backend仅支持同步单线程调用；重入拒绝，不声称线程安全并行调度。外部通过`.data`绕过参数修改计数的写入不在支持契约内。

缓存使用Transformers原有past_key_values接口，没有重写attention kernel。普通full-prefix缓存已验证；滑窗、分页、offload、量化、batch padding及GPU路径未验证。

## 3. 数值验收与公平基线

测试使用已有22,240参数的本地GPT-2协议夹具，JSON工具调用由多个实际token组成。另用随机微型Qwen2的固定prefix回放覆盖RoPE/cache_position。

预设容差：

| 对象 | 标准 |
|---|---|
| 夹具下生成token、mask、Reward、停止原因 | 完全相同 |
| logprob | 绝对误差≤1e-4 |
| GRPO loss | 绝对误差≤1e-6 |
| GRPO梯度 | 绝对误差≤1e-6；测试另结合相对容差 |
| 更新后参数 | 绝对误差≤1e-5 |
| Qwen2固定prefix logits | atol/rtol=1e-5 |

增加了与原生 `Transformers.generate(use_cache=True)` 的轮内基线对照：相同种子、temperature、top_k=0/top_p=1，核对每轮生成token和logprob。它证明本地夹具上的采样语义一致，不代表已测出相对原生generate的GPU速度。

浮点误差下，任意真实模型的随机采样并不保证逐token相同；固定prefix logits/logprob回放与实际采样回归必须一起看。本轮没有扩大这个结论。

## 4. 实测工作量与结果

独立对照：每种模式固定初始权重采样2组、共8条轨迹；所有采样完成后，仅对第一组做一次诊断GRPO更新。每模式重新加载相同本地权重，不让训练改变后续对照样本。

PyTorch `2.12.1+cpu`，Transformers `4.57.3`，CPU float32。独立对照产物见 `runs/cache-parity-20261020-v1/`。

| 指标 | none | turn | trajectory |
|---|---:|---:|---:|
| 轨迹数 | 8 | 8 | 8 |
| 实际模型forward次数 | 60 | 60 | 60 |
| forward输入token总数（含重复） | 3348 | 1136 | 488 |
| 每轮首次forward输入token总数 | 1096 | 1096 | 448 |
| 轮内后续decode输入token总数 | 2252 | 40 | 40 |
| 跨轮复用前缀token计数 | 0 | 0 | 648 |
| 单session峰值KV tensor存储 | 0 | 16,384 bytes | 16,384 bytes |

trajectory相对turn减少约57.0%的forward输入token。这是**执行工作量计数**，不是FLOPs、耗时或吞吐提升比例。KV tensor字节不是GPU峰值显存；none为0表示没有保留的KV对象，不表示attention不使用临时内存。trajectory在工具等待期间保留KV，而turn在EOS后释放。

这次夹具对照的最大logprob/loss/梯度/参数误差均为0，token/mask/Reward一致，所有缓存session均关闭。该结果仅适用于已保存的CPU夹具与配置。

实际运行仍包含完整权重摘要检查、Python调度和工具开销；未来GPU基准必须计入这些成本。当前没有真实预训练模型/GPU吞吐结论。

## 5. 自动化验证

- 全套：**62 passed，0 skipped**。
- 新增缓存测试19项，包含候选顺序交错、物理cache tensor不共享、错用session、pending EOS、prefix/cursor破坏、版本/参数变更、更新/恢复清理、异常清理、重入拒绝、训练无cache、梯度等价、原生generate基线和Qwen2 RoPE回放。
- `python -S`：17项标准库测试通过，45项依赖相关测试明确跳过。
- Ruff：All checks passed。
- turn/trajectory模式各自的checkpoint恢复结果与连续运行权重摘要一致。

## 6. 复现

配置中显式设置 `cache_mode` 后，原 `llm --sample-only` 或训练命令即可使用。默认仍为none，不静默改变旧配置。

微型模型数值验证命令（会在CPU做每模式一次诊断更新，不保存训练checkpoint）：

```powershell
cd D:\PolicyAgent-PostTrain\mini-agent-rl
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe -m mini_agent_rl verify-cache `
  --config runs/local-lm-smoke-20261019-v2/config.json --output runs/cache-parity-new
```

该配置引用之前保存的本地夹具；输出目录必须新建。`verify-cache`仅用于≤100万参数的小模型数值诊断，不作为真实模型性能基准。

- [三模式对照结果](../runs/cache-parity-20261020-v1/summary.json)
- [配置、源码与容差](../runs/cache-parity-20261020-v1/manifest.json)
- [测试与产物校验索引](../runs/cache-validation-20261020-v1/verification.json)
- [完整测试日志](../runs/cache-validation-20261020-v1/tests_final.txt)

本轮只修改mini-agent-rl目录，父项目既有修改保留。下一阶段才是在预算批准后对真实模型测GPU耗时、吞吐、显存及不同上下文长度的收益。
