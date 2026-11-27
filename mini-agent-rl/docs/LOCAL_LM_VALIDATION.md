# 本地因果语言模型采样与GRPO验证

日期：2026-10-19；版本：0.3.0。仅本地代码、CPU集成测试和微型模型smoke。没有模型下载、付费API或GPU训练。

## 本轮接通的链路

```text
本地safetensors + fast tokenizer
→ 初始prompt token IDs
→ 模型logits / temperature / multinomial逐token采样
→ 真实EOS → JSON解析 → 环境工具执行
→ 单独编码工具观察并追加，mask=0
→ 完整采样组及终局reward
→ reference / policy因果logprob重算
→ GRPO组内advantage + clipped objective + KL
→ microbatch=1累积整组梯度 → clip → AdamW
→ 发布新版本 → 模型/reference/optimizer/RNG/checkpoint
```

这是新的 `llm` 命令；原toy标量demo和autograd对照保留。父PolicyAgent项目的业务、训练和配置未改动。

## 配置与接口

- 模板：`configs/local_lm_cpu.json`，必须把 `model_path` 换为实际本地目录。
- 支持CPU float32、全参数AdamW、microbatch=1、完整组同步更新；暂不支持GPU、LoRA、多组累积或异步采样。
- 采样只有temperature缩放，使用完整词表；不隐式启用top-k/top-p。每candidate独立Generator。
- 明确使用 `json-tools-text-v1` 文本协议，尚未接不同模型的原生chat template。
- 每轮重新计算完整prefix，没有KV复用。每组/候选进行权重摘要核对；当前优先正确性，尚未优化吞吐。
- actor采用eval关闭dropout，训练forward仍有autograd；reference复制初始actor并冻结。
- `--sample-only` 不创建optimizer/reference副本，不更新权重，不写训练checkpoint。
- 模型加载固定 `local_files_only=True`、`trust_remote_code=False`、`use_safetensors=True`；设备不是CPU或model_path不是本地目录会被拒绝。

Trajectory新增 `prompt_token_ids`、`tokenizer_sha256`。实际生成token（含EOS）不重新编码；只有工具返回/宿主分隔符单独编码并置mask=0。模型输出的JSON被解析用于执行，但规范化后的JSON不能替代原始采样token。

## 故障与训练正确性

| 情况 | 当前处理 |
|---|---|
| 无效JSON、无效业务工具选择 | 合法结束的模型失败轨迹，reward=0 |
| 输出未遇EOS耗尽预算 | 整组中断，不伪造EOS、不补reward=0 |
| 超出上下文/工具返回预算 | 整组中断，保存partial token和transition |
| 环境系统异常 | 保留为运行失败，不能转换成业务失败 |
| tokenizer/权重版本/组身份不匹配 | 进入loss前拒绝 |
| behavior与当前模型重算logprob差异>1e-4 | 当前组不执行optimizer；已累积梯度清除 |
| checkpoint文件或运行契约变化 | 恢复前拒绝 |

环境现在用专门的 `InvalidToolAction` 区分业务无效动作。普通ValueError/RuntimeError等运行异常不能被宽泛捕获后奖励为0。

因果shift从初始prompt最后一个位置开始预测completion；temperature与采样保持一致。old/ref/advantage均不回传梯度。每条loss除以完整组大小，防止microbatch=1导致梯度放大n倍；已与整组目标求导作数值对照。

## 实际测试模型与边界

使用本地创建的一层GPT-2：**22,240参数**，CPU float32，fast WordLevel tokenizer。每个JSON工具请求由两个实际tokenizer片段组成，再生成真实EOS；三轮有效轨迹包含9个模型生成token。

Transformer骨干随机初始化，输出头通过构造得到可稳定测试的特定协议分布；最终提交正确/错误答案仍由模型logits的multinomial采样决定。这个任务专用夹具不是自然训练得到的工具Agent，更不是预训练小模型能力或泛化结果。

夹具源码：`tests/lm_fixture.py`。它只在测试和本地smoke中使用，生产 `llm` runner不导入测试代码、不注入答案、不限制允许的采样token。

环境记录：Python 3.12、PyTorch `2.12.1+cpu`、Transformers `4.57.3`。本机无PEFT，本轮未安装新依赖。

## 验证结果

### 自动化测试

- 完整依赖环境：**43 passed，0 skipped**。
- 其中新增语言模型测试16项，覆盖真实多轮采样、分词/EOS、因果shift、参数更新、固定reference、整组/微批梯度等价、错配logprob/tokenizer/权重拒绝、系统错误传播、截断/超窗隔离、纯采样不更新、AdamW恢复和文件损坏拒绝。
- `python -S` 标准库路径：17 passed，26 skipped；跳过的是10项Torch测试和16项语言模型测试，不冒充已通过。
- Ruff：All checks passed。

回归发现Windows下对只读文件句柄调用fsync会失败，已改为对新建checkpoint文件使用读写句柄后提交。没有删除完整性检查来规避失败。

### 独立CPU smoke

证据目录：`runs/local-lm-smoke-20261019-v2/`。

| 检查 | 结果 |
|---|---|
| 纯采样 | 1组，4条，0次更新 |
| 训练 | 2组，8条，2次AdamW更新 |
| 第一组reward | `[0, 1, 0, 1]` |
| 第一组clip前梯度范数 | `0.06719223409891129` |
| 第一组真实模型参数变化 | 已确认，前后权重SHA不同 |
| 采样/训练logprob最大误差 | 该smoke为0；代码允许阈值1e-4，不外推其他模型 |
| reference变化 | 未变化 |
| 第1步checkpoint恢复到第2步 | 与连续运行的最终权重/版本摘要一致 |

第二组因任务数值变化，任务专用夹具未泛化，reward全0、梯度范数为0，但AdamW的历史动量仍使参数变化。这正说明参数变化不等于该批存在有效奖励学习信号，更不等于模型效果提升。

v1为单token工具请求的开发记录，保留；最终证据引用包含多token JSON的v2。

## 复现与产物

```powershell
cd D:\PolicyAgent-PostTrain\mini-agent-rl
$env:CUDA_VISIBLE_DEVICES=''
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:TEMP=(Resolve-Path runs/test-temp).Path
$env:TMP=$env:TEMP
& C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe -m unittest discover -s tests -v
```

`runs/test-temp` 需先创建。本地smoke驱动保存在 `runs/llm-validation-20261019-v1/run_smoke.py`，输出目录必须新建；它引用测试夹具且阻断socket连接。

- [独立smoke验证](../runs/local-lm-smoke-20261019-v2/verification.json)
- [训练manifest](../runs/local-lm-smoke-20261019-v2/training/manifest.json)
- [真实轨迹](../runs/local-lm-smoke-20261019-v2/training/trajectories.jsonl)
- [逐更新指标](../runs/local-lm-smoke-20261019-v2/training/updates.jsonl)
- [测试/源码/产物校验索引](../runs/llm-validation-20261019-v1/verification.json)

Checkpoint目录保存actor/reference safetensors、optimizer.pt和manifest；先校验摘要，再以 `weights_only=True` 加载optimizer。临时目录不可恢复，原始日志不作为恢复水位。当前仅验证单进程CPU的更新边界恢复，不声称跨设备或分布式exactly-once。

尚未验证：本地预训练0.5B等模型的行为、原生chat template、LoRA、GPU精度/显存、长上下文性能、Retail接入。没有启动这些任务。
