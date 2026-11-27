# 架构与算法边界

## 一次更新的数据流

1. Controller从自己的RNG生成Task seed和4个candidate seed，记录调度事件。
2. WeightPublisher提供不可变PolicySnapshot。版本和内容摘要共同标识policy，只比较版本不够。
3. 每个candidate新建环境，生成Decision，执行tool，记录Transition。环境观察mask为0，模型动作mask为1。
4. 每条候选即时保存raw；只有全部候选完成，才形成RolloutGroup。
5. Buffer校验任务、组、版本、权重摘要、候选序号、sample ID、token/logprob/mask与真实transition一致性。
6. Learner对该组计算优势并执行一次标量SGD。没有跨更新采样或样本复用。
7. Controller发布新版本，ack该组，保存包含RNG与消费水位的checkpoint。

本版本一个group对应一个update。未来增加多组梯度累积时，必须显式表示update所含group，不能将两组n=4合并成一个n=8来算优势。

## 三类数据身份

- `run_id`：逻辑训练，恢复后保留。
- `attempt_id`：每次启动独立。旧尝试中checkpoint之后的raw只作诊断。
- `group_id / sample_id`：逻辑采样组和组内候选，恢复重算可以重现同一身份。

`PolicySnapshot.state_json`是不可变字符串。教学策略仅包含一个logit；未来LLM适配器应使用权重/adapter文件引用与摘要，不能把完整模型塞进JSON。`WeightPublisher`当前仅验证版本递增并交付快照，不包含RPC、GPU拷贝或KV失效逻辑。

## 教学目标函数

组内优势：

```text
A_i = (R_i - mean(R)) / (sample_std(R) + 1e-4)
rho_it = exp(logp_new_it - logp_behavior_it)
KL_it = exp(logp_ref_it - logp_new_it) - (logp_ref_it - logp_new_it) - 1
L = sum(mask_it * [-min(rho_it*A_i, clip(rho_it,1-eps,1+eps)*A_i) + beta*KL_it])
    / (group_size * max_completion_tokens)
```

`token_loss_and_gradient`给出loss及对new logprob的解析导数；测试用有限差分检查正负优势、clip区间内外和KL。ToyLearner再通过Bernoulli链式法则得到logit梯度，用标量SGD更新。

当前每组立即消费一次且版本严格一致，因此初始ratio=1，clipping通常不活跃。这不等于梯度为0；“ratio detach后的old值”与“new logprob”有不同求导角色。本例没有实现多轮reuse/off-policy校正。

reference logit冻结为初始值。lookup/add动作由脚本决定、logprob为0；只有submit正确/错误的概率可训练。符号token是教学编码，不包含LLM工具参数的完整序列，也没有自然语言prompt tokenization。这一编码不能直接用于真实LLM训练。

## 失败与恢复

- 环境或预算异常：抛RolloutFailure，保存部分transition，不伪造reward；该组不进入Learner。
- 事件/产物写入失败：运行停止；发生原始异常时观测错误不替代原异常。
- Buffer满：抛BufferError表示背压，当前同步Controller不会继续塞入任务。
- checkpoint只在buffer排空的更新边界保存，使用临时文件、flush/fsync、replace。单writer假设；不宣称断电与所有文件系统场景绝对持久。
- 恢复加载一个完整checkpoint到新目录；参数、reference、RNG、数据cursor、消费记录一起恢复。标量SGD没有momentum张量。
- 原始日志、更新事件和checkpoint并非一笔跨文件事务；checkpoint才是恢复水位。未提交的更新后缀在恢复时重新执行。

## 已增加的PyTorch路径（2026-10-19）

`learner_factory`按可选配置 `learner=analytic|torch` 选择实现，默认analytic不导入torch。policy backend仍为toy_scalar，因此对照只改变Learner计算方式。

`TorchToyGRPOLearner`把实际token/mask/logprob转为CPU tensor，用PyTorch独立计算组内均值和样本标准差，再计算clipped loss和KL。old/ref/advantage使用detach；观察及padding先置为安全占位值，再进行指数运算。执行 `zero_grad → backward → 检查有限性 → optimizer.step`，最后导出新快照。

checkpoint保存真实SGD state_dict。当前SGD无momentum，state为空是正常情况；param_groups中的LR和其他开关仍逐项校验和恢复。PyTorch版本、dtype/device和冻结reference不匹配时拒绝恢复。Torch路径没有随机tensor操作，采样仍使用已保存的Python RNG；不能据此声称已支持随机神经网络层的完整RNG恢复。

## 本地因果语言模型路径（2026-10-19）

`llm` CLI独立于toy demo，复用Task/Decision/Transition/Trajectory、完整组Buffer、Events和源码绑定。扩展Trajectory保存初始prompt token IDs与tokenizer摘要；旧toy路径继续使用原字段默认值。

模型通过 `AutoModelForCausalLM/AutoTokenizer.from_pretrained` 从本地加载，显式禁止联网、远端代码和非safetensors模型权重。训练actor与采样共享同一模型对象；reference是初始actor的冻结副本。actor始终eval以关闭dropout，但训练forward仍保留autograd。默认CPU；0.5.0新增显式授权的cuda:0适配，尚未上卡验证。

采样按温度缩放后的完整词表分布逐token抽样，使用candidate独立torch.Generator。没有隐藏top-k/p过滤。默认none模式每次forward完整prefix；2026-10-20新增turn/trajectory缓存，见下节。实际生成IDs及EOS原样保留，工具/宿主后缀单独tokenize后追加，mask=0；不把最终messages重编码替代采样序列。

Learner在完整组上计算advantage，以microbatch=1逐轨迹forward/reference/backward。因果shift从 `prompt_length-1` 的logits预测第一个completion token。温度与采样一致，old/ref/advantage不回传梯度。每条loss除以组大小，组内累积完成后clip gradient并执行一次AdamW。训练前要求行为logprob与当前模型重算误差不超过1e-4。

无效JSON/工具选择由模型导致，按环境终止的0分轨迹保存。生成截断、上下文溢出、工具返回放不下、系统异常中止整组且不分配reward；已生成候选与partial token/transition保留作诊断。

神经模型checkpoint采用临时目录→最终目录提交，包含actor/reference safetensors、AdamW state、Torch/Python RNG、消费水位及文件哈希。恢复先校验文件、依赖版本、配置/源码和初始模型/tokenizer，再用 `weights_only=True` 读取optimizer。未提交目录不允许恢复。

## KV缓存生命周期（2026-10-20）

`GenerationSession`只属于一个backend及一个sample。`processed`记录实际进入KV的token前缀；`expected_prefix`记录已经发出的完整历史，二者不能混用。

```text
刚生成EOS时：
  processed = 历史 + 本轮生成token（不含最后EOS）
  expected_prefix = 历史 + 本轮全部生成token（含EOS）
下一轮：
  delta = 尚未forward的EOS + 新增工具结果/assistant分隔符
  attention_mask长度 = cached_length + len(delta)
  cache_position / position_ids = [cached_length, ..., full_length-1]
```

turn模式在EOS后释放KV，仍保留append-only历史检查；trajectory模式跨工具等待保留KV。两者使用同一个采样器、相同RNG与温度，不通过删token或重编码获得“加速”。

候选结束/异常通过finally释放session；更新/恢复前使所有存活session失效。新候选重新建session，缓存不写入checkpoint。policy版本/摘要、参数常规in-place修改、backend/sample身份、历史变化或cursor错配都会拒绝继续。

当前是同步单线程backend：支持不同候选的顺序交错和独立缓存，不支持共享backend并行forward。重入会被拒绝；未实现线程安全调度。外部绕过接口的 `.data` 修改不在支持契约内。

已验证普通完整prefix缓存；未验证批量padding、滑窗/分页、offload、量化缓存。Learner/reference前向始终关闭cache。

## 仍待扩展/验证

1. 预训练指令模型原生chat template；当前使用明确冻结的json-tools-text-v1文本协议。
2. LoRA/adapter、GPU混合精度与显存优化；CUDA float32全参数适配代码已实现，待上卡验证。
3. 缓存的真实预训练模型/GPU性能测量、批量推理与吞吐优化；已有CPU数值/生命周期验证。
4. 超出单组更新的多组累积、异步调度、跨版本样本策略。
5. 真实预训练模型/独立任务的行为评测及后续GPU smoke。

Environment/Policy/Learner通过Protocol分离，是接入边界；尚未完成的后端没有提供能静默回退到toy的假实现。
