# 从骨架系统学习RL Infra

每一课都按“输入/输出 → 运行 → 看证据 → 改一个变量 → 回归”的顺序进行。

| 顺序 | 阅读入口 | 动手任务 | 必须能解释 |
|---|---|---|---|
| 1 | contracts、arithmetic、toy | 跑demo，画出一条三步trajectory，核对mask | policy输出、环境观察、reward各来自哪里 |
| 2 | rollout、buffer | 将max_steps改小，观察failure与缺失的update；用新输出目录 | 为什么失败轨迹不能随便补0分进入完整组 |
| 3 | learner | 手算一组reward的A；检查有限差分测试；观察参数变化 | advantage、old/reference、KL、clip、固定长度分母 |
| 4 | weights、controller | 比较连续两组的版本/摘要；故意交付旧组 | on-policy要求什么，版本号为什么不能代替权重摘要 |
| 5 | checkpoint、恢复测试 | 在第1次更新后停止并恢复，对比连续运行 | checkpoint水位、RNG、重复消费、未提交raw后缀 |
| 6 | observability、events | 比较环境与learner墙钟，不把嵌套span相加 | 吞吐分母、阶段时间、真实瓶颈和观测局限 |
| 7a（已实现） | torch_learner、verify-autograd | 同一标量目标使用autograd，与解析梯度逐项核对 | tensor loss、detach、mask/padding、backward、optimizer恢复 |
| 7b（已接通，微型夹具验证） | llm/model、rollout、learner、checkpoint | 跑本地tiny GPT-2测试，核对真实token/logprob与AdamW恢复 | 因果shift、生成/评分一致性、模型/观察mask |
| 7c（待验证） | local_lm_cpu配置、模型协议 | 在明确预算后验证预训练小模型，再接LoRA/GPU | 真实模型行为、chat template、显存 |
| 7d（已实现，CPU验证） | llm/cache、verify-cache | 比较none/turn/trajectory，检查EOS与工具后缀增量 | KV cursor、attention mask、候选隔离、版本失效、梯度等价 |
| 8（待实现） | 新后端与调度实验 | 注入工具长尾，测量后实现有界并发 | barrier、背压、并发隔离、数据顺序 |
| 9（待实现） | Retail适配器 | 接真实任务、固定Reward与评测 | Infra核心和业务策略各自负责什么 |

## 建议验收成果

- 能从 `task_scheduled` 跟踪一个sample进入group、update与checkpoint。
- 能区分“权重有变化”“采样成功率变化”“模型泛化改善”。目前只支持第一项的toy证据。
- 能说明为什么观察token不参与策略loss，以及它仍可能占上下文计算。
- 能说明为什么只有一个GPU也需要版本、缓冲和恢复契约。
- 能通过实验反驳“所有等待都应该异步化”“保存权重就能恢复训练”等判断。

CPU标量autograd、微型因果模型及三种缓存模式的本地验证已完成，详见 `AUTOGRAD_VALIDATION.md`、`LOCAL_LM_VALIDATION.md`、`CACHE_VALIDATION.md`。预训练模型效果和GPU性能仍待验证。
