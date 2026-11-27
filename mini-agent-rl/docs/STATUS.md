# 当前实现与原项目关系

更新日期：2026-10-20；这是独立项目骨架，源码放在PolicyAgent工作区内以便本地管理，运行不依赖父仓库。

| 能力 | 当前状态 |
|---|---|
| 同步多轮工具rollout | 已实现：确定性算术环境与标量随机策略 |
| 完整组/重复/版本/token mask校验 | 已实现，含拒绝路径测试 |
| GRPO目标与参数更新 | 已实现标量教学参考；非LLM训练，非TRL复现验收 |
| PyTorch自动微分 | 已实现可选CPU float64 Learner；与解析目标对照，含mask/detach和恢复验证 |
| 组容量背压 | 已实现满队列拒绝；没有异步调度 |
| 权重发布 | 已实现同进程快照和版本；没有GPU/RPC同步 |
| Checkpoint恢复 | 已实现更新边界恢复；无中途optimizer/生成恢复 |
| 观测 | CPU墙钟已验证；CUDA Event与allocator峰值已实现但未上卡验证；无NVML利用率 |
| 本地因果语言模型 | CPU真实采样和GRPO已接通，微型GPT-2协议夹具验证；预训练小模型未运行 |
| KV采样缓存 | none/turn/trajectory三模式及生命周期已实现，CPU正确性/数值对照通过；GPU吞吐未测 |
| 单卡CUDA后端 | 显式授权、device输入/RNG/checkpoint适配已实现；仅CPU回归通过，尚未上卡验证 |
| 只读运行预检 | 标准库读取配置及safetensors文件头，不探测GPU；显存估算不保证可装载 |
| LoRA/TRL | 未接入；当前神经网络训练使用float32全参数AdamW |
| Retail/用户模拟器/Policy Verifier | 尚未移植，业务逻辑继续由原项目持有 |
| 分布式/容器/continuous batching | 未实现，当前不需要 |

## 从PolicyAgent借鉴和保留的边界

- 沿用已验证的设计原则：完整组、状态隔离、真实轨迹证据、系统异常与业务失败分离、先观测后优化。
- 当前没有复制原项目耦合TRL私有方法的runner，也没有把Retail Reward带进核心。
- 原项目的用户状态重试修复、异常传播、Profiling可以在对应适配器接入时提取；本示例没有外部用户API，因此不提供无用途的重试层。
- 核心只接受已完成且结构合法的组。成熟方案中的截断负样本策略属于未来后端的明确协议，不在此处擅自继承。

## 对抗式检查

1. **只是空目录吗？** 不是；CLI能够完成3次实际标量参数更新并生成raw、metrics、checkpoint。
2. **是否假装完成LLM GRPO？** 输出scope、README和接口文档均明确是toy scalar。
3. **是否依赖父项目？** 包内没有父项目导入；测试复制到外部临时目录并禁用site-packages执行。
4. **版本号相同就接受吗？** 不接受，还检查权重摘要、backend、task/group和实际behavior logprob。
5. **有checkpoint就等于exactly-once吗？** 不等于；仅恢复已提交边界，未提交后缀重算。
6. **同步框架能学异步吗？** 先提供可验证的基线和数据契约；异步还需隔离、取消与版本实验，当前不声称已实现。
7. **新增神经模型链路是否已证明大模型能力？** 没有；已验证真实logits采样、模型参数更新和AdamW恢复，所用tiny GPT-2输出头为协议测试人工构造。预训练小模型、LoRA/GPU仍未验证。
8. **缓存工作量减少是否等于吞吐提升？** 不等于；当前记录实际forward输入token数和KV tensor字节，尚无真实预训练模型/GPU性能结论。
9. **CUDA Event的替身测试是否证明CUDA能跑？** 不证明；只验证事件记录、延迟读取、容量上限及错误传播。实际device放置、数值容差、恢复和耗时仍需上卡验证，见GPU_PREPARATION.md。
