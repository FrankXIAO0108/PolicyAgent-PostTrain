# 方案A阶段1：用户故障修复与最小Profiling

日期：2026-10-18。当前HEAD：`bce2676da76969011d8651effe995366c4ce8fa2`，原有dirty修改保留。本轮完成本地代码、测试和CPU测量；无异步调度、框架迁移、付费API、模型下载或GPU训练。

## 1. 结果与下一步判断

两项静态风险均得到本地故障注入验证并修复。新增默认关闭的CPU墙钟Profiling，支持环境、用户、工具、Reward、生成和训练阶段。最终相关测试：**319 passed、4 skipped**；Ruff通过。

目前**不进入异步调度**。CPU脚本测量能够验证埋点可用、行为等价，以及当前脚本的环境/Reward成本；没有真实policy推理、用户API和backward时间，无法确认异步采样的收益。下一步应在另行授权的真实采样/短训练中启用埋点，冻结其他变量后再决定；本轮没有启动此类任务。

## 2. 两项风险如何验证和修复

### 2.1 重试污染用户状态：已复现

[故障测试](D:/PolicyAgent-PostTrain/tests/test_rl_infra_faults.py) 使用真实tau2 `UserSimulator.generate_next_message` 和 `UserState`，仅替换其最底层模型调用：在上游已经追加assistant消息后抛出TimeoutError。

修复前，重试1次和2次分别重复追加相同assistant消息；耗尽重试后原state也被污染。未发生重试的成功路径会直接修改传入state，新增契约测试也将其识别出来；这项不是独立的历史业务缺陷，而是成功后提交契约的一部分。

[generate_with_fail_fast](D:/PolicyAgent-PostTrain/src/rl/user_simulator_fail_fast.py) 现在每次attempt深拷贝message/state，只有返回合法非空回复时把新state交给调用方赋值。失败、空回复、重试耗尽不修改原state。API异常日志写盘失败也不会把系统异常降级为普通OSError。

保证范围是传入message/state及当前tau2的显式状态接口；不会回滚远端已经发生的请求/计费，也不承诺任意自定义user对象内部副作用的事务性。

### 2.2 系统异常被工具循环吞下：已复现

测试从保存的TRL源码快照中按AST提取真实 `_tool_call_loop`，先验证完整文件SHA256：

`655d9ad98549290fd32381174bfca5cab9f849b839966edc9a4d3abe67dd97bc`

修复前，`UserSimulatorSystemFailure(RuntimeError)` 被原生 `except Exception` 转换成普通工具错误，继续进入工具后处理/下一次生成。这个CPU测试不等于完整TRL/GPU训练，但直接执行了有问题的真实工具循环分支。

[make_system_failure_guard](D:/PolicyAgent-PostTrain/src/training/rollout_diagnostics.py) 只包装同步 `respond_to_user`：系统异常临时转为私有 `_FatalToolError(BaseException)`，绕过原生转换，在退出工具循环后恢复原始 `UserSimulatorSystemFailure`。普通业务工具函数身份和错误语义保持；无论异常与否均恢复工具字典。

它已接入guarded优化路径及普通优化路径。pure sampling原有的专用异常保护保留。[RetailAgenticEnvironment](D:/PolicyAgent-PostTrain/src/rl/retail_agentic_env.py) 另记录本episode的用户系统失败：后续工具和 `get_reward()` 都拒绝继续，`reset()` 才清除。检查先于reward缓存/预算失败分支，因此不会用普通0分掩盖系统异常。

回归中发现第一次包装实现丢失原有membership观测钩子，导致续轮候选绑定失败；已通过委托原mapping的 `__contains__` 修正，原有生成保护/累积测试重新通过。没有修改Reward公式、Verifier、evaluator或loss实现。

## 3. Profiling的范围

核心模块：[src/rl/profiling.py](D:/PolicyAgent-PostTrain/src/rl/profiling.py)。训练入口新增显式 `--profile`；不传时不建立profiling上下文或文件。原训练配置文件没有修改。

| 事件 | 范围 |
|---|---|
| `environment_reset` | reset入口到返回，覆盖旧elapsed计时遗漏的准备阶段 |
| `task_load` / `environment_construct` | 任务加载和Retail环境构造 |
| `tool_turn` / `tool_execute` | 宿主工具处理与实际get_response |
| `user_turn` / `user_state_copy` / `user_attempt` / `user_retry_backoff` | 用户交互总时间、状态拷贝、各次请求、退避 |
| `reward_episode` / `reward_environment_replay` / `reward_communication` | 本地reward及上游重放/通信检查 |
| `rollout_persist` | 轨迹持久化函数调用，包含提前返回；不能据计数推断确实写盘 |
| `trainer_initialize` / `run_total` / `train_total` | 加载与Trainer构造、runner总墙钟、训练窗口 |
| `generation_and_scoring` / `rollout_generate` / `inference_turn` | 整批生成评分、多轮生成、每轮推理 |
| `reward_batch` / `logprob_forward` / `loss_forward` / `training_microstep` / `checkpoint_save` | Trainer阶段包装，仍调用原生方法 |

产物为 `profile_events.jsonl` 与 `profile_summary.json`。原始事件包含span/parent ID、monotonic起止、wall/self-wall、状态、异常类型，以及可得的task/episode/generation batch/观测optimizer step。summary提供count、errors、总时间、P50/P95；真实runner启用时绑定源码摘要、输入摘要与run ID。

**口径限制：**

- 嵌套span会重叠，不能把inclusive时长相加当总时间；`self_wall_seconds`只是扣掉被测子span后的墙钟，不是GPU计算时间。
- `training_microstep`可能包含生成、评分与backward，不能直接当纯训练计算；logprob阶段暂不拆old/ref/actor。
- 没有GPU同步、NVML轮询或CUDA事件；GPU利用率、峰值显存、prefill/decode、精确backward与队列等待明确列为未测量。
- generation batch ID和观测optimizer step不冒充精确GRPO group ID、完成更新回执或behavior policy版本。
- 不记录用户文本、工具参数、凭据或模型输出。Profiling写盘错误记录为DEGRADED，不改变业务返回或覆盖原始异常。
- JSONL采用缓冲写入，session退出时关闭；强制杀进程可能丢失尾部。它是观测日志，不是恢复WAL或训练消费账本。
- pure sampling的正常私有控制流退出标为CONTROL_FLOW，不计为运行失败。

测试覆盖fake clock嵌套计时、禁用无文件、重复目录拒绝、I/O失败不改变异常、retry/backoff计数、真实环境开关等价、Trainer包装返回值/身份、sampling控制流计数。新的Trainer包装尚未经过真实GPU/API运行；没有据此声称所有token/梯度在真实训练中逐位相同。

## 4. 无API/GPU的CPU测量

入口：[scripts/profile_rl_infra_cpu.py](D:/PolicyAgent-PostTrain/scripts/profile_rl_infra_cpu.py)。它使用真实Retail DB/Tools、真实UserSimulator状态更新代码、真实programmatic reward/replay；user模型调用替换为固定STOP回复，policy行为为固定脚本。网络connect被阻断，不加载policy模型。

可复现命令（输出目录必须新建）：

```powershell
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
$env:LITELLM_LOCAL_MODEL_COST_MAP='True'
& D:\tau2-bench\.venv\Scripts\python.exe -m scripts.profile_rl_infra_cpu `
  --output-dir output/rl_infra_cpu_new_run --episodes 10 --repeats 5
```

最终测量目录：[cpu_probe_isolated_v2](D:/PolicyAgent-PostTrain/output/rl_infra_20261018_local_v1/cpu_probe_isolated_v2/summary.json)。warmup之后，5组配对、每侧10次，开/关各50次，交错先后顺序。测量时未并行运行本轮其他测试。

| 阶段 | 样本数 | P50 | P95 |
|---|---:|---:|---:|
| reset总计 | 50 | 47.64 ms | 184.44 ms |
| environment construct | 50 | 32.02 ms | 37.85 ms |
| task load | 50 | 3.24 ms | 6.16 ms |
| reward总计 | 50 | 136.51 ms | 305.36 ms |
| reward environment replay | 50 | 135.81 ms | 304.57 ms |
| 实际工具执行 | 50 | 0.265 ms | 0.387 ms |
| user state copy | 50 | 0.037 ms | 0.090 ms |
| user attempt（本地桩） | 50 | 0.161 ms | 0.364 ms |

100次行为摘要全部一致，摘要比较工具返回、消息角色/内容、reward及分项、DB终态。刻意排除时间戳/elapsed，不宣称二进制日志逐字相同。

配对总墙钟差异（on/off−1）：−4.728%、+1.143%、−0.304%、−2.044%、+1.770%，中位−0.304%。**负值不表示Profiling加速；这批结果受CPU/GC/文件系统等噪声影响，只能说未观测到稳定的显著增加。** 不足以严格证明真实训练开销低于2%。总墙钟包含profiling summary flush。

初版 `cpu_probe` 的+4.96%中位差异保留，但当时与生成回归测试并行、且日志尚为逐span开关文件，不用于最终开销结论，也不能与v2构成受控性能消融。

这条短脚本中Reward重放与reset占主要成本，但缺少模型推理/API等待；不能外推为真实GRPO的主瓶颈，也不能据此将方案B升级为当前首选。

## 5. 验证结果与证据

全部本地证据位于 [verification_manifest.json](D:/PolicyAgent-PostTrain/output/rl_infra_20261018_local_v1/verification_manifest.json)。

| 验证 | 结果 | 环境与边界 |
|---|---|---|
| 修复前新故障测试 | 6 failed | 保留 `before_fix_tests.txt`；其中正常成功state隔离是新增契约，重试/吞异常是实际复现 |
| 最终tau2环境测试 | 222 passed | `environment_tests_final.txt`；固定上游、真实CPU环境与mock模型调用 |
| 生成保护及梯度累积测试 | 97 passed、4 skipped | `generation_cpu_tests_v2.txt`；已有系统Python/torch，CUDA_VISIBLE_DEVICES为空；有小张量CPU计算，无GPU训练 |
| Ruff | All checks passed | 本轮修改/新增的源码与测试 |
| 独立CPU行为对照 | 100/100摘要一致 | 固定脚本，不是业务成功率或模型能力评测 |

最初将整套生成测试放入tau2环境，发现缺torch，得到依赖失败；日志保留为 `focused_tests.txt`，没有把它当业务/算法失败，也没有安装依赖。随后纯生成测试使用机器上已有的torch环境；tau2集成仍使用固定venv。4项skip要求 `_policyagent_audited_trl_loop` 专用模块，未为消除skip修改测试。新增异常测试自行校验并提取保存的原生方法，只证明其故障分支，不取代这4项完整循环用例。

已有启动测试的Trainer mock由函数改为类，以匹配真实GRPOTrainer及新增子类包装接口；原有“配置/LoRA构造先于API、API先于加载”的断言保留。

## 6. 本轮文件与反向审查

修改：`src/rl/user_simulator_fail_fast.py`、`src/rl/retail_agentic_env.py`、`src/training/rollout_diagnostics.py`、`src/training/run_retail_agentic_grpo.py`、`tests/test_agentic_launch_safety.py`。

新增：`src/rl/profiling.py`、`tests/test_rl_infra_faults.py`、`tests/test_rl_profiling.py`、`scripts/profile_rl_infra_cpu.py`、本报告与本地测量产物。其余既有dirty内容未回滚；没有改历史冻结产物或现有训练配置。

| 反向检查 | 结论 |
|---|---|
| 状态拷贝是否只在第二次尝试前做？ | 否，每次从原state复制；成功后显式提交，空回复也不提交 |
| 异常包装是否把所有工具错误都变成训练失败？ | 否，仅respond_to_user的UserSimulatorSystemFailure绕过原生捕获；普通工具语义保留 |
| 能否在工具层吞异常后继续拿reward？ | 环境有失败锁存，get_reward在缓存/其他分支前拒绝；reset才能重新开始 |
| 是否破坏原有工具观测/候选绑定？ | 回归曾捕获此问题，已修正membership委托并重新通过 |
| 日志失败是否改变业务结果？ | Profiling降级；运行期用户失败日志I/O错误仍抛原系统异常 |
| CPU数据是否支持异步提速？ | 不支持；没有真实API/推理时间，不实施异步 |
| 剩余验证边界？ | 完整GPU Trainer运行、真实API重试/耗时、GPU显存/利用率、4项专用原生循环测试仍未完成 |

本轮完成后停在同步实现与本地证据阶段。
