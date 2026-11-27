# CPU自动微分接入验证

日期：2026-10-19；版本：0.2.0。范围：同一标量策略的解析梯度与PyTorch自动微分对照。

## 已完成

- 可选 `learner=analytic|torch`，默认保持标准库实现。
- PyTorch路径使用CPU float64 tensor、真实autograd backward和 `torch.optim.SGD`。
- 批量mask/padding、组内样本标准差、clipped objective、参考KL和固定长度归一化。
- behavior logprob/reference/advantage显式detach；不参与训练的占位位置在指数运算前屏蔽。
- 梯度与候选更新有限性检查；旧版本、伪造mask、错配behavior logprob拒绝更新。
- 保存并恢复SGD state_dict，检查torch版本、dtype/device、optimizer参数和冻结reference。
- CLI增加 `verify-autograd`，输出独立原始轨迹、更新指标、checkpoint和误差报告。

仍然只学习一个Bernoulli参数，Policy采样仍用Python RNG。没有LLM、LoRA、GPU训练、外部API或性能加速结论。

## 实测环境和规模

- Python：本机既有 `C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe`。
- PyTorch：`2.12.1+cpu`；dtype=float64；所有tensor显式放在CPU。
- 无依赖安装或模型下载。
- 初始logit：−2、0、2；seed：7、17、29；共9组配置。
- 每配置每种Learner运行4次更新、每组4条轨迹：共36对更新、144对轨迹。
- 另运行一次第2步停止→恢复至第4步的Torch对照。

命令：

```powershell
cd D:\PolicyAgent-PostTrain\mini-agent-rl
$env:CUDA_VISIBLE_DEVICES=''
& C:\Users\xiaoy\AppData\Local\Programs\Python\Python312\python.exe -m mini_agent_rl verify-autograd --output runs/autograd-parity-20261019-v2
```

上面的目录已存在；复跑请更换输出目录。原有输出不会被覆盖。

## 对照结果

预设绝对误差阈值：`1e-12`。实际最大误差：

| 指标 | 最大绝对误差 |
|---|---:|
| loss | 6.938893903907228e-18 |
| gradient | 1.734723475976807e-18 |
| 更新后logit | 1.734723475976807e-18 |
| advantage | 0 |
| behavior logprob | 0 |

配对轨迹的task/seed、candidate、policy version、token、mask和reward相同。不同运行的run_id、attempt_id及微小浮点差异造成的权重摘要不作为跨实现逐字一致要求。

Torch中断恢复的最终policy摘要与连续运行完全相同，reward序列相同。该保证仅适用于本次确定性CPU、无momentum SGD、更新边界恢复；不是神经网络、CUDA或分布式恢复保证。

## 测试与对抗式审阅

- PyTorch环境：27项测试通过，零跳过；原16项测试保留，增加无torch不回退测试及10项Torch测试。
- `python -S`：17项标准库测试通过，10项Torch测试明确跳过；默认路径无需第三方包。
- Ruff：`All checks passed!`。

新增测试覆盖正/负/零优势、clip区间内外、非零reference KL、观察和padding零梯度、old/ref/advantage不回传梯度、同组参数更新对照、零方差组、伪造训练视图拒绝、非有限输入、恢复状态漂移拒绝。

反向审阅补充了冻结reference恢复校验：仅检查文件checksum不足以防止一个结构有效但reference被改动的checkpoint进入后续训练。该检查在输出目录创建前完成。

最初测试因Windows沙箱临时目录权限失败；将TEMP/TMP指向项目内 `runs/test-temp` 后执行成功，没有修改测试断言规避问题。

## 证据位置

- 最终对照：[summary.json](../runs/autograd-parity-20261019-v2/summary.json)
- 配置/源码/依赖绑定：[manifest.json](../runs/autograd-parity-20261019-v2/manifest.json)
- 测试和校验索引：[verification.json](../runs/autograd-validation-20261019-v1/verification.json)
- 原始测试日志：[tests_final.txt](../runs/autograd-validation-20261019-v1/tests_final.txt)
- 标准库兼容测试：[tests_stdlib.txt](../runs/autograd-validation-20261019-v1/tests_stdlib.txt)

`runs/`是本地生成产物，默认被Git忽略；需要分享时可选取对应证据包。v1对照保留作为开发过程记录，最终结果引用v2。

本轮只修改独立的mini-agent-rl目录，父项目既有代码与训练配置未改动。旧骨架运行产物保留；由于源码已更新，旧checkpoint仍按原规则拒绝跨版本恢复。
