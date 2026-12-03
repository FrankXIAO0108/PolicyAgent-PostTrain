# 只用真实执行成功的候选训练 RSFT

两个本地微型 GPT-2 共生成 384 条候选，93 条实际达成计数器目标。用通过筛选的原始输出做 SFT 后，两个种子在新任务上仍各成功 6/12。训练提高了正确目标文本的似然，贪心执行行为未变。

| 原 SFT 种子 | 成功候选 / 全部 | 增加 / 减少方向成功候选 | 按任务和 token 去重 | 入选训练行（增加 / 减少） | 保留目标 NLL，训练前 → 后 | 执行成功数，训练前 → 后 |
|---|---:|---:|---:|---:|---:|---:|
| 7 | 49/192 | 24 / 25 | 12 | 2 / 4 | 1.21290 → 1.09347 | 6/12 → 6/12，始终 add -1。[预测](training/runs/1c7d21f3881e47eab75290eaaf68265a/after.json) |
| 11 | 44/192 | 28 / 16 | 12 | 4 / 2 | 1.28438 → 1.17311 | 6/12 → 6/12，始终 add +1。[预测](training/runs/22a4dc01ec654ebda5f0966b118da102/after.json) |

**候选从哪里来。** 学生取原 SFT 实验的 balanced checkpoint。12 条单步提示使用初值 50–55、两个方向。每条提示用 16 个独立生成流在温度 0.25 下从完整词表采样，最多生成 8 个 token。模型只看提示，初值和目标状态交给工具环境。归档保存成功和失败候选的实际生成 ID、模型分布及采样分布下的选中 token logprob、EOS、工具返回和终态。[输入配置](input_config.json) · [候选池摘要](preparation.json)

**训练用什么。** 只有正常终止、原始 token 可无损还原、工具重执行后达成目标的候选进入候选正例集。同任务相同输出合并，保留全部候选 ID 作为来源。每个种子从 12 条唯一正例中按预设规则抽 6 条，训练 3 轮，每批 2 条。每个训练支实测 9 个 AdamW 更新，消费 540 个序列 token、126 个监督 token。合格行少于预算时，代码会记录短缺并跳过更新。冻结对照复用相同的起始权重、候选池、入选行及评测集，训练消费为零。[种子 7 训练行与来源](training/runs/1c7d21f3881e47eab75290eaaf68265a/selection.json)

**如何解读。** 评测有 12 条初值 70–75 的新指令，加载最终 checkpoint 后自由生成并执行。采样时每个种子都曾在所有训练提示上至少成功一次，但贪心解码仍对两种指令使用同一个动作。这里比较完整 RSFT 干预与冻结学生，无法单独估计筛选相对普通 SFT 的增益。上一项 OPD 实验用了不同的学生和保留集。[完整对照](training/report/comparison.json)

**独立验收。** 从原 checkpoint 和分成员的随机种子重新采样，核对 384 条候选的 2,745 个生成 token、两类 logprob、执行结果、去重与抽样；按实际微批次顺序重算 18 个优化步及最终权重，再核对两组冻结与两组训练的 96 条训练前后自由生成评测记录。[独立核验](independent_check.json)

在仓库根目录使用本地 CPU PyTorch 2.12.1、Transformers 4.57.3 和 safetensors 0.8.0 复现。候选生成开销单独记录在 preparation.json，各次训练和评测的耗时由 tracker 记录。

~~~powershell
python -m research_infra.rsft_study --config experiments/20261130_rsft_cpu_v1/input_config.json --source-study experiments/20261130_sft_mixture_cpu --output output/my_cpu_rsft
~~~
