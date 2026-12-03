# 等预算 SFT 数据配比实验

同一微型 GPT-2 在两种训练配比下各运行两个随机种子。四个 checkpoint 在保留集上都只生成一种指令。正确率最高为 6/12，与始终对计数器做同一操作的策略相同。

| 每轮训练样本（增加 / 减少） | 种子 | 增加任务 | 减少任务 | 总成功数 | 训练后目标 NLL¹ | 在 12 个任务上的实际生成 |
|---|---:|---:|---:|---:|---:|---|
| 6 / 6 | 7 | 0/6 | 6/6 | 6/12 | 1.213 | 全部为 add -1。[逐例记录](runs/2b7c178fd89e42e48094bd95fea43e77/after.json) |
| 6 / 6 | 11 | 6/6 | 0/6 | 6/12 | 1.284 | 全部为 add +1。[逐例记录](runs/10138c0118b1475d8d4ba88b37dd5b31/after.json) |
| 9 / 3 | 7 | 6/6 | 0/6 | 6/12 | 1.239 | 全部为 add +1。[逐例记录](runs/e531a17b6d85478796a90b5b0e8a7ff6/after.json) |
| 9 / 3 | 11 | 0/6 | 0/6 | 0/12 | 1.325 | 全部为不存在的工具 ddd +1。[逐例记录](runs/389ae2101ce343968fc4373cc7924b9c/after.json) |

¹ NLL 是给定正确前缀时，每个目标字节 token（含 EOS）的平均负对数似然。所有保留目标共 84 个受监督 token。对两个种子，训练前的 NLL 分别为 5.524 和 5.536，执行成功数均为 0/12。训练改善了对目标文本的拟合，但这四个模型都没有在保留任务上按 raise / lower 切换动作。两个种子的结果不足以判定哪种配比更优。

**对照条件。** 训练数据由初值 0–15 分别生成增加、减少任务，各来源 16 行。每次按配比抽取 12 行，训练 10 轮，每批 4 行。每次实测 30 个 AdamW 更新、3,600 个非填充序列 token、840 个监督 token。同一种子的两种配比有相同的初始参数哈希。保留集固定为初值 20–25 和两个方向，共 12 个任务。模型只接收文本提示，自由解码后由内存工具执行，以最终状态是否到达目标判定成功。全部评测使用 CPU，无外部服务调用。[运行前锁定的配置](input_config.json) · [实际训练消费示例](runs/2b7c178fd89e42e48094bd95fea43e77/consumption.json)

**复现。** 在仓库根目录使用 Python 3.12.10、CPU PyTorch 2.12.1、Transformers 4.57.3、safetensors 0.8.0 和 Pydantic 2。运行记录绑定了输入配置、工作区源码、模型文件、选中行及训练消费日志的哈希。四次运行共用一份源码快照。[源码快照](source_snapshot.tar.gz) · [全部指标和分母对应的运行索引](report/comparison.json) · [独立核验](independent_check.json)

~~~powershell
python -m research_infra.sft_mixture --config experiments/20261130_sft_mixture_cpu/input_config.json --output output/my_sft_mixture_reproduction
~~~
