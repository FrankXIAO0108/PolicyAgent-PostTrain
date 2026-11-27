# Harness Phase 2：公开上下文与输入视图

本阶段完成等价抽取与旁路记录，不压缩历史，不改变模型请求、工具schema、采样参数、原始输出或训练数学。范围是现有Session/PolicyAgent；持续工单CaseAgent和GRPO循环没有被改造成同一套驱动。

## 改了什么

新增 `agent/context.py`，三个纯函数替代原位置的相同逻辑：

| 函数 | 输入与职责 | 实际接入 |
|---|---|---|
| `append_policy_observations` | 公开历史、已观察订单/用户、政策证据、当前方案；保留原字段顺序、空格、换行与JSON序列化 | `agent/policy/runtime.py:PolicyAgent.propose` |
| `append_host_feedback` | 原公开消息与宿主反馈文本；复制后追加，不改原消息 | `agent/runtime.py:Session._with_feedback` |
| `capture_native_request` | messages/tools/model/sampling，沿用原序列化方式 | `Session._single_propose` |

函数不持有Session、Environment、Task或Evaluator，也不会自己查询数据库。调用方只传已观察的公开事实；这不是能自动辨别任意字典来源或消除prompt injection的语义过滤器。

第四个函数 `context_view_evidence` 只把新元数据写到 `model_calls[i].context_views`，不放入模型messages/tools或provider request：

- native：当前proposer收到的公开输入。
- protocol：显式checkpoint adapter转换后的输入。先检查其native_request与当前记录匹配。
- provider：已记录的SDK请求、Transformers worker输入或tau2 generate输入。具体capture_stage不同，不统称HTTP wire。

每层保存CAPTURED/UNKNOWN、相对JSON指针、内容hash及测量。指针相对于该条model-call记录，不是相对于整个episode；hash覆盖该层的messages/tools，不替代原模型配置与采样来源。

`CAPTURED`只表示捕获到该边界的数据，不证明网络已发送、模型已完成推理或业务正确。已知backend仍用原receipt；未知、损坏、陈旧回执保持UNKNOWN。对象身份freshness是保守的现场判断，不是网络request-id认证；原地复用同一个receipt对象会保留UNKNOWN。

## 为什么必须区分这些层

原生工具参数对象和Chat Completions字符串参数不是同一个表示；`respond_to_user` checkpoint还会转换消息角色并增加协议工具。新记录保留这些区别，没有把normalized输出冒充原始训练目标。

SFT导出仍使用原有messages/tools/output与审核门禁。`posttrain/decisions.py`、`policy_decisions.py`、token审计和协议转换代码本轮未修改。原有非native协议的SFT/token审计拒绝继续保留。

对抗测试发现：旧runtime在失败请求上可能复制上一次receipt的usage。为保持旧入口语义，没有改旧row；新context_views在错误行中只接受本次fresh、可识别receipt的统计，无法核实则token为null。原模型异常继续抛出，不由诊断替代。

## 验证

- 新增helper、集成、陈旧回执反例：**50 passed，0 skipped**。
- 动态加载本轮修改前的OldSession与OldPolicyAgent，实际对比full/RAG × native/checkpoint四种组合，最终provider请求和既有receipt字段一致。没有用新factory代替旧类充当假对照。
- 相同公开历史、不同隐藏DB/goal canary，不改变实际请求；原授权、条件回复、工具参数和结果都保留。
- 原始SFT目标、导出消息、loss mask及字符tokenizer标签一致。字符tokenizer测试仅是结构回归，不冒充真实Qwen测试。
- 联合既有Agent、Trace、工单、RL环境、协议与审阅测试：**521 passed，0 skipped**，仅已有audioop弃用warning；Ruff与diff whitespace通过。不是全仓所有GPU/训练依赖测试通过的声明。

证据位于 `output/harness_context_phase2_20261008/`：`joint_v3.xml`、`regression.xml`、修改前副本、tokenizer报告及delivery核验。

## 真实tokenizer与统计边界

只加载本地保存的Qwen tokenizer（Transformers 4.57.3 / Tokenizers 0.22.2，local_files_only、trust_remote_code=false、禁止网络），未加载权重。

- 选定一份历史真实native API开发轨迹：6次调用，其中5个待审决策目标。
- 5/5目标通过原生token监督审计，context_supervised_tokens均为0，原输入/目标rendering保持一致。
- 历史provider实报prompt tokens合计31,605，中位数5,184.5；本地Qwen重分词另外记录，不能当作DeepSeek计费token。
- 记录JSON序列化bytes和完整消息重复情况；bytes不是token，增长历史重复出现也不意味着可安全删除。**本轮没有压缩，也没有压缩收益或模型提升结论。**

详见 `tokenizer_real_v1/report.json` 与 `tokenizer_real_v1/supervision_audit/report.json`。这是真实已存输入的token-only审计，不是新模型推理。

## 兼容与操作边界

原prompt、历史长度、工具schema顺序、采样及输出路径不变；新增context_views会自然改变新日志的文件hash，不能反向更新旧冻结产物。源码变动后旧checkpoint/封存的源码门禁仍可能拒绝恢复，不借“等价重构”绕过原门禁。PolicyAgent仍禁用旧Session恢复格式。

本轮使用dev-expert的旧新对照、反例回归与独立审查流程。部分初始隔离测试在结束阶段卡住且TEMP权限不足；已用独立临时目录和本地许可环境清洁重跑，确认exit=0，并清理本轮已完成但挂起的pytest进程，未操作模型服务。

未调用付费API、GPU或云资源，未提交代码、发布数据或代填审阅。Phase 3执行前后接口、Phase 4 shadow收尾尚未启动；CaseAgent/GRPO新原生trace关联、上下文压缩及新训练均不在本轮范围。
