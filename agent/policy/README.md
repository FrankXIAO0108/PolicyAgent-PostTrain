# 政策检索驱动的 Retail Agent

此模块复用原 `Session`、`AftersalesAgent` 授权与核验、模型后端和 GoalBench 外部评分器。新增政策检索与真实 stdio MCP 业务边界，保留本地直连。只操作仿真 Retail，不连接商家或真实支付。

## 安装

先按项目安装说明准备固定 tau2 checkout：`58e5e1ace69302e6982d27014569c03e0ffccdd2`。不要升级上游。

```powershell
$env:POLICYAGENT_TAU2_ROOT='D:\tau2-bench'
$py='D:\tau2-bench\.venv\Scripts\python.exe'
uv pip install --python $py -r requirements-policy-mcp.txt
```

MCP SDK 固定 1.26.0；实际协商协议版本记录在每个运行的 transport/discovery 中。BM25 只需 NumPy；Dense 通过独立 CPU 解释器加载本地 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，已验证 sentence-transformers 5.2.0 / Transformers 4.57.3 / 384 维。使用模型缓存的实际文件哈希绑定，不下载或加载自训练 Qwen 权重来做检索。

## 无付费模型的完整演示

```powershell
& $py -m agent.policy.demo --transport mcp --output-dir output/my_policy_mcp_demo
& $py -m agent.policy.demo --transport local --output-dir output/my_policy_local_demo
& $py -m agent.mcp_retail.demo --output-dir output/my_independent_mcp_client
```

第一条：用户请求 → 无订单事实的初次检索（UNKNOWN）→ 身份/订单查询 → 再次检索 → 展示方案 → 模拟用户确认 → 真实 tau2 工具提交申请 → 读回核验。提案源是明确标注的脚本，不是模型效果成绩。第三条是独立 MCP 客户端，包含工具发现、未签名写入拒绝、合法提交、重复请求回执复用和状态查询。

Dense 演示额外提供解释器和模型路径：

```powershell
& $py -m agent.policy.demo --transport mcp --retriever dense --embedding-python <CPU-Python路径> --embedding-model <本地嵌入模型目录> --output-dir output/my_dense_mcp_demo
& $py -m evaluation.policy_retrieval --embedding-python <CPU-Python路径> --embedding-model <本地嵌入模型目录> --output-dir output/my_retrieval_eval
```

## 真实模型终端入口

以下命令会调用配置中的模型，需先确认费用预算：

```powershell
$env:DEEPSEEK_API_KEY=[Environment]::GetEnvironmentVariable('DEEPSEEK_API_KEY','User')
& $py -m agent.policy.cli --model-config configs/case_service_model_v1.json --transport mcp --policy rag --retriever bm25 --output-dir output/my_policy_chat
```

输入示例：`My email is aftersales@example.test. Return ext_item_0 from #EXT001 to credit_card_ext.`。输入 `/quit` 保存退出。此新入口尚不提供 RAG/MCP 会话的暂停恢复；明确拒绝将其快照按旧 Agent 恢复，避免丢失检索约束。

既有 checkpoint 服务可使用 `--backend checkpoint --model-config configs/aftersales_checkpoint_endpoint_protocol_v1.json`。沿用目录哈希验证和 `trl_respond_to_user_v1` 适配；本轮只验证协议接线，不宣称已实际运行 Qwen+RAG+MCP 对比。

## 政策与事实边界

- `corpus.py` 从固定上游政策逐段建立 policy_id、版本、出处、行号、文件哈希和适用操作。
- 原政策很短，全量上下文仍是合理基线，不预设 RAG 更好。
- `configs/case_policy_simulation_v1.json` 的合成条款单列 `case_simulation` 命名空间；tau2 检索不会返回它们，避免将模拟工单规则误用于上游工具。
- 查询事实只取此前成功的业务读取；模型不能向服务端自报订单状态。缺事实、零词项匹配、冲突分别保留 UNKNOWN/CONFLICT，不能据此授权写入。
- BM25 是词项基线；Dense 是实际本地模型编码与余弦相似度。返回完整条款，记录嵌入模型截断信息；相似度不是置信概率或业务资格。
- 资格只按明确可程序验证的条件判断；付款与商品校验仍由业务工具/既有控制器完成。条款召回、检索适用性和任务结果分别统计。
- 会话保留结构化订单/用户事实、原始用户诉求证据、最新政策证据及版本方案；投影到模型实际输入并单独记录。尚未声称具有长期记忆或通用长会话压缩能力。

## MCP 安全边界

服务入口 `python -m agent.mcp_retail.server` 使用官方 SDK stdio JSON-RPC。启动参数由环境变量 `RETAIL_MCP_FIXTURE`、`RETAIL_MCP_STORE` 提供；一个服务实例绑定一个可信配置的模拟账号。CLI/适配器自动创建这些参数，不把私有授权字段暴露给模型工具 schema。

写入需可信控制器签名的记录，绑定真实用户确认、具体工具参数、订单哈希、政策语料哈希、有效期及命令 ID。模型传入 `authorized=true` 没有权限。服务复用现有业务 preview，执行后核验返回与实际订单；明确区分 NOT_EXECUTED/SUCCEEDED/UNKNOWN。

本地直连与 MCP 都调用同一个 `RetailBusiness`。模拟业务状态和幂等回执在 SQLite 事务中提交；同命令同参数复用回执、异参数拒绝，未知结果不自动重发。`operation_status` 只查回执。服务重启要求重新身份查询；MCP 断线自动重连未实现。

该签名边界防的是模型通过工具伪造授权，不防同一操作系统账户下的恶意主程序/管理员。未实现公网 OAuth、真实支付事务或生产级多租户网络隔离；默认 stdio，不启 HTTP 服务。

## 对照评测与数据接口

GoalBench 工程预览代码需存在于 `benchmark_release/`。不改它的冻结文件，评分器用独立扩展明确识别检索只读操作；任何只读工具引起业务变更仍判 FAIL。

```powershell
& $py -m evaluation.policy_benchmark freeze --config configs/policy_rag_development96_v1.json --plan output/my_policy_plan.json
& $py -m evaluation.policy_benchmark run --plan output/my_policy_plan.json --mode scripted --output-dir output/my_policy_comparison
& $py -m evaluation.policy_report --run-dir output/my_policy_comparison --retrieval-dir output/my_retrieval_eval --output-dir output/my_policy_report
```

A=全量政策＋本地；B=RAG＋本地；C=RAG＋MCP。模型/提案源、用户事件、任务、工具和预算一致。脚本模式只检验集成，不证明模型理解或检索收益。MCP 每个任务启动独立 stdio 服务；同时报告启动与端到端成本，不把它等同于长期驻留生产服务的延迟。

真实模型比较使用 `configs/policy_rag_api_v1.json` 冻结，运行时指定 `--mode api`。这是 6 个开发任务×3 方案的预算计划，付费运行须另获授权；冻结后源码、依赖或语料变化会拒绝执行。

```powershell
& $py -m posttrain.policy_decisions --episode <真实API运行的任务目录/episode.json> --plan <运行根目录/plan.json> --output-dir output/my_policy_candidates
```

只接受具有匹配持久请求账本的真实 API 开发记录，拒绝脚本或冻结测试；兼容现有 decision schema，使用实际动态 system 前缀，只有最后原始模型输出参与 loss。所有候选保持待审，不能直接发布训练。可继续用现有 `posttrain.token_audit` 做本地 tokenizer 检查。
