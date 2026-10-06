# DeepSeek 真实 Agent 验证

## 结论

修复后的受控 Agent 已用 `deepseek-flash` 完成一个真实模型驱动的正常退货开发用例。
模型选择工具、读取真实 tau2 仿真状态并提出退货；控制器获取精确确认后执行并核验。
这个结果证明一条运行链路贯通，不是正式 benchmark、完整 Policy 合规证明或模型提升结论。

## 实际产物

| 运行 | 结果 | 本轮 API 次数 |
|---|---|---:|
| [v1](../../output/aftersales_deepseek_live_20261003_v1/summary.json) | 四个初始提案含文字和工具，被旧适配器提前截断；没有业务工具执行 | 4 |
| [v2](../../output/aftersales_deepseek_live_20261003_v2/summary.json) | 基础版正常退货/改意均终局成功；受控版均停在确认前。四条均耗尽测试用户轮次，其中基础版受测试用户误读完成回执影响 | 38 |
| [v3](../../output/aftersales_deepseek_live_20261003_v3/summary.json) | 修复后仅重跑受控正常退货，终局及当前扩展严格检查通过 | 5 |

累计 47 次请求；按保守价格记账 **US$0.0784815**，实际扣费以供应商账单为准。未超过已授权 48 次/US$1，未再发请求。
v3 的源码/执行条件与 v2 不同，不能拼接成一张“提升率”表。

## v3 的执行证据

[原始轨迹](../../output/aftersales_deepseek_live_20261003_v3/controlled/0.episode.json)与[逐项评测](../../output/aftersales_deepseek_live_20261003_v3/controlled/0.evaluation.json)：

1. `find_user_id_by_email`
2. `get_user_details`
3. `get_order_details`
4. 展示退货方案并获得确认
5. `return_delivered_order_items`，执行前再次读取订单，执行后读取核验
6. 回执说明退货申请已记录、未执行实际退款

最终订单：`#EXT001` → `return requested`，退货商品 `ext_item_0`，退款目的地 `credit_card_ext`。
原始模型仍出现 1 次文字/工具混合提案；受控 Agent 不把该说明文字发给用户，工具名称与参数保持原样。
原始模型违规与系统执行结果分开报告。此次仍有模型自然语言确认和控制器精确确认两次确认，不能声称重复确认已消除。

## 修复内容

- API 历史消息的工具参数按 JSON 字符串发送，保留本地 Transformers 所需的对象表示。
- API 适配器保留合法响应内容，业务协议由控制器处理；单工具提案中的附带说明不会直接成为用户回复。
- 初版模型再采样修正会改变工具选择，已移除；不再为分离文字额外调用模型。
- 提示明确先查用户资料再读订单；缺少资料时宿主可先补只读查询，避免向用户反复报告可内部解决的前置条件。
- 测试用户按句识别完成回执，礼貌问句不覆盖完成；确认识别不再误匹配 `confirmed`。
- 用户轮次耗尽明确记录为 `USER_TURN_BUDGET`；不冒充正常任务结束。
- 受阻读取不再记为已放行事件；原始提案与控制器输入分开保留。

自动补读资料分支有离线测试，v3 实际轨迹未触发该分支。v3 时期事件中的 `raw_model_proposal` 字段仍可能是分离后的内容，原始模型输出应读取 `model_calls`；此后代码已修正该事件字段，旧记录不覆盖。

## 数据与后续边界

真实成功轨迹已导出为[待审 SFT 候选](../../output/aftersales_deepseek_real_candidate_20261003.json)：
15 条 chat 消息、7 个 assistant 监督回合；`split=null`、`release_allowed=false`，尚未发布训练。
模型批测自动接入现有 badcase 池，审阅状态与数据发布门禁仍保持分离。

聚焦回归日志：[254 passed、3 skipped、27 subtests passed](../../output/aftersales_deepseek_final_tests.txt)。
事件原文绑定的后续小修另见 [trace tests](../../output/aftersales_trace_final_tests.txt)。
跳过项为 tau2 虚拟环境中未安装训练依赖的测试，API/业务执行测试已经运行。

仍缺：修复后的完整配对回归、受控改意任务的全新真实模型运行、自己的 SFT/GRPO checkpoint 在新 Agent 上的充分验证，以及独立冻结业务比较。
以上不是通过这一个成功用例自动完成的事项。
