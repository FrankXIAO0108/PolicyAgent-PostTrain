# 黑盒教师的整段反馈

客户端可直接接收 UTF-8 纯文本、JSON 字符串或 JSON 中指定的文本字段，将教师回复原样绑定到一条源 episode。它对每个 episode 请求一次，无需提供学生词表、生成 token 或逐位置观测。持久化记录的 token 对齐、概率、奖励、优势和损失均为 null。

**验收。** 本机临时 HTTP 服务接收三次相同的原生请求体，返回两次纯文本与一次嵌套 JSON。三个 episode 的反馈各保留一次，前后空白、换行和中文逐字保留。纯文本服务未报告模型版本，其记录保留 requested_model，reported_model 为空。JSON 服务报告模型修订号并回显请求绑定；客户端将其与期望值核对。此处模型名来自服务声明，文件摘要用于核对原始请求和响应。测试还覆盖空反馈、错绑 episode/模型/请求、重定向、长度超限、重复写入及黑盒文本无法触发 OPD 更新。[验收回执](transport_check.json)

**使用。** 在项目根目录用 Python 3.12、Pydantic 2 和 httpx（实测 0.28.1）运行。以下 teacher.json 示例接收类似 chat 的嵌套 JSON，endpoint 应指向调用者实际运行的评分服务。request.json 保存该服务接受的请求体。只有显式传入的请求体会发送给教师，另有标识请求的摘要头。

~~~json
{
  "endpoint": "http://127.0.0.1:8080/review",
  "provider": "local-review-service",
  "model": "teacher-v1",
  "text_path": ["choices", 0, "message", "content"],
  "model_path": ["model"]
}
~~~

对于只返回 text/plain 的服务，省略 model_path。JSON 字符串根使用空数组 text_path。有模型别名时可用 expected_response_model 绑定服务声明的实际版本。需要凭证时用 api_key_env 指定环境变量名。明文 HTTP 仅支持回环地址，其余端点使用 HTTPS。

~~~powershell
python -m research_infra.episode_teacher --config teacher.json --episodes episodes.jsonl --experiment-id run1 --episode-id trial1 --request request.json --output output/episode-review-1
python experiments/20261201_episode_teacher_v1/verify_loopback.py
~~~

输出目录中的 request.json 记录来源标识和请求体摘要。feedback.json 记录提取的原文、来源、请求与原响应的摘要。跨 episode 的请求绑定随 episode 与原始数据摘要变化；普通供应商只需原生请求体，可选回显 X-Episode-Request-SHA256。客户端在返回的绑定冲突时拒收。在没有回显的情况下，来源依据是客户端实际发出的同步 HTTP 请求与该请求收到的响应。
