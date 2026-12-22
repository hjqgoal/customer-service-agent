# 两单查询与“只退 B”

本次升级针对默认的多 Agent 模式。先读 `multi_agent/order_facts.py`，再读
`multi_agent/workflow.py` 的入口路由，最后读 `tools/after_sales_tool.py` 的 prepare / confirm。

## 演示 1：少调模型，仍保留关键事实

在项目目录、my_demo1 环境运行：

```bash
python -m customer_service_agent.cli ask '查 ORDER-1001 和 ORDER-1004 的状态' --user default --session demo --trace
python -m examples.order_route_benchmark
```

内置数据源上，明确的只读状态/运单号查询直接渲染最多四笔订单。期望第一单有运单，
第二单“待发货；金额 29.00元；暂无运单”。查询仍经过会话归属检查、回执和 checkpoint。
“这两单能退吗”“查运输轨迹”“查 A 如果没发货就退”等不能用订单状态模板回答的请求走原图。
注入自定义工具时不开快速路径，避免绕过外部数据源的授权或错误处理。
关闭 `ORDER_FAST_PATH` 即可对照。长期会话的历史压缩仍可能使用模型。

普通多 Agent 流程也会从订单工具观察提取逐单事实。工具运行成功不等于查到了订单：
没有可见记录、已核实运单为空、返回值没有运单字段、任务调用失败，是不同结果。
慢路径仍可能在自由文本中出错，程序生成的核实记录不是对所有自然语言的自动事实校验。

离线对照（每组热身一次，20 个独立新会话，同一问题、同一脚本模型、同一数据）：
关闭快速路径：4 次模型调用/轮，P50 18.9 ms、P95 21.7 ms；
开启：0 次/轮，P50 6.8 ms、P95 7.5 ms。报告的是一次本机编排测试，不含模型网络时延。
不要将此结果与 11 月的真实模型混合业务数据直接相减。

`REQUEST_BUDGET_SECONDS=120` 为同一请求的排队及模型执行预算。规划、worker 重试和汇总
共享截止时间，每一阶段仍受各自更短的超时限制。保留已取得的事实；不强行打断进行中的
同步 SQLite 提交或同步摘要线程，因此不是整个 HTTP 响应绝对在 120 秒内结束的承诺。

## 演示 2：预览不是提交

在 .env 里配置 `CUSTOMER_TOKENS`（用户 ID 到不同随机令牌的 JSON 对象，见 .env.example），
重启 FastAPI。在所有客户请求里设置 `Authorization: Bearer <自己的令牌>`。
本地教学身份映射不是企业 SSO；真实系统应让订单服务检查所有权。演示客户 default 拥有
1001、1002、1004，customer-b 拥有 1003。不要把本地 CLI、stdio MCP 作为已认证公网接口。
无令牌配置时，开发环境 /chat 仍支持原教程；两个售后 HTTP 接口不允许匿名使用。

1. 向 `POST /after-sales/drafts` 发
   `{"session_id":"demo","order_id":"ORDER-1001","request_type":"refund","reason":"不再需要"}`。
   返回草稿号、原因、标的和金额，不会写入已提交申请。
2. 在同一会话把订单改为 `ORDER-1004` 再准备一次，旧草稿立即失效。
   聊天中的 A/B 标签只是示意；确认必须给出具体订单，不能拿“B”猜一个订单。
3. 用户检查第二份明细后，向 `POST /after-sales/drafts/{第二份draft_id}/confirm` 发
   `{"session_id":"demo","order_id":"ORDER-1004","request_type":"refund","amount_fen":2900}`。
   返回 `application_id` 才是已受理。重试同一确认返回同一回执。

默认 `DRAFT_TTL_SECONDS=600`。订单归属、会话、动作、金额和有效期都在代码中检查。
没有自选部分退款金额；此处退款/退货按演示订单全额准备，换货金额为 null。
聊天工具的旧名称为了兼容保留，但普通运行时只准备草稿；确认不是 LLM 可以调用的工具。
旧离线评测的故障注入保留专用夹具重放分支，不用于证明新确认流程正确。
新流程可运行 `python -m pytest tests/test_order_journey.py tests/test_multi_agent_tools.py -q`。
不接支付、不宣称真实退款到账，也不承诺跨支付系统恰好一次。
