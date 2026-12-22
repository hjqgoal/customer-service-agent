"""模拟售后申请：确认由程序检查，幂等由数据库保证，不由模型口头保证。"""

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from customer_service_agent.config import Settings
from customer_service_agent.infrastructure.sqlite import sqlite_connection
from customer_service_agent.memory import AgentContext
from customer_service_agent.multi_agent.order_facts import owned_order
from customer_service_agent.tools.order_tool import DEFAULT_ORDER_REPOSITORY, OrderRepository
from customer_service_agent.tools.ticket_tool import TicketPriority, TicketRepository

RequestType = Literal["refund", "return", "exchange"]


def operation_key(context: AgentContext, *parts: str) -> str:
    # 不使用模型生成的 tool_call_id：重试时它会变化，不能用于防重复。
    if not context.request_id:
        raise ValueError("写操作必须携带 request_id")
    payload = [context.user_id, context.session_id, context.request_id, *parts]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


class AfterSalesRepository:
    def __init__(self, path: Path, *, busy_timeout_seconds: float = 30) -> None:
        self.path = path
        self.timeout = busy_timeout_seconds
        with self._connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS after_sales_requests (
                    id TEXT PRIMARY KEY, operation_key TEXT NOT NULL UNIQUE,
                    user_id TEXT NOT NULL, order_id TEXT NOT NULL, request_type TEXT NOT NULL,
                    reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'submitted',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS one_open_after_sales_request
                ON after_sales_requests(user_id, order_id, request_type)
                WHERE status = 'submitted'
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS after_sales_drafts (
                    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    order_id TEXT NOT NULL, action TEXT NOT NULL, amount_fen INTEGER,
                    reason TEXT NOT NULL, expires INTEGER NOT NULL, state TEXT NOT NULL,
                    receipt TEXT
                )
            """)

    def prepare(self, settings, user, session, number, action, reason):
        number = number.strip().upper()
        row = owned_order(settings, user, number)
        if not row or not row.paid or row.status == "退款处理中":
            raise ValueError("未找到可申请的订单")
        if action not in ("refund", "return", "exchange") or not 1 <= len(reason.strip()) <= 1000:
            raise ValueError("无效的售后动作或原因")
        draft = uuid.uuid4().hex
        amount = None if action == "exchange" else row.amount_fen
        if action != "exchange" and amount is None:
            raise ValueError("订单金额未核实")
        expires = int(time.time()) + settings.draft_ttl_seconds
        with self._connection() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(
                "UPDATE after_sales_drafts SET state='replaced' WHERE user_id=? "
                "AND session_id=? AND state='pending'",
                (user, session),
            )
            c.execute(
                "INSERT INTO after_sales_drafts VALUES(?,?,?,?,?,?,?,?, 'pending', NULL)",
                (draft, user, session, number, action, amount, reason.strip(), expires),
            )
        return dict(
            draft_id=draft,
            order_id=number,
            request_type=action,
            amount_fen=amount,
            reason=reason.strip(),
            expires=expires,
            status="confirmation_required",
        )

    def confirm(self, settings, user, session, draft, number, action, amount):
        # 提交与消费草稿同一事务。崩溃后要么均未生效，要么可读回同一回执。
        with self._connection() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT order_id,action,amount_fen,reason,expires,state,receipt "
                "FROM after_sales_drafts WHERE id=? AND user_id=? AND session_id=?",
                (draft, user, session),
            ).fetchone()
            if not row or row[:3] != (number, action, amount):
                raise ValueError("确认明细不匹配，请重新预览")
            order = owned_order(settings, user, number)
            if not order:
                raise ValueError("未找到可查看的订单")
            if row[5] == "confirmed":
                return row[6]
            if row[5] != "pending" or row[4] <= time.time():
                raise ValueError("草稿已过期或被替换")
            if (
                not order.paid
                or order.status == "退款处理中"
                or (action != "exchange" and order.amount_fen != amount)
            ):
                raise ValueError("订单已变化，请重新预览")
            receipt = self._create(c, draft, user, number, action, row[3])
            c.execute(
                "UPDATE after_sales_drafts SET state='confirmed', receipt=? WHERE id=?",
                (receipt, draft),
            )
            return receipt

    def _connection(self):
        return sqlite_connection(self.path, busy_timeout_seconds=self.timeout)

    def create(
        self, *, key: str, user_id: str, order_id: str, request_type: RequestType, reason: str
    ) -> str:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            return self._create(connection, key, user_id, order_id, request_type, reason)

    @staticmethod
    def _create(connection, key, user_id, order_id, request_type, reason):
        row = connection.execute(
            "SELECT id FROM after_sales_requests WHERE operation_key = ? OR "
            "(user_id = ? AND order_id = ? AND request_type = ? AND status = 'submitted')",
            (key, user_id, order_id, request_type),
        ).fetchone()
        if row:
            return str(row[0])
        application_id = f"DEMO-AS-{uuid.uuid4().hex[:12].upper()}"
        connection.execute(
            "INSERT INTO after_sales_requests "
            "(id, operation_key, user_id, order_id, request_type, reason) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (application_id, key, user_id, order_id, request_type, reason),
        )
        return application_id


def build_after_sales_tools(
    settings: Settings,
    orders: OrderRepository = DEFAULT_ORDER_REPOSITORY,
    *,
    fixture_replay: bool = False,
) -> list[BaseTool]:
    applications = AfterSalesRepository(
        settings.after_sales_db_file,
        busy_timeout_seconds=settings.sqlite_busy_timeout_seconds,
    )
    tickets = TicketRepository(
        settings.ticket_db_file,
        busy_timeout_seconds=settings.sqlite_busy_timeout_seconds,
    )

    @tool
    def submit_after_sales_request(
        order_id: str,
        request_type: RequestType,
        reason: str,
        runtime: ToolRuntime[AgentContext],
    ) -> str:
        """准备模拟售后确认明细，不支付；用户必须通过确认接口核对并提交。"""
        if not runtime.context.confirm_action:
            return json.dumps({"status": "confirmation_required", "message": "请先确认提交申请"})
        normalized = order_id.strip().upper()
        if not fixture_replay:
            try:
                result = applications.prepare(
                    settings,
                    runtime.context.user_id,
                    runtime.context.session_id,
                    normalized,
                    request_type,
                    reason,
                )
            except ValueError as exc:
                result = {"status": "rejected", "message": str(exc)}
            return json.dumps(result, ensure_ascii=False)
        order = orders.get(normalized)
        if order is None or not order.paid or order.status == "退款处理中":
            return json.dumps(
                {"status": "rejected", "message": "订单不存在、未支付或已有退款处理中"},
                ensure_ascii=False,
            )
        if not reason.strip() or len(reason) > 1000:
            raise ValueError("售后原因应为 1 到 1000 字符")
        application_id = applications.create(
            key=operation_key(runtime.context, "after_sales", normalized, request_type),
            user_id=runtime.context.user_id,
            order_id=normalized,
            request_type=request_type,
            reason=reason.strip(),
        )
        return json.dumps(
            {
                "source": "demo",
                "status": "submitted",
                "application_id": application_id,
                "message": "模拟申请已受理，等待审核，未发生真实退款",
            },
            ensure_ascii=False,
        )

    @tool
    def create_support_ticket(
        issue_type: str,
        summary: str,
        runtime: ToolRuntime[AgentContext],
        contact: str = "",
        priority: TicketPriority = "normal",
    ) -> str:
        """经确认创建人工工单；同一请求重试返回同一工单，不重复创建。"""
        if not runtime.context.confirm_action:
            return "请先确认创建工单。"
        if (
            not issue_type.strip()
            or len(issue_type) > 50
            or not summary.strip()
            or len(summary) > 1000
        ):
            raise ValueError("工单类型或摘要长度无效")
        ticket_id = tickets.create(
            issue_type,
            summary,
            contact[:200],
            priority,
            operation_key=operation_key(runtime.context, "ticket"),
        )
        return f"已创建本地演示工单 {ticket_id}，尚未连接真实人工客服系统。"

    return [submit_after_sales_request, create_support_ticket]
