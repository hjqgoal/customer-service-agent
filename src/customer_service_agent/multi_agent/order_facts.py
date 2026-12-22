"""保守的整句路由；不能完整识别的诉求留给 Supervisor。"""

import re

from pydantic import BaseModel

from customer_service_agent.config import Settings
from customer_service_agent.tools.order_tool import DEFAULT_ORDER_REPOSITORY

NUMBER = r"ORDER-[0-9]{1,16}"
READ_QUERY = re.compile(
    rf"(?:请|帮我|请帮我)?(?:查询|查看|查一下|查|看看)\s*(?:订单)?\s*"
    rf"({NUMBER}(?:\s*(?:和|与|、|,|，)\s*{NUMBER}){{0,3}})"
    r"\s*(?:的)?(?:订单状态|状态|发货状态|运单号|有没有运单)?[？?。]?",
    re.I,
)


def explicit_orders(message: str) -> list[str]:
    match = READ_QUERY.fullmatch(message.strip())
    return list(dict.fromkeys(re.findall(NUMBER, match[1].upper()))) if match else []


def comparison_orders(message: str) -> list[str]:
    """只给确定的状态/金额比较使用模板，不丢掉用户的其他诉求。"""
    number = rf"(?:EVAL-)?{NUMBER}"
    match = re.fullmatch(
        rf"({number})\s*(?:和|与|、)\s*({number})\s*(?:都)?是什么状态[，,]\s*各多少钱[?？]?",
        message.strip(),
        re.I,
    )
    return [v.upper() for v in match.groups()] if match else []


def owned_order(settings: Settings, user: str, number: str):
    if settings.demo_order_owners.get(number) != user:
        return None
    return DEFAULT_ORDER_REPOSITORY.get(number)


class OrderFact(BaseModel):
    order_id: str
    source: str
    found: bool
    status: str = ""
    tracking: str | None = None
    tracking_checked: bool = False
    amount: str | None = None

    def render(self):
        if not self.found:
            return f"{self.order_id}：未找到可查看的订单。"
        tracking = self.tracking or ("暂无运单" if self.tracking_checked else "运单未核实")
        amount = f"；金额 {self.amount}" if self.amount is not None else ""
        return f"{self.order_id}：{self.status}{amount}；{tracking}。"

    @classmethod
    def from_tool(cls, number: str, payload: dict):
        record = payload.get("order") or {}
        if not isinstance(record, dict) or type(payload.get("found")) is not bool:
            return None
        reported = payload.get("order_id") or record.get("id") or number
        if reported != number or (payload["found"] and not record.get("status")):
            return None
        return cls(
            order_id=number,
            source="lookup_order",
            found=payload["found"],
            status=record.get("status", ""),
            tracking=record.get("tracking_number"),
            tracking_checked="tracking_number" in record,
            amount=(
                f"{record['amount_fen'] // 100}.{record['amount_fen'] % 100:02d}元"
                if type(record.get("amount_fen")) is int
                else None
            ),
        )
