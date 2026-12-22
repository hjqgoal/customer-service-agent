"""教学版客户凭据，仅信任服务端配置的身份；确认动作不是模型工具。"""

import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from customer_service_agent.config import Settings, get_settings
from customer_service_agent.models import SESSION_ID_PATTERN
from customer_service_agent.tools.after_sales_tool import AfterSalesRepository, RequestType

router = APIRouter(prefix="/after-sales")
Config = Annotated[Settings, Depends(get_settings)]


def identify(settings: Settings, authorization: str | None) -> str:
    if not settings.customer_tokens:
        raise HTTPException(503, "未配置客户身份服务")
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() == "bearer" and token:
        matches = [
            user
            for user, secret in settings.customer_tokens.items()
            if hmac.compare_digest(token.encode(), secret.get_secret_value().encode())
        ]
        if len(matches) == 1:
            return matches[0]
    raise HTTPException(401, "无效的客户凭据")


def principal(settings: Config, authorization: Annotated[str | None, Header()] = None):
    return identify(settings, authorization)


Customer = Annotated[str, Depends(principal)]


def chat_identity(settings: Config, authorization: Annotated[str | None, Header()] = None):
    if not settings.customer_tokens and settings.app_env != "prod":
        return None  # 开发环境兼容旧教程；确认接口没有这个例外。
    user = identify(settings, authorization)
    if settings.agent_mode != "multi":
        raise HTTPException(503, "客户认证模式要求使用带订单归属检查的多Agent服务")
    return user


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    order_id: str = Field(pattern=r"^ORDER-[0-9]{1,16}$")
    request_type: RequestType


class Prepare(Selection):
    reason: str = Field(min_length=1, max_length=1000)


class Confirm(Selection):
    # 金额单位为分；换货必须显式传null。确认接口不接受“自动选最近一笔”。
    amount_fen: int | None = Field(ge=0, strict=True)


def repo(settings):
    return AfterSalesRepository(
        settings.after_sales_db_file, busy_timeout_seconds=settings.sqlite_busy_timeout_seconds
    )


@router.post("/drafts")
def prepare(body: Prepare, user: Customer, settings: Config):
    return repo(settings).prepare(
        settings, user, body.session_id, body.order_id, body.request_type, body.reason
    )


@router.post("/drafts/{draft_id}/confirm")
def confirm(draft_id: str, body: Confirm, user: Customer, settings: Config):
    receipt = repo(settings).confirm(
        settings, user, body.session_id, draft_id, body.order_id, body.request_type, body.amount_fen
    )
    return {
        "status": "submitted",
        "application_id": receipt,
        "order_id": body.order_id,
        "message": "模拟申请已受理，等待审核；未发生真实退款。",
    }
