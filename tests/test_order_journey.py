import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from customer_service_agent.agent import build_customer_service_agent
from customer_service_agent.api import app, get_agent
from customer_service_agent.config import get_settings
from customer_service_agent.multi_agent.budget import deadline, model_slot
from customer_service_agent.multi_agent.order_facts import OrderFact, explicit_orders
from customer_service_agent.tools.after_sales_tool import AfterSalesRepository
from tests.multi_fakes import CollaborationModel, task


@pytest.fixture
def configured(test_settings):
    return test_settings.model_copy(
        update={
            "agent_mode": "multi",
            "customer_tokens": {
                "default": SecretStr("alice-test"),
                "customer-b": SecretStr("bob-test"),
            },
        }
    )


@pytest.fixture
def client(configured):
    model = CollaborationModel()
    with build_customer_service_agent(configured, llm=model) as agent:
        app.dependency_overrides[get_settings] = lambda: configured
        app.dependency_overrides[get_agent] = lambda: agent
        try:
            with TestClient(app) as http:
                yield http, model
        finally:
            app.dependency_overrides.clear()


ALICE = {"Authorization": "Bearer alice-test"}
BOB = {"Authorization": "Bearer bob-test"}


def test_two_orders_zero_planner_calls_and_identity(client):
    http, model = client
    req = dict(message="查 ORDER-1004 和 ORDER-1001 的状态", session_id="alice", request_id="r")
    assert http.post("/chat", json=req).status_code == 401
    assert (
        http.post("/chat", json={**req, "user_id": "customer-b"}, headers=ALICE).status_code == 403
    )
    reply = http.post("/chat", json=req, headers=ALICE).json()
    assert reply["tasks"][0]["task_id"] == "direct_orders"
    lines = reply["answer"].splitlines()
    assert "ORDER-1004" in lines[1] and "暂无运单" in lines[1] and "29.00元" in lines[1]
    assert "SF123456789" in lines[2] and "129.00元" in lines[2]
    assert http.post("/chat", json=req, headers=ALICE).json() == reply
    other = http.post("/chat", json={**req, "session_id": "bob"}, headers=BOB).json()
    assert "未找到可查看" in other["answer"] and "SF123456789" not in other["answer"]
    assert model.plan_calls == 0 and not model.events


@pytest.mark.parametrize(
    "query",
    [
        "查 ORDER-1001，如果未发货就退款",
        "查上次那一单",
        "查 ORDER-1001 到哪了",
        "查 ORDER-1001 并记住我的邮箱",
        "不要查 ORDER-1001",
    ],
)
def test_ambiguous_or_multi_intent_not_fast_tracked(query):
    assert explicit_orders(query) == []


def test_order_facts_survive_model_omission(configured):
    from langchain_core.tools import tool

    model = CollaborationModel(
        plan={"tasks": [task("first"), task("second")]},
        scripted_calls={
            key: {"name": "lookup_order", "args": {"order_id": oid}}
            for key, oid in [("first", "EVAL-ORDER-1001"), ("second", "EVAL-ORDER-1011")]
        },
    )

    @tool
    def lookup_order(order_id: str) -> str:
        """使用合成订单核实状态。"""
        shipped = order_id.endswith("1001")
        return json.dumps(
            {
                "found": True,
                "order": {
                    "id": order_id,
                    "status": "已发货" if shipped else "待发货",
                    "amount_fen": 12900 if shipped else 2900,
                    "tracking_number": "EVAL-TRACK-1001" if shipped else None,
                },
            }
        )

    with build_customer_service_agent(
        configured, llm=model, specialist_tools={"order": [lookup_order]}
    ) as agent:
        answer = agent.ask("EVAL-ORDER-1001 和 EVAL-ORDER-1011 都是什么状态，各多少钱？").answer
    assert "EVAL-ORDER-1011：待发货；金额 29.00元；暂无运单" in answer
    assert "EVAL-ORDER-1001：已发货；金额 129.00元；EVAL-TRACK-1001" in answer


def test_missing_field_is_not_verified_negative():
    fact = OrderFact.from_tool("A", {"found": True, "order": {"status": "待发货"}})
    assert "未核实" in fact.render() and "暂无运单" not in fact.render()


def test_only_b_old_draft_invalid_and_no_model_commit(client, configured):
    http, _ = client
    selection = dict(session_id="s", order_id="ORDER-1001", request_type="refund")

    def prepare(sel):
        return http.post(
            "/after-sales/drafts", headers=ALICE, json={**sel, "reason": "不合适"}
        ).json()

    def confirm(draft, body, headers=ALICE):
        return http.post(
            f"/after-sales/drafts/{draft['draft_id']}/confirm", headers=headers, json=body
        )

    a = prepare(selection)
    b_sel = {**selection, "order_id": "ORDER-1004"}
    b = prepare(b_sel)
    body = {**b_sel, "amount_fen": 2900}
    assert confirm(a, {**selection, "amount_fen": 12900}).status_code == 400
    for change in (
        {"amount_fen": 3000},
        {"request_type": "exchange"},
        {"session_id": "other"},
        {"order_id": "ORDER-1001"},
    ):
        assert confirm(b, {**body, **change}).status_code == 400
    assert confirm(b, body, BOB).status_code == 400
    assert confirm(b, body, {}).status_code == 401
    with ThreadPoolExecutor(4) as pool:
        receipts = list(pool.map(lambda _: confirm(b, body).json()["application_id"], range(8)))
    assert len(set(receipts)) == 1
    repo = AfterSalesRepository(configured.after_sales_db_file)
    assert (
        repo.confirm(configured, "default", "s", b["draft_id"], "ORDER-1004", "refund", 2900)
        == receipts[0]
    )
    with sqlite3.connect(configured.after_sales_db_file) as c:
        assert c.execute("SELECT order_id FROM after_sales_requests").fetchall() == [
            ("ORDER-1004",)
        ]


def test_expired_draft(configured):
    repo = AfterSalesRepository(configured.after_sales_db_file)
    d = repo.prepare(configured, "default", "s", "ORDER-1001", "refund", "不需要")
    with sqlite3.connect(configured.after_sales_db_file) as c:
        c.execute("UPDATE after_sales_drafts SET expires=0")
    with pytest.raises(ValueError, match="过期"):
        repo.confirm(configured, "default", "s", d["draft_id"], "ORDER-1001", "refund", 12900)


def test_waiting_for_capacity_consumes_shared_budget():
    async def run():
        token = deadline.set(asyncio.get_running_loop().time() + 0.02)
        try:
            with pytest.raises(TimeoutError):
                async with model_slot(asyncio.Semaphore(0), 5):
                    pytest.fail("不应取得执行名额")
        finally:
            deadline.reset(token)

    asyncio.run(asyncio.wait_for(run(), timeout=1))


def test_shared_deadline_returns_completed_sibling(configured):
    settings = configured.model_copy(
        update={
            "request_budget_seconds": 0.4,
            "multi_agent_task_timeout_seconds": 4,
            "multi_agent_max_attempts": 1,
        }
    )
    model = CollaborationModel(
        plan={"tasks": [task("order"), task("slow", "logistics")]}, delays={"slow": 2}
    )
    with build_customer_service_agent(settings, llm=model, specialist_tools={}) as agent:
        reply = agent.ask("查询订单并核实运输轨迹")
    assert reply.status == "partial"
    assert [(t.task_id, t.status) for t in reply.tasks] == [
        ("order", "success"),
        ("slow", "failed"),
    ]
    assert "order 已完成" in reply.answer and "尚未完成" in reply.answer


def test_auth_applies_to_specialist_even_when_not_fast_routed(configured):
    model = CollaborationModel(
        plan={"tasks": [task("order"), task("tracking", "logistics")]},
        scripted_calls={
            "order": {"name": "lookup_order", "args": {"order_id": "ORDER-1001"}},
            "tracking": {"name": "lookup_logistics", "args": {"tracking_number": "SF123456789"}},
        },
    )
    with build_customer_service_agent(configured, llm=model) as agent:
        reply = agent.ask("查订单和运输轨迹", user_id="customer-b", include_trace=True)
    assert len(reply.intermediate_steps) == 2
    assert all(json.loads(step.observation)["found"] is False for step in reply.intermediate_steps)
