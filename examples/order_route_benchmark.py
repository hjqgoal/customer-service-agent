"""在仓库根目录执行 python -m examples.order_route_benchmark；离线，不读取业务库。"""

import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from customer_service_agent.agent import build_customer_service_agent
from customer_service_agent.config import Settings
from tests.multi_fakes import CollaborationModel, task


class Counter(CollaborationModel):
    calls: int = 0

    async def _agenerate(self, *args, **kwargs):
        self.calls += 1
        return await super()._agenerate(*args, **kwargs)


def compare(rounds=20):
    results = []
    for fast in (False, True):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                _env_file=None,
                app_env="test",
                agent_mode="multi",
                order_fast_path=fast,
                rag_web_fallback_enabled=False,
                knowledge_base_dir=root / "kb",
                **{
                    f"{name}_db_path": root / f"{name}.db"
                    for name in ("memory", "multi_agent", "after_sales", "profile", "rag", "ticket")
                },
            )
            model = Counter(
                plan={"tasks": [task("order")]},
                scripted_calls={
                    "order": {"name": "lookup_order", "args": {"order_id": "ORDER-1001"}}
                },
            )
            durations = []
            with build_customer_service_agent(settings, llm=model) as agent:
                for i in range(rounds + 1):
                    start = time.perf_counter()
                    reply = agent.ask(
                        "查 ORDER-1001 的状态", session_id=f"case-{i}", user_id="default"
                    )
                    elapsed = (time.perf_counter() - start) * 1000
                    assert "已发货" in reply.answer and "SF123456789" in reply.answer
                    if i > 0:
                        durations.append(elapsed)
                    else:
                        model.calls = 0  # 每组排除一次热身，且每次都是新会话。
            results.append(
                dict(
                    fast_path=fast,
                    samples=rounds,
                    calls_per_turn=model.calls / rounds,
                    p50_ms=round(statistics.median(durations), 1),
                    p95_ms=round(sorted(durations)[math.ceil(0.95 * rounds) - 1], 1),
                )
            )
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
