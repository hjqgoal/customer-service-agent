"""同一请求共享单调时钟截止时间；并行子任务继承当前协程的上下文。"""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar

deadline: ContextVar[float | None] = ContextVar("request_deadline", default=None)


@asynccontextmanager
async def model_slot(semaphore, node_seconds):
    end = asyncio.get_running_loop().time() + node_seconds
    limit = deadline.get()
    if limit is not None and limit <= asyncio.get_running_loop().time():
        raise TimeoutError("请求模型预算已耗尽")
    async with asyncio.timeout_at(min(end, limit) if limit is not None else end):
        async with semaphore:
            yield
