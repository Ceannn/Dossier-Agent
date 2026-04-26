from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import httpx


class ApiHarness:
    def __init__(self, app) -> None:
        self.app = app
        self.transport = httpx.ASGITransport(app=app)

    def request(self, method: str, path: str, **kwargs) -> httpx.Response:
        async def _run() -> httpx.Response:
            async with httpx.AsyncClient(transport=self.transport, base_url="http://testserver") as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(_run())

    def get(self, path: str, **kwargs) -> httpx.Response:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs) -> httpx.Response:
        return self.request("POST", path, **kwargs)

    def drain_jobs(self, max_jobs: int | None = None) -> int:
        return self.app.state.worker.run_until_idle(max_jobs=max_jobs)
