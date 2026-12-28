from __future__ import annotations

import asyncio

import httpx2
import pytest

from openai import AsyncOpenAI, BadRequestError


def _file_payload(n: int) -> dict[str, object]:
    return {
        "id": f"file-{n}",
        "object": "file",
        "bytes": 1,
        "created_at": 1,
        "filename": f"{n}.txt",
        "purpose": "assistants",
        "status": "processed",
    }


async def test_async_batch_upload_stops_queued_uploads_after_failure() -> None:
    release = asyncio.Event()
    third_started = asyncio.Event()
    calls: list[int] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/files"
        n = len(calls) + 1
        calls.append(n)
        if n == 1:
            return httpx2.Response(400, json={"error": {"message": "bad file"}})
        if n == 2:
            await release.wait()
        if n == 3:
            third_started.set()
        return httpx2.Response(200, json=_file_payload(n))

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with AsyncOpenAI(api_key="unused", http_client=http, max_retries=0) as client:
        with pytest.raises(BadRequestError):
            await client.vector_stores.file_batches.upload_and_poll(
                vector_store_id="vs_test",
                max_concurrency=1,
                files=[(f"{i}.txt", b"x") for i in range(1, 4)],
            )

        caught = list(calls)
        release.set()
        try:
            await asyncio.wait_for(third_started.wait(), timeout=0.2)
        except asyncio.TimeoutError:
            pass

        assert caught == [1]
        assert calls == [1]
        assert not third_started.is_set()
