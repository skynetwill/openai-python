from __future__ import annotations

import asyncio
from typing import Iterator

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
        await asyncio.sleep(0)

        assert caught == [1]
        assert calls == [1]
        assert not third_started.is_set()


async def test_async_batch_upload_stops_in_flight_and_queued_uploads_after_failure() -> None:
    second_started = asyncio.Event()
    release_second = asyncio.Event()
    third_started = asyncio.Event()
    calls: list[int] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/files"
        n = len(calls) + 1
        calls.append(n)
        if n == 1:
            await second_started.wait()
            return httpx2.Response(400, json={"error": {"message": "bad file"}})
        if n == 2:
            second_started.set()
            await release_second.wait()
        if n == 3:
            third_started.set()
        return httpx2.Response(200, json=_file_payload(n))

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with AsyncOpenAI(api_key="unused", http_client=http, max_retries=0) as client:
        with pytest.raises(BadRequestError):
            await client.vector_stores.file_batches.upload_and_poll(
                vector_store_id="vs_test",
                max_concurrency=2,
                files=[(f"{i}.txt", b"x") for i in range(1, 4)],
            )

        release_second.set()
        await asyncio.sleep(0)

        assert calls == [1, 2]
        assert not third_started.is_set()


async def test_async_batch_upload_cancels_started_tasks_when_files_iteration_fails() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    calls = 0

    async def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        assert request.url.path == "/v1/files"
        calls += 1
        started.set()
        try:
            await asyncio.get_running_loop().create_future()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx2.Response(200, json=_file_payload(1))

    def files() -> Iterator[tuple[str, bytes]]:
        yield ("1.txt", b"a")
        raise ValueError("broken files iterable")

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with AsyncOpenAI(api_key="unused", http_client=http, max_retries=0) as client:
        with pytest.raises(ValueError, match="broken files iterable"):
            await client.vector_stores.file_batches.upload_and_poll(
                vector_store_id="vs_test",
                files=files(),
            )

        pending = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task()
            and not task.done()
            and "asyncio_upload_file" in getattr(task.get_coro(), "__qualname__", "")
        ]
        assert pending == []
        if started.is_set():
            assert cancelled.is_set()
        else:
            try:
                await asyncio.wait_for(started.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                pass
            else:
                raise AssertionError("upload started after files iteration failed")
        assert calls <= 1
