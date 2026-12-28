from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from openai import OpenAI, AsyncOpenAI


def _token_logprob(token: str) -> dict[str, Any]:
    return {"token": token, "bytes": [ord(token)], "logprob": -0.5, "top_logprobs": []}


def _choice_chunk(
    *pairs: tuple[int, str | None],
    field: str = "content",
) -> str:
    choices: list[dict[str, Any]] = []
    for index, token in pairs:
        delta: dict[str, Any] = {}
        logprobs: dict[str, Any] | None = None
        if token is not None:
            delta = {"role": "assistant", field: token}
            logprobs = {field: [_token_logprob(token)]}
        choices.append(
            {
                "index": index,
                "delta": delta,
                "finish_reason": None if token is not None else "stop",
                "logprobs": logprobs,
            }
        )
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o",
        "choices": choices,
    }
    return "data: " + json.dumps(chunk) + "\n\n"


def _sse_body(prefix: str) -> str:
    return prefix + _choice_chunk((0, None), (1, None)) + "data: [DONE]\n\n"


def _final_logprob_tokens(completion: Any, field: str) -> list[tuple[str | None, list[str]]]:
    result: list[tuple[str | None, list[str]]] = []
    for choice in completion.choices:
        logprobs = choice.logprobs
        entries = None if logprobs is None else getattr(logprobs, field)
        tokens = [] if entries is None else [entry.token for entry in entries]
        text = choice.message.content if field == "content" else choice.message.refusal
        result.append((text, tokens))
    return result


async def _collect_final_completion(body: str, *, sync: bool) -> Any:
    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    if sync:
        with OpenAI(api_key="unused", http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            with client.chat.completions.stream(
                model="gpt-4o",
                n=2,
                logprobs=True,
                messages=[{"role": "user", "content": "test"}],
            ) as stream:
                return stream.get_final_completion()

    async with AsyncOpenAI(
        api_key="unused", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    ) as async_client:
        async with async_client.chat.completions.stream(
            model="gpt-4o",
            n=2,
            logprobs=True,
            messages=[{"role": "user", "content": "test"}],
        ) as stream:
            return await stream.get_final_completion()


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("field", ["content", "refusal"])
@pytest.mark.parametrize("late_choice", [False, True], ids=["same-chunk", "late-choice"])
async def test_late_choice_does_not_duplicate_first_logprob(sync: bool, field: str, late_choice: bool) -> None:
    first = (0, "A")
    second = (1, "B")
    if late_choice:
        prefix = _choice_chunk(first, field=field) + _choice_chunk(second, field=field)
    else:
        prefix = _choice_chunk(first, second, field=field)
    completion = await _collect_final_completion(_sse_body(prefix), sync=sync)
    assert _final_logprob_tokens(completion, field) == [("A", ["A"]), ("B", ["B"])]
