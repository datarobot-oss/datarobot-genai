# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Wire-level behaviour of MemoryServiceSaver against a fake Memory Service."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
import warnings
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

import datarobot_genai.langgraph.memory_service_checkpointer as msc
from datarobot_genai.langgraph.memory_service_checkpointer import MemoryServiceCheckpointError
from datarobot_genai.langgraph.memory_service_checkpointer import (
    MemoryServiceCheckpointNotFoundError,
)
from datarobot_genai.langgraph.memory_service_checkpointer import (
    MemoryServiceCheckpointTooLargeError,
)
from datarobot_genai.langgraph.memory_service_checkpointer import MemoryServiceSaver
from tests.langgraph.fake_memory_service import BASE_URL
from tests.langgraph.fake_memory_service import CURSOR_PREFIX
from tests.langgraph.fake_memory_service import SPACE_ID
from tests.langgraph.fake_memory_service import TOKEN
from tests.langgraph.fake_memory_service import FakeMemoryService


@pytest.fixture
def fake() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def _asleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(time, "sleep", recorded.append)
    monkeypatch.setattr(asyncio, "sleep", _asleep)
    return recorded


def _saver(fake: FakeMemoryService, **kwargs: Any) -> MemoryServiceSaver:
    # Saver-owned clients over the fake, so the saver's retry layer is in the path.
    return MemoryServiceSaver(
        endpoint=BASE_URL,
        api_token=kwargs.pop("api_token", TOKEN),
        memory_space_id=kwargs.pop("memory_space_id", SPACE_ID),
        transport=fake.transport(),
        async_transport=fake.transport(),
        **kwargs,
    )


def _cfg(thread_id: str, ns: str = "", checkpoint_id: str | None = None) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ns}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _put(saver: MemoryServiceSaver, config: RunnableConfig, step: int = 0) -> RunnableConfig:
    cp = empty_checkpoint()
    return saver.put(config, cp, {"source": "loop", "step": step}, {})


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


def _status(code: int, headers: dict[str, str] | None = None) -> Any:
    return lambda request: httpx.Response(
        code, json={"detail": f"injected {code}"}, headers=headers
    )


def _raise(exc: Exception) -> Any:
    def _inner(request: httpx.Request) -> None:
        raise exc

    return _inner


def test_put_sends_contract_body_with_base64_typed_payloads(fake: FakeMemoryService) -> None:
    # GIVEN a saver and a parent checkpoint already on the thread
    saver = _saver(fake)
    parent = _put(saver, _cfg("t1"))
    cp = empty_checkpoint()
    config = parent.copy()
    config["metadata"] = {"label": "x", "obj": object()}

    # WHEN a child checkpoint is stored
    saver.put(config, cp, {"source": "loop", "step": 1, "blob": b"\x00"}, {})

    # THEN the PUT carries the contract fields, decodable payloads and JSON-only metadataJson
    request = fake.requests[-1]
    body = _body(request)
    assert request.method == "PUT"
    assert request.url.path == f"/api/v2/memory/{SPACE_ID}/checkpoints/t1/{cp['id']}/"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert body["checkpointNs"] == ""
    assert body["parentCheckpointId"] == parent["configurable"]["checkpoint_id"]
    serde = JsonPlusSerializer()
    decoded = serde.loads_typed(
        (body["checkpoint"]["type"], base64.b64decode(body["checkpoint"]["data"]))
    )
    assert decoded["id"] == cp["id"]
    assert body["metadataJson"] == {"source": "loop", "step": 1, "label": "x"}


def test_path_segments_are_url_encoded(fake: FakeMemoryService) -> None:
    # GIVEN a thread id containing spaces, a colon and a question mark
    saver = _saver(fake)

    # WHEN a checkpoint is stored and read back
    out = _put(saver, _cfg("user:42 chat?"))
    tup = saver.get_tuple(out)

    # THEN the id stays one path segment and round-trips
    assert b"/checkpoints/user%3A42%20chat%3F/" in fake.requests[0].url.raw_path
    assert tup is not None and tup.config["configurable"]["thread_id"] == "user:42 chat?"


def test_get_latest_uses_latest_route_and_namespace_param(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN reading the latest checkpoint of a subgraph namespace
    assert saver.get_tuple(_cfg("t1", ns="child:1")) is None

    # THEN the latest route is called with the namespace
    request = fake.requests[-1]
    assert request.url.path.endswith("/checkpoints/t1/latest/")
    assert request.url.params["checkpointNs"] == "child:1"


def test_put_writes_sends_positional_and_special_indexes(fake: FakeMemoryService) -> None:
    # GIVEN a stored checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))

    # WHEN writes mix regular channels and LangGraph special channels
    saver.put_writes(
        out, [("a", 1), ("__error__", "boom"), ("b", 2), ("__interrupt__", "i")], "t", "p"
    )

    # THEN regular writes carry their position and special ones the WRITES_IDX_MAP index
    body = _body(fake.requests[-1])
    assert fake.requests[-1].url.path.endswith(f"/{out['configurable']['checkpoint_id']}/writes/")
    assert body["taskId"] == "t" and body["taskPath"] == "p" and body["checkpointNs"] == ""
    assert [(w["channel"], w["idx"]) for w in body["writes"]] == [
        ("a", 0),
        ("__error__", WRITES_IDX_MAP["__error__"]),
        ("b", 2),
        ("__interrupt__", WRITES_IDX_MAP["__interrupt__"]),
    ]


def test_put_writes_dedupes_within_one_batch(fake: FakeMemoryService) -> None:
    # GIVEN a stored checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))

    # WHEN one batch writes the same special channel twice
    saver.put_writes(out, [("__interrupt__", "first"), ("__interrupt__", "second")], "t")

    # THEN only the last value for the negative index is sent
    writes = _body(fake.requests[-1])["writes"]
    assert len(writes) == 1
    assert (
        JsonPlusSerializer().loads_typed(
            (writes[0]["value"]["type"], base64.b64decode(writes[0]["value"]["data"]))
        )
        == "second"
    )


def test_put_writes_with_no_writes_sends_nothing(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN an empty batch is written
    saver.put_writes(_cfg("t1", checkpoint_id="c1"), [], "t")

    # THEN no request is made
    assert fake.requests == []


def test_pending_writes_come_back_in_task_path_order(fake: FakeMemoryService) -> None:
    # GIVEN writes from two tasks stored in reverse task-path order
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    saver.put_writes(out, [("c", 1), ("c", 2)], "task-b", "~1")
    saver.put_writes(out, [("c", 0)], "task-a", "~0")

    # WHEN the checkpoint is read
    tup = saver.get_tuple(out)

    # THEN writes are sorted by (task_path, task_id, idx) as delta channel replay requires
    assert tup is not None
    assert tup.pending_writes == [("task-a", "c", 0), ("task-b", "c", 1), ("task-b", "c", 2)]


def test_list_pages_with_next_before_and_caps_page_size(fake: FakeMemoryService) -> None:
    # GIVEN more checkpoints than one page holds
    saver = _saver(fake)
    config = _cfg("t1")
    ids = []
    for step in range(msc.MAX_PAGE_SIZE + 5):
        config = _put(saver, config, step)
        ids.append(config["configurable"]["checkpoint_id"])
    fake.requests.clear()

    # WHEN listing everything and listing with a small limit
    everything = list(saver.list(_cfg("t1")))
    list_requests = list(fake.requests)
    fake.requests.clear()
    limited = list(saver.list(_cfg("t1"), limit=3))

    # THEN two pages are fetched, the second with the first page's cursor passed back verbatim
    assert [t.config["configurable"]["checkpoint_id"] for t in everything] == ids[::-1]
    assert len(list_requests) == 2
    assert list_requests[0].url.params["limit"] == str(msc.MAX_PAGE_SIZE)
    assert "before" not in list_requests[0].url.params
    cursor = list_requests[1].url.params["before"]
    assert cursor.startswith(CURSOR_PREFIX) and cursor != ids[5]
    assert len(limited) == 3
    assert len(fake.requests) == 1 and fake.requests[0].url.params["limit"] == "3"


def test_list_sends_json_filter_and_omits_namespace_when_unset(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN listing with a filter and no checkpoint_ns in the config
    list(saver.list({"configurable": {"thread_id": "t1"}}, filter={"step": 1, "obj": object()}))

    # THEN the JSON-safe part of the filter goes to the server and all namespaces are asked for
    params = fake.requests[-1].url.params
    assert json.loads(params["metadata"]) == {"step": 1}
    assert "checkpointNs" not in params


def test_list_without_thread_id_raises(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN listing across threads, THEN it raises because the API lists one thread at a time
    with pytest.raises(ValueError, match="thread_id"):
        list(saver.list(None))


def test_delete_thread_calls_thread_route(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN a thread is deleted
    saver.delete_thread("t1")

    # THEN a DELETE goes to the thread route
    assert fake.requests[-1].method == "DELETE"
    assert fake.requests[-1].url.path == f"/api/v2/memory/{SPACE_ID}/checkpoints/t1/"


@pytest.mark.parametrize("status", [400, 401, 403, 409, 422])
def test_client_errors_raise_without_retry(
    fake: FakeMemoryService, sleeps: list[float], status: int
) -> None:
    # GIVEN a server that rejects the request
    saver = _saver(fake)
    fake.injected.append(_status(status))

    # WHEN a checkpoint is stored
    with pytest.raises(MemoryServiceCheckpointError) as info:
        _put(saver, _cfg("t1"))

    # THEN the error carries the status and server detail, and nothing is retried
    assert info.value.status_code == status
    assert info.value.detail == f"injected {status}"
    assert f"HTTP {status}" in str(info.value)
    assert len(fake.requests) == 1
    assert sleeps == []


def test_wrong_token_and_missing_space_raise(fake: FakeMemoryService) -> None:
    # GIVEN savers with a bad token and an unknown memory space
    bad_token = _saver(fake, api_token="nope")
    bad_space = _saver(fake, memory_space_id="other")

    # WHEN they write, THEN both fail loudly instead of falling back
    with pytest.raises(MemoryServiceCheckpointError) as token_info:
        _put(bad_token, _cfg("t1"))
    with pytest.raises(MemoryServiceCheckpointError) as space_info:
        bad_space.delete_thread("t1")
    assert token_info.value.status_code == 401
    assert space_info.value.status_code == 404


def test_put_writes_for_unknown_checkpoint_raises(fake: FakeMemoryService) -> None:
    # GIVEN no stored checkpoint
    saver = _saver(fake)

    # WHEN writes target it, THEN the service's CheckpointNotFound becomes its own error
    with pytest.raises(MemoryServiceCheckpointNotFoundError) as info:
        saver.put_writes(_cfg("t1", checkpoint_id="missing"), [("a", 1)], "t")
    assert info.value.status_code == 404
    assert "CheckpointNotFound" in str(info.value)
    assert saver.get_tuple(_cfg("t1", checkpoint_id="missing")) is None


@pytest.mark.parametrize(
    "failure",
    [
        _status(500),
        _status(503),
        _status(429, {"Retry-After": "0"}),
        _raise(httpx.ConnectError("refused")),
        _raise(httpx.ReadTimeout("slow")),
        _raise(httpx.RemoteProtocolError("reset")),
    ],
    ids=["500", "503", "429", "connect", "timeout", "protocol"],
)
def test_transient_failures_are_retried(
    fake: FakeMemoryService, sleeps: list[float], failure: Any
) -> None:
    # GIVEN a server that fails twice before answering
    saver = _saver(fake)
    fake.injected.extend([failure, failure])

    # WHEN a checkpoint is stored
    out = _put(saver, _cfg("t1"))

    # THEN the call succeeds after two retries
    assert saver.get_tuple(out) is not None
    assert len([r for r in fake.requests if r.method == "PUT"]) == 3
    assert len(sleeps) == 2


async def test_transient_failures_are_retried_async(
    fake: FakeMemoryService, sleeps: list[float]
) -> None:
    # GIVEN a server that fails once with 502 and once with a connection error
    saver = _saver(fake)
    fake.injected.extend([_status(502), _raise(httpx.ConnectError("refused"))])

    # WHEN a checkpoint is stored asynchronously
    out = await saver.aput(_cfg("t1"), empty_checkpoint(), {"source": "loop", "step": 0}, {})

    # THEN it succeeds after two retries
    assert await saver.aget_tuple(out) is not None
    assert len(sleeps) == 2


def test_retries_exhausted_on_status_raise_last_status(
    fake: FakeMemoryService, sleeps: list[float]
) -> None:
    # GIVEN a server that keeps returning 503
    saver = _saver(fake, max_retries=2)
    fake.injected.extend([_status(503)] * 3)

    # WHEN a checkpoint is read
    with pytest.raises(MemoryServiceCheckpointError) as info:
        saver.get_tuple(_cfg("t1"))

    # THEN it gives up after max_retries + 1 attempts with the last status
    assert info.value.status_code == 503
    assert len(fake.requests) == 3


def test_from_env_reads_documented_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    # GIVEN the documented environment variables
    monkeypatch.setenv("DATAROBOT_ENDPOINT", "https://dr.example.test/api/v2/")
    monkeypatch.setenv("DATAROBOT_API_TOKEN", "env-token")
    monkeypatch.setenv("AGENT_MEMORY_SPACE_ID", "env-space")

    # WHEN building from the environment, with and without an override
    saver = MemoryServiceSaver.from_env()
    override = MemoryServiceSaver.from_env(memory_space_id="explicit", max_retries=0)

    # THEN the Memory Service mount and the space come from the environment unless overridden
    assert saver.base_url == "https://dr.example.test/api/v2/memory"
    assert saver.memory_space_id == "env-space"
    assert override.memory_space_id == "explicit"


def test_from_env_names_every_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    # GIVEN an environment with only the endpoint
    monkeypatch.setenv("DATAROBOT_ENDPOINT", "https://dr.example.test/api/v2")
    monkeypatch.delenv("DATAROBOT_API_TOKEN", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_SPACE_ID", raising=False)

    # WHEN building from the environment, THEN the error names both missing variables
    with pytest.raises(ValueError, match="DATAROBOT_API_TOKEN, AGENT_MEMORY_SPACE_ID"):
        MemoryServiceSaver.from_env()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint": ""},
        {"api_token": ""},
        {"memory_space_id": ""},
        {"max_retries": -1},
        {"max_writes_request_bytes": 0},
        {"client": httpx.Client(), "transport": httpx.MockTransport(lambda r: httpx.Response(200))},
        {
            "async_client": httpx.AsyncClient(),
            "async_transport": httpx.MockTransport(lambda r: httpx.Response(200)),
        },
    ],
)
def test_constructor_rejects_invalid_arguments(kwargs: dict[str, Any]) -> None:
    # GIVEN otherwise valid arguments
    args: dict[str, Any] = {"endpoint": BASE_URL, "api_token": TOKEN, "memory_space_id": SPACE_ID}
    args.update(kwargs)

    # WHEN one is invalid, THEN construction fails
    with pytest.raises(ValueError):
        MemoryServiceSaver(**args)


def test_empty_thread_id_is_rejected(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN a thread id is empty, THEN no request is built for it
    with pytest.raises(ValueError, match="thread_id"):
        saver.delete_thread("")


def test_get_next_version_increases(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN versions are chained
    v1 = saver.get_next_version(None, None)
    v2 = saver.get_next_version(v1, None)
    v3 = saver.get_next_version(7, None)

    # THEN they increase and use the fixed-width string form
    assert v1 < v2
    assert v2.startswith(f"{2:032}.")
    assert v3.startswith(f"{8:032}.")


def test_fake_service_rejects_oversized_or_duplicate_write_requests(
    fake: FakeMemoryService,
) -> None:
    # GIVEN a stored checkpoint and raw requests a correct client never sends
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    cid = out["configurable"]["checkpoint_id"]
    url = f"{BASE_URL}/memory/{SPACE_ID}/checkpoints/t1/{cid}/writes/"
    value = {"type": "json", "data": base64.b64encode(b"1").decode()}

    def _post(writes: list[dict[str, Any]]) -> int:
        body = {"checkpointNs": "", "taskId": "t", "taskPath": "", "writes": writes}
        headers = {"Authorization": f"Bearer {TOKEN}"}
        return fake.client().post(url, json=body, headers=headers).status_code

    # WHEN one request repeats an idx or exceeds the per-request cap
    duplicate = _post([{"idx": 0, "channel": "a", "value": value}] * 2)
    too_many = _post(
        [{"idx": i, "channel": "a", "value": value} for i in range(msc.MAX_WRITES_PER_REQUEST + 1)]
    )

    # THEN the fake rejects both like the service, which the client tests above rely on
    assert duplicate == 422
    assert too_many == 422


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (_cfg("a/b"), "thread_id 'a/b' contains '/'"),
        (_cfg("t1", checkpoint_id="c/1"), "checkpoint_id 'c/1' contains '/'"),
        (_cfg("t1", checkpoint_id="latest"), "'latest' is reserved"),
        (_cfg("t" * (msc.MAX_THREAD_ID_LENGTH + 1)), "thread_id is 513 characters"),
        (_cfg("t1", checkpoint_id="c" * 257), "checkpoint_id is 257 characters"),
        (_cfg("t1", ns="n" * 1025), "checkpoint_ns is 1025 characters"),
    ],
    ids=["thread-slash", "checkpoint-slash", "latest", "thread-long", "checkpoint-long", "ns-long"],
)
def test_unaddressable_ids_are_rejected_before_sending(
    fake: FakeMemoryService, config: RunnableConfig, match: str
) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN reading, listing or writing with an id the service cannot address
    with pytest.raises(ValueError, match=match):
        saver.get_tuple(config)
    with pytest.raises(ValueError, match=match):
        saver.put_writes(
            {**config, "configurable": {"checkpoint_id": "c1", **config["configurable"]}},
            [("a", 1)],
            "t",
        )

    # THEN nothing was sent
    assert fake.requests == []


def test_put_rejects_reserved_and_unaddressable_checkpoint_ids(fake: FakeMemoryService) -> None:
    # GIVEN checkpoints whose ids the service cannot store
    saver = _saver(fake)
    reserved = empty_checkpoint()
    reserved["id"] = "latest"
    slashed = empty_checkpoint()
    slashed["id"] = "a/b"

    # WHEN they are stored, THEN each fails before any request
    with pytest.raises(ValueError, match="reserved"):
        saver.put(_cfg("t1"), reserved, {}, {})
    with pytest.raises(ValueError, match="contains '/'"):
        saver.put(_cfg("t1"), slashed, {}, {})
    assert fake.requests == []


@pytest.mark.parametrize(
    ("task_id", "task_path", "channel", "match"),
    [
        ("t" * 257, "", "a", "task_id is 257"),
        ("t", "p" * 1025, "a", "task_path is 1025"),
        ("t", "", "c" * 513, "channel is 513"),
    ],
)
def test_put_writes_rejects_over_length_fields(
    fake: FakeMemoryService, task_id: str, task_path: str, channel: str, match: str
) -> None:
    # GIVEN a stored checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    fake.requests.clear()

    # WHEN a write field is longer than the service allows, THEN it fails before sending
    with pytest.raises(ValueError, match=match):
        saver.put_writes(out, [(channel, 1)], task_id, task_path)
    assert fake.requests == []


def test_ids_at_the_length_bounds_are_accepted(fake: FakeMemoryService) -> None:
    # GIVEN ids exactly at the service bounds
    saver = _saver(fake)
    config = _cfg("t" * msc.MAX_THREAD_ID_LENGTH, ns="n" * msc.MAX_CHECKPOINT_NS_LENGTH)
    cp = empty_checkpoint()
    cp["id"] = "c" * msc.MAX_CHECKPOINT_ID_LENGTH

    # WHEN they are stored, written to and read
    out = saver.put(config, cp, {}, {})
    saver.put_writes(out, [("c" * msc.MAX_CHANNEL_LENGTH, 1)], "t" * 256, "p" * 1024)

    # THEN the fake, which enforces the same bounds, accepts them
    tup = saver.get_tuple(out)
    assert tup is not None and len(tup.pending_writes or []) == 1


def test_list_with_server_side_filter_only_requests_limit_rows(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN listing with a JSON filter and a small limit
    list(saver.list(_cfg("t1"), filter={"step": 1}, limit=2))

    # THEN the server does the filtering, so one page of the limit is enough
    assert fake.requests[-1].url.params["limit"] == "2"


@pytest.mark.parametrize("target", ["checkpoint", "metadata", "write"])
def test_payload_over_service_limit_raises_too_large(
    fake: FakeMemoryService, sleeps: list[float], target: str
) -> None:
    # GIVEN a service with a small size limit
    fake.max_bytes = 2048
    saver = _saver(fake)
    big = "x" * 4096

    # WHEN a checkpoint, its metadata or a write exceeds it
    with pytest.raises(MemoryServiceCheckpointTooLargeError) as info:
        if target == "write":
            out = _put(saver, _cfg("t1"))
            saver.put_writes(out, [("a", big)], "t")
        else:
            cp = empty_checkpoint()
            meta: dict[str, Any] = {"step": 0}
            if target == "checkpoint":
                cp["channel_values"]["v"] = big
            else:
                meta["note"] = big
            saver.put(_cfg("t1"), cp, meta, {})

    # THEN the size error carries the server's reason, names the setting, and is not retried
    assert info.value.status_code == 413
    assert info.value.detail == fake.too_large_detail
    assert fake.too_large_detail in str(info.value)
    assert "CHECKPOINT_MAX_BYTES" in str(info.value)
    assert "MiB" not in str(info.value)
    assert isinstance(info.value, MemoryServiceCheckpointError)
    assert sleeps == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(413),
        httpx.Response(413, json={"detail": ""}),
        httpx.Response(413, text="   "),
    ],
    ids=["no-body", "empty-detail", "blank-text"],
)
def test_too_large_without_server_detail_uses_generic_reason(
    fake: FakeMemoryService, response: httpx.Response
) -> None:
    # GIVEN a service that answers 413 with no usable detail
    saver = _saver(fake)
    fake.injected.append(lambda request: response)

    # WHEN a checkpoint is stored
    with pytest.raises(MemoryServiceCheckpointTooLargeError) as info:
        _put(saver, _cfg("t1"))

    # THEN the message falls back to a generic reason and still names the setting, not a size
    message = str(info.value)
    assert "payload exceeds the memory service's checkpoint size limit" in message
    assert "CHECKPOINT_MAX_BYTES" in message
    assert "MiB" not in message
    assert info.value.detail is None


def _ids_of(tuples: list[Any]) -> list[str]:
    return [t.config["configurable"]["checkpoint_id"] for t in tuples]


def _chain(saver: MemoryServiceSaver, thread_id: str, n: int) -> list[str]:
    config = _cfg(thread_id)
    ids = []
    for step in range(n):
        config = _put(saver, config, step)
        ids.append(config["configurable"]["checkpoint_id"])
    return ids


def test_list_passes_opaque_cursor_back_verbatim(fake: FakeMemoryService) -> None:
    # GIVEN a service whose first page returns an opaque cursor the client cannot interpret
    saver = _saver(fake)
    ids = _chain(saver, "t1", 3)
    first = json.loads(
        fake.handle(
            fake.client().build_request(
                "GET",
                f"{BASE_URL}/memory/{SPACE_ID}/checkpoints/t1/",
                params={"limit": "1", "checkpointNs": ""},
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
        ).content
    )
    page_one = {**first, "nextBefore": "opaque~cursor/1=="}
    fake.injected.append(lambda request: httpx.Response(200, json=page_one))
    fake.requests.clear()

    # WHEN listing
    listed = list(saver.list(_cfg("t1")))

    # THEN the second request sends that cursor unchanged as before
    assert fake.requests[1].url.params["before"] == "opaque~cursor/1=="
    assert _ids_of(listed)[0] == ids[-1]


def test_list_sends_langgraph_before_as_checkpoint_id_first(fake: FakeMemoryService) -> None:
    # GIVEN three checkpoints
    saver = _saver(fake)
    ids = _chain(saver, "t1", 3)
    fake.requests.clear()

    # WHEN listing before the newest one
    listed = list(saver.list(_cfg("t1"), before=_cfg("t1", checkpoint_id=ids[2])))

    # THEN the first request carries that checkpoint id as before
    assert fake.requests[0].url.params["before"] == ids[2]
    assert _ids_of(listed) == [ids[1], ids[0]]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_list_keeps_paging_through_short_pages(fake: FakeMemoryService, mode: str) -> None:
    # GIVEN a service that caps pages by bytes, so each page holds one item
    saver = _saver(fake)
    ids = _chain(saver, "t1", 6)
    fake.max_page_bytes = 1
    fake.requests.clear()

    # WHEN listing everything, then with a limit
    if mode == "async":
        everything = [t async for t in saver.alist(_cfg("t1"))]
        limited = [t async for t in saver.alist(_cfg("t1"), limit=4)]
    else:
        everything = list(saver.list(_cfg("t1")))
        limited = list(saver.list(_cfg("t1"), limit=4))

    # THEN short pages never end the listing early; only the cursor or the limit does
    assert _ids_of(everything) == ids[::-1]
    assert _ids_of(limited) == ids[::-1][:4]
    assert len(fake.requests) == 6 + 4


def test_request_over_service_cap_raises_too_large(
    fake: FakeMemoryService, sleeps: list[float]
) -> None:
    # GIVEN a service with a small request size cap
    fake.max_request_bytes = 1024
    saver = _saver(fake)
    cp = empty_checkpoint()
    cp["channel_values"]["v"] = "z" * 4096

    # WHEN a checkpoint body exceeds it
    with pytest.raises(MemoryServiceCheckpointTooLargeError) as info:
        saver.put(_cfg("t1"), cp, {}, {})

    # THEN the server's reason is in the error, which names the request setting
    assert info.value.detail == "request body exceeds CHECKPOINT_MAX_REQUEST_BYTES"
    assert "CHECKPOINT_MAX_REQUEST_BYTES" in str(info.value)
    assert sleeps == []


def test_client_sends_only_contract_fields(fake: FakeMemoryService) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN it stores a checkpoint and writes
    out = _put(saver, _cfg("t1"))
    saver.put_writes(out, [("a", 1)], "task")

    # THEN the bodies hold exactly the contract fields
    put_body, writes_body = _body(fake.requests[0]), _body(fake.requests[1])
    assert set(put_body) == {
        "checkpointNs",
        "parentCheckpointId",
        "checkpoint",
        "metadata",
        "metadataJson",
    }
    assert set(put_body["checkpoint"]) == {"type", "data"}
    assert set(writes_body) == {"checkpointNs", "taskId", "taskPath", "writes"}
    assert set(writes_body["writes"][0]) == {"idx", "channel", "value"}
    assert set(writes_body["writes"][0]["value"]) == {"type", "data"}


def test_fake_service_rejects_unknown_fields(fake: FakeMemoryService) -> None:
    # GIVEN a stored checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    body = _body(fake.requests[0])
    headers = {"Authorization": f"Bearer {TOKEN}"}
    url = f"{BASE_URL}/memory/{SPACE_ID}/checkpoints/t1/{out['configurable']['checkpoint_id']}/"

    # WHEN a request carries a field outside the contract
    status = fake.client().put(url, json={**body, "extra": 1}, headers=headers).status_code

    # THEN it is rejected like the service does, so the other tests prove the client is strict
    assert status == 422


def test_payload_data_is_standard_padded_base64(fake: FakeMemoryService) -> None:
    # GIVEN payloads of several lengths, so some encodings need padding
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    saver.put_writes(out, [("a", b"\xfb\xff"), ("b", "x" * 200)], "task")

    # WHEN inspecting every payload on the wire
    payloads = [_body(fake.requests[0])["checkpoint"], _body(fake.requests[0])["metadata"]]
    payloads += [w["value"] for w in _body(fake.requests[1])["writes"]]

    # THEN each is standard base64 with padding and no line breaks
    pattern = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")
    for payload in payloads:
        data = payload["data"]
        assert pattern.fullmatch(data)
        assert len(data) % 4 == 0
        assert "\n" not in data
        assert base64.b64encode(base64.b64decode(data, validate=True)).decode() == data


def test_ids_may_be_ints_or_uuids(fake: FakeMemoryService) -> None:
    # GIVEN thread ids that are not strings, as InMemorySaver accepts
    saver = _saver(fake)
    thread_uuid = uuid.uuid4()

    # WHEN storing, reading, listing and deleting with them
    out_int = _put(saver, {"configurable": {"thread_id": 42, "checkpoint_ns": ""}})
    out_uuid = _put(saver, {"configurable": {"thread_id": thread_uuid}})
    listed = list(saver.list({"configurable": {"thread_id": 42}}))
    saver.delete_thread(thread_uuid)  # type: ignore[arg-type]

    # THEN they are sent as their string form
    assert out_int["configurable"]["thread_id"] == "42"
    assert fake.requests[0].url.path.endswith(
        f"/checkpoints/42/{out_int['configurable']['checkpoint_id']}/"
    )
    assert out_uuid["configurable"]["thread_id"] == str(thread_uuid)
    assert len(listed) == 1
    assert saver.get_tuple({"configurable": {"thread_id": 42}}) is not None
    assert saver.get_tuple({"configurable": {"thread_id": thread_uuid}}) is None


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_put_writes_over_count_limit_sends_nothing(
    fake: FakeMemoryService, mode: str
) -> None:
    # GIVEN a stored checkpoint and one write more than a call may carry
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    fake.requests.clear()
    writes = [("c", i) for i in range(msc.MAX_WRITES_PER_REQUEST + 1)]

    # WHEN the call is made, THEN it fails before sending, so no partial batch is stored
    with pytest.raises(MemoryServiceCheckpointTooLargeError, match="at most 1000") as info:
        if mode == "async":
            await saver.aput_writes(out, writes, "t")
        else:
            saver.put_writes(out, writes, "t")
    assert info.value.status_code is None
    assert fake.requests == []


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_put_writes_over_byte_budget_sends_nothing(
    fake: FakeMemoryService, mode: str
) -> None:
    # GIVEN a saver with a small request budget
    saver = _saver(fake, max_writes_request_bytes=2048)
    out = _put(saver, _cfg("t1"))
    fake.requests.clear()
    writes = [(f"c{i}", "x" * 500) for i in range(10)]

    # WHEN the encoded call exceeds it, THEN it fails before sending
    with pytest.raises(MemoryServiceCheckpointTooLargeError, match="max_writes_request_bytes"):
        if mode == "async":
            await saver.aput_writes(out, writes, "t")
        else:
            saver.put_writes(out, writes, "t")
    assert fake.requests == []


def test_put_writes_at_count_limit_is_one_request(fake: FakeMemoryService) -> None:
    # GIVEN a stored checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    fake.requests.clear()

    # WHEN exactly the maximum number of writes is sent
    saver.put_writes(out, [("c", i) for i in range(msc.MAX_WRITES_PER_REQUEST)], "t")

    # THEN they go in one request and are all stored
    assert len(fake.requests) == 1
    tup = saver.get_tuple(out)
    assert tup is not None and len(tup.pending_writes or []) == msc.MAX_WRITES_PER_REQUEST


def test_backoff_grows_and_honours_retry_after(
    fake: FakeMemoryService, sleeps: list[float]
) -> None:
    # GIVEN a 1 second backoff, two 503s, then a 429 with Retry-After in seconds
    saver = _saver(fake, backoff_factor=1.0, max_retries=3)
    fake.injected.extend([_status(503), _status(503), _status(429, {"Retry-After": "7"})])

    # WHEN a checkpoint is stored
    _put(saver, _cfg("t1"))

    # THEN backoff doubles with jitter and Retry-After wins when present
    assert 1.0 <= sleeps[0] <= 2.0
    assert 2.0 <= sleeps[1] <= 4.0
    assert sleeps[2] == 7.0


def test_retry_after_http_date_is_honoured(fake: FakeMemoryService, sleeps: list[float]) -> None:
    # GIVEN a 503 whose Retry-After is an HTTP date about 20 seconds ahead
    saver = _saver(fake)
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=20), usegmt=True)
    fake.injected.append(_status(503, {"Retry-After": when}))

    # WHEN a checkpoint is stored
    _put(saver, _cfg("t1"))

    # THEN the wait follows the date
    assert len(sleeps) == 1 and 15.0 <= sleeps[0] <= 20.0


async def test_retries_exhausted_on_timeout_raise_without_status(
    fake: FakeMemoryService, sleeps: list[float]
) -> None:
    # GIVEN a server that always times out
    saver = _saver(fake, max_retries=1)
    fake.injected.extend([_raise(httpx.ReadTimeout("slow"))] * 2)

    # WHEN a thread is deleted asynchronously
    with pytest.raises(MemoryServiceCheckpointError) as info:
        await saver.adelete_thread("t1")

    # THEN both attempts ran and the error has no status and keeps the cause
    assert len(fake.requests) == 2
    assert info.value.status_code is None
    assert isinstance(info.value.__cause__, httpx.ReadTimeout)


def test_user_supplied_client_is_not_retried(fake: FakeMemoryService, sleeps: list[float]) -> None:
    # GIVEN a saver using the caller's own client
    saver = MemoryServiceSaver(
        endpoint=BASE_URL, api_token=TOKEN, memory_space_id=SPACE_ID, client=fake.client()
    )
    fake.injected.append(_status(503))

    # WHEN the service answers 503
    with pytest.raises(MemoryServiceCheckpointError) as info:
        _put(saver, _cfg("t1"))

    # THEN the error surfaces after one attempt, as documented
    assert info.value.status_code == 503
    assert len(fake.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_get_tuple_raises_on_404_that_is_not_checkpoint_not_found(
    fake: FakeMemoryService, mode: str
) -> None:
    # GIVEN savers pointed at a wrong base path and at a missing memory space
    wrong_path = _saver(fake, base_path="memory-v0")
    missing_space = _saver(fake, memory_space_id="other")

    # WHEN reading, THEN each 404 raises instead of looking like an empty thread
    for saver in (wrong_path, missing_space):
        with pytest.raises(MemoryServiceCheckpointError) as info:
            if mode == "async":
                await saver.aget_tuple(_cfg("t1"))
            else:
                saver.get_tuple(_cfg("t1"))
        assert info.value.status_code == 404
        assert not isinstance(info.value, MemoryServiceCheckpointNotFoundError)


def test_delete_thread_without_checkpoints_succeeds(fake: FakeMemoryService) -> None:
    # GIVEN a saver and a thread that was never written
    saver = _saver(fake)

    # WHEN it is deleted, THEN the 204 is success
    saver.delete_thread("never-written")
    assert fake.requests[-1].method == "DELETE"


def test_metadata_json_drops_only_non_json_leaves(fake: FakeMemoryService) -> None:
    # GIVEN metadata with non-JSON values nested inside JSON objects and lists
    saver = _saver(fake)
    meta = {
        "step": 1,
        "info": {"keep": "yes", "id": uuid.uuid4(), "nan": float("nan"), "deep": {"n": 2}},
        "tags": ["a", uuid.uuid4(), 3],
        "blob": b"\x00",
    }

    # WHEN it is stored
    saver.put(_cfg("t1"), empty_checkpoint(), meta, {})

    # THEN only the non-JSON leaves are removed and their parents are kept
    assert _body(fake.requests[-1])["metadataJson"] == {
        "step": 1,
        "info": {"keep": "yes", "deep": {"n": 2}},
        "tags": ["a", 3],
    }


def test_list_sends_only_scalar_filters_and_compares_the_rest_locally(
    fake: FakeMemoryService,
) -> None:
    # GIVEN two checkpoints with nested metadata, one holding a value that is not JSON
    saver = _saver(fake)
    marker = uuid.UUID("12345678-1234-5678-1234-567812345678")
    first = saver.put(_cfg("t1"), empty_checkpoint(), {"step": 0, "parents": {"": "root"}}, {})
    second_meta = {"step": 1, "parents": {"": "root", "sub": "c"}, "tags": ["a", "b"], "m": marker}
    second = saver.put(first, empty_checkpoint(), second_meta, {})
    first_id, second_id = (
        first["configurable"]["checkpoint_id"],
        second["configurable"]["checkpoint_id"],
    )
    fake.requests.clear()

    def _ids(query: dict[str, Any]) -> list[str]:
        return [
            t.config["configurable"]["checkpoint_id"] for t in saver.list(_cfg("t1"), filter=query)
        ]

    # WHEN filtering by an object, a list, a non-JSON value and a scalar
    by_object = _ids({"parents": {"": "root"}})
    by_object_request = fake.requests[-1]
    by_list = _ids({"tags": ["a", "b"]})
    by_marker = _ids({"m": marker, "step": 1})
    marker_request = fake.requests[-1]

    # THEN objects and lists match by equality on the client, and only scalars reach the server
    assert by_object == [first_id]
    assert "metadata" not in by_object_request.url.params
    assert by_list == [second_id]
    assert by_marker == [second_id]
    assert json.loads(marker_request.url.params["metadata"]) == {"step": 1}


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_list_with_checkpoint_id_reads_only_that_checkpoint(
    fake: FakeMemoryService, mode: str
) -> None:
    # GIVEN three checkpoints
    saver = _saver(fake)
    config = _cfg("t1")
    ids = []
    for step in range(3):
        config = _put(saver, config, step)
        ids.append(config["configurable"]["checkpoint_id"])
    fake.requests.clear()

    async def _list(cfg: RunnableConfig, **kwargs: Any) -> list[str]:
        if mode == "async":
            tuples = [t async for t in saver.alist(cfg, **kwargs)]
        else:
            tuples = list(saver.list(cfg, **kwargs))
        return [t.config["configurable"]["checkpoint_id"] for t in tuples]

    # WHEN listing one id plainly, with a matching and a failing filter, and before itself
    plain = await _list(_cfg("t1", checkpoint_id=ids[1]))
    matching = await _list(_cfg("t1", checkpoint_id=ids[1]), filter={"step": 1})
    failing = await _list(_cfg("t1", checkpoint_id=ids[1]), filter={"step": 2})
    not_before = await _list(
        _cfg("t1", checkpoint_id=ids[1]), before=_cfg("t1", checkpoint_id=ids[1])
    )
    missing = await _list(_cfg("t1", checkpoint_id="1ef00000-0000-6000-8000-000000000000"))

    # THEN each call is one GET of that checkpoint, yielding it only when it qualifies
    assert plain == [ids[1]] and matching == [ids[1]]
    assert failing == [] and not_before == [] and missing == []
    assert len(fake.requests) == 5
    assert all(r.url.path.endswith("/") and "limit" not in r.url.params for r in fake.requests)


def test_async_clients_are_kept_per_loop_and_all_closed(fake: FakeMemoryService) -> None:
    # GIVEN a saver used from two event loops, one after the other
    saver = _saver(fake)
    seen: list[httpx.AsyncClient] = []

    async def _use() -> None:
        assert await saver.aget_tuple(_cfg("t1")) is None
        seen.append(saver._get_async_client())

    asyncio.run(_use())
    asyncio.run(_use())

    # WHEN the saver is closed outside any loop
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        saver.close()

    # THEN each loop had its own client and every one of them is closed
    assert len(seen) == 2 and seen[0] is not seen[1]
    assert all(client.is_closed for client in seen)


def test_aclose_closes_clients_from_finished_loops(fake: FakeMemoryService) -> None:
    # GIVEN a saver whose first loop has finished
    saver = _saver(fake)
    clients: list[httpx.AsyncClient] = []

    async def _use() -> None:
        await saver.aget_tuple(_cfg("t1"))
        clients.append(saver._get_async_client())

    asyncio.run(_use())

    async def _use_then_aclose() -> None:
        await _use()
        await saver.aclose()

    # WHEN a second loop uses it and calls aclose
    asyncio.run(_use_then_aclose())

    # THEN the clients of both loops are closed
    assert len(clients) == 2
    assert all(client.is_closed for client in clients)


async def test_close_inside_running_loop_points_to_aclose(fake: FakeMemoryService) -> None:
    # GIVEN a saver with an open async client
    saver = _saver(fake)
    await saver.aget_tuple(_cfg("t1"))

    # WHEN close() is called inside the loop, THEN it asks for aclose()
    with pytest.raises(RuntimeError, match="aclose"):
        saver.close()
    await saver.aclose()
