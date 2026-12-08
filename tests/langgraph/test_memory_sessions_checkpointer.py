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
"""Wire-level behaviour of MemorySessionsCheckpointSaver against a fake sessions API."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import threading
import time
import uuid
import warnings
from typing import Any

import httpx
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint

import datarobot_genai.langgraph.memory_sessions_checkpointer as msc
from datarobot_genai.langgraph.checkpoint_versions import next_channel_version
from datarobot_genai.langgraph.dr_fs_checkpointer import DataRobotFileSystemCheckpointSaver
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointError
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver
from tests.langgraph.fake_memory_sessions import BASE_URL
from tests.langgraph.fake_memory_sessions import SPACE_ID
from tests.langgraph.fake_memory_sessions import TOKEN
from tests.langgraph.fake_memory_sessions import FakeMemorySessions
from tests.langgraph.fake_memory_sessions import FakeSession


@pytest.fixture
def fake() -> FakeMemorySessions:
    return FakeMemorySessions()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []

    async def _asleep(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(time, "sleep", recorded.append)
    monkeypatch.setattr(asyncio, "sleep", _asleep)
    return recorded


def _saver(fake: FakeMemorySessions, **kwargs: Any) -> MemorySessionsCheckpointSaver:
    # Saver-owned clients over the fake, so the saver's retry layer is in the path.
    return MemorySessionsCheckpointSaver(
        endpoint=BASE_URL,
        api_token=kwargs.pop("api_token", TOKEN),
        memory_space_id=kwargs.pop("memory_space_id", SPACE_ID),
        transport=fake.transport(),
        async_transport=fake.transport(),
        **kwargs,
    )


def _cfg(thread_id: Any, ns: str = "", checkpoint_id: str | None = None) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ns}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _put(
    saver: MemorySessionsCheckpointSaver,
    config: RunnableConfig,
    values: dict[str, Any] | None = None,
    step: int = 0,
) -> RunnableConfig:
    cp = empty_checkpoint()
    versions = {}
    for k, v in (values or {}).items():
        cp["channel_values"][k] = v
        versions[k] = next_channel_version(None)
    cp["channel_versions"] = dict(versions)
    return saver.put(config, cp, {"source": "loop", "step": step}, versions)


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


def _posts(fake: FakeMemorySessions, suffix: str) -> list[httpx.Request]:
    return [r for r in fake.requests if r.method == "POST" and r.url.path.endswith(suffix)]


def _status(code: int, headers: dict[str, str] | None = None) -> Any:
    return lambda request: httpx.Response(
        code, json={"detail": f"injected {code}"}, headers=headers
    )


def _raise(exc: Exception) -> Any:
    def _inner(request: httpx.Request) -> None:
        raise exc

    return _inner


def _fail_nth_batch(fake: FakeMemorySessions, n: int) -> Any:
    seen = {"batches": 0}

    def _inner(request: httpx.Request) -> httpx.Response | None:
        if request.url.path.endswith("/events/batch/"):
            seen["batches"] += 1
            if seen["batches"] == n:
                return httpx.Response(422, json={"detail": "injected batch failure"})
        # Stay armed until the chosen batch arrives.
        fake.injected.insert(0, _inner)
        return None

    return _inner


def _only_session(fake: FakeMemorySessions) -> FakeSession:
    (session,) = fake.live()
    return session


def test_one_session_per_thread_with_hashed_dedup_key(fake: FakeMemorySessions) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN two checkpoints are stored on one thread, in two namespaces
    out = _put(saver, _cfg("thread-1"))
    _put(saver, _cfg("thread-1", ns="child:1"))
    saver.put_writes(out, [("a", 1)], "task")

    # THEN one session holds them, keyed by a hash of the thread id that fits the 72-char limit
    session = _only_session(fake)
    expected = "lgcp:" + hashlib.sha256(b"thread-1").hexdigest()
    assert session.dedup_key == expected and len(expected) <= 72
    assert session.body["participants"] == ["000000000000000000000000"]
    assert session.body["lifecycleStrategies"] == []
    assert len(_posts(fake, "/sessions/")) == 1


def test_session_ttl_becomes_a_soft_delete_strategy(fake: FakeMemorySessions) -> None:
    # GIVEN a saver with a session TTL
    saver = _saver(fake, session_ttl_seconds=3600)

    # WHEN it creates a session
    _put(saver, _cfg("t1"))

    # THEN the session carries a soft-delete strategy with that TTL
    assert _only_session(fake).body["lifecycleStrategies"] == [
        {"type": "soft_delete", "trigger": {"ttl": 3600}}
    ]


def test_dedup_conflict_adopts_the_existing_session(fake: FakeMemorySessions) -> None:
    # GIVEN another replica creates the thread's session between our lookup and our create
    saver = _saver(fake)
    other = _saver(fake)

    def _race(request: httpx.Request) -> None:
        if request.method == "POST" and request.url.path.endswith("/sessions/"):
            _put(other, _cfg("t1"), step=9)

    fake.injected.extend([lambda r: None, _race])

    # WHEN this saver stores a checkpoint
    _put(saver, _cfg("t1"), step=1)

    # THEN both checkpoints are in the one session the other replica created
    session = _only_session(fake)
    assert len(session.events) == 2
    assert len(list(saver.list(_cfg("t1")))) == 2


def test_events_are_status_events_with_unit_parts(fake: FakeMemorySessions) -> None:
    # GIVEN a saver
    saver = _saver(fake)

    # WHEN a checkpoint is stored
    _put(saver, _cfg("t1"), {"messages": ["hi"]})

    # THEN one status event from an agent carries the whole unit
    (event,) = _only_session(fake).events
    assert event["eventType"] == "status"
    assert event["emitterType"] == "agent"
    assert event["body"]["part"] == 0 and event["body"]["parts"] == 1
    payload = json.loads(event["body"]["content"])
    assert payload["v"] == 1
    assert [r["k"] for r in payload["records"]] == ["blob", "checkpoint"]


def test_large_values_are_split_across_events_and_reassembled(fake: FakeMemorySessions) -> None:
    # GIVEN a saver with small events and a value many times larger
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=50_000)
    big = "x" * 20_000

    # WHEN it is stored and read by a new saver
    out = _put(saver, _cfg("t1"), {"doc": big})
    tup = _saver(fake).get_tuple(out)

    # THEN the unit spans many events of one batch, each within the limit, and reads back whole
    events = _only_session(fake).events
    assert len(events) > 20
    assert all(len(e["body"]["content"]) <= 1000 for e in events)
    assert len({e["body"]["unit"] for e in events}) == 1
    assert [e["body"]["part"] for e in events] == list(range(len(events)))
    assert len(_posts(fake, "/events/batch/")) == 1
    assert tup is not None and tup.checkpoint["channel_values"] == {"doc": big}


def test_unit_over_batch_budget_uses_several_batches(fake: FakeMemorySessions) -> None:
    # GIVEN a saver whose batch budget holds three events
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=3000)

    # WHEN a unit needs about ten events
    out = _put(saver, _cfg("t1"), {"doc": "y" * 9000})

    # THEN it goes in several batches within the budget and still reads back
    batches = [_body(r)["events"] for r in _posts(fake, "/events/batch/")]
    assert len(batches) >= 3
    assert all(sum(len(e["body"]["content"]) for e in b) <= 3000 for b in batches)
    tup = _saver(fake).get_tuple(out)
    assert tup is not None and tup.checkpoint["channel_values"] == {"doc": "y" * 9000}


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_unit_cut_short_by_a_failed_batch_is_never_applied(
    fake: FakeMemorySessions, mode: str
) -> None:
    # GIVEN a stored checkpoint and a saver that splits units into several batches
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=2000)
    out = _put(saver, _cfg("t1"))
    fake.injected.append(_fail_nth_batch(fake, 2))
    writes = [(f"c{i}", "z" * 400) for i in range(20)]

    # WHEN the second batch of a put_writes call fails
    with pytest.raises(MemorySessionsCheckpointError) as info:
        if mode == "async":
            await saver.aput_writes(out, writes, "task")
        else:
            saver.put_writes(out, writes, "task")

    # THEN the error surfaces, part of the unit is in the log, and no reader sees any of it
    assert info.value.status_code == 422
    assert len(_only_session(fake).events) > 1
    for reader in (saver, _saver(fake)):
        tup = reader.get_tuple(out)
        assert tup is not None and tup.pending_writes == []


def test_a_later_complete_unit_is_applied_after_an_incomplete_one(
    fake: FakeMemorySessions,
) -> None:
    # GIVEN a put_writes call that failed halfway
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=2000)
    out = _put(saver, _cfg("t1"))
    fake.injected.append(_fail_nth_batch(fake, 2))
    with pytest.raises(MemorySessionsCheckpointError):
        saver.put_writes(out, [(f"c{i}", "z" * 400) for i in range(20)], "task-a")

    # WHEN another task's writes succeed
    saver.put_writes(out, [("b", 1)], "task-b")

    # THEN a new reader sees only the complete unit
    tup = _saver(fake).get_tuple(out)
    assert tup is not None and tup.pending_writes == [("task-b", "b", 1)]


def test_duplicated_units_are_applied_once(fake: FakeMemorySessions) -> None:
    # GIVEN two units for one interrupt channel, then a late duplicate of the first
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    saver.put_writes(out, [("__interrupt__", "first"), ("a", 1)], "task")
    first_unit = copy.deepcopy(_only_session(fake).events[-1])
    saver.put_writes(out, [("__interrupt__", "second"), ("a", 2)], "task")
    session = _only_session(fake)
    session.events.append({**first_unit, "sequenceId": session.next_sequence()})

    # WHEN a new saver replays the log
    tup = _saver(fake).get_tuple(out)

    # THEN the duplicate does not undo the later overwrite and regular writes keep their first value
    assert tup is not None
    assert sorted(tup.pending_writes or []) == [
        ("task", "__interrupt__", "second"),
        ("task", "a", 1),
    ]


def test_events_the_saver_did_not_write_are_skipped(fake: FakeMemorySessions) -> None:
    # GIVEN a thread log with an event from something else
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    session = _only_session(fake)
    session.events.append({"body": {"content": "hello"}, "sequenceId": session.next_sequence()})

    # WHEN a new saver reads it, THEN the foreign event is ignored
    assert _saver(fake).get_tuple(out) is not None


def test_unknown_record_format_raises(fake: FakeMemorySessions) -> None:
    # GIVEN a log written by a newer format
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    event = _only_session(fake).events[0]
    payload = json.loads(event["body"]["content"])
    event["body"]["content"] = json.dumps({**payload, "v": 99})

    # WHEN a new saver reads it, THEN it refuses instead of guessing
    with pytest.raises(MemorySessionsCheckpointError, match="format 99"):
        _saver(fake).get_tuple(out)


def test_reads_fetch_only_the_new_tail(fake: FakeMemorySessions) -> None:
    # GIVEN a saver that wrote two checkpoints
    saver = _saver(fake)
    config = _put(saver, _cfg("t1"))
    config = _put(saver, config, step=1)
    fake.requests.clear()

    # WHEN it reads twice
    saver.get_tuple(config)
    saver.get_tuple(_cfg("t1"))

    # THEN each read is one events call that re-reads only the last replayed event
    gets = [r for r in fake.requests if r.method == "GET"]
    assert len(gets) == 2
    assert all(r.url.params["offset"] == "1" for r in gets)


def test_appends_from_another_replica_are_picked_up(fake: FakeMemorySessions) -> None:
    # GIVEN two savers on one thread
    first = _saver(fake)
    second = _saver(fake)
    config = _put(first, _cfg("t1"), step=0)
    assert second.get_tuple(_cfg("t1")) is not None

    # WHEN the first appends another checkpoint
    newer = _put(first, config, step=1)

    # THEN the second sees it on its next read
    tup = second.get_tuple(_cfg("t1"))
    assert tup is not None
    assert tup.config["configurable"]["checkpoint_id"] == newer["configurable"]["checkpoint_id"]


def test_long_logs_are_read_page_by_page(fake: FakeMemorySessions) -> None:
    # GIVEN more units than one page of events
    saver = _saver(fake)
    config = _cfg("t1")
    for step in range(msc.PAGE_SIZE + 20):
        config = _put(saver, config, step=step)
    fake.requests.clear()

    # WHEN a new saver reads the thread
    listed = list(_saver(fake).list(_cfg("t1")))

    # THEN it pages through the log
    offsets = [r.url.params["offset"] for r in fake.requests if r.url.path.endswith("/events/")]
    assert offsets == ["0", str(msc.PAGE_SIZE - 1)]
    assert len(listed) == msc.PAGE_SIZE + 20


def test_session_deleted_elsewhere_is_looked_up_again(fake: FakeMemorySessions) -> None:
    # GIVEN a saver that read a thread, whose session another replica then deletes
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))
    assert saver.get_tuple(out) is not None
    _saver(fake).delete_thread("t1")

    # WHEN the saver reads and writes the thread again
    missing = saver.get_tuple(_cfg("t1"))
    _put(saver, _cfg("t1"), step=5)

    # THEN the old state is gone and a new session holds the new checkpoint
    assert missing is None
    assert len(fake.live()) == 1
    tup = _saver(fake).get_tuple(_cfg("t1"))
    assert tup is not None and tup.metadata["step"] == 5


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_delete_thread_removes_the_session(fake: FakeMemorySessions, mode: str) -> None:
    # GIVEN a stored thread and a thread that was never written
    saver = _saver(fake)
    _put(saver, _cfg("t1"))

    # WHEN both are deleted
    if mode == "async":
        await saver.adelete_thread("t1")
        await saver.adelete_thread("never")
    else:
        saver.delete_thread("t1")
        saver.delete_thread("never")

    # THEN the session is soft-deleted, its key is free again and reads find nothing
    assert fake.live() == []
    assert saver.get_tuple(_cfg("t1")) is None
    _put(saver, _cfg("t1"))
    assert len(fake.live()) == 1


@pytest.mark.parametrize("op", ["get", "put", "delete"])
def test_missing_memory_space_raises(fake: FakeMemorySessions, op: str) -> None:
    # GIVEN a saver pointed at a memory space that does not exist
    saver = _saver(fake, memory_space_id="missing")

    # WHEN it is used, THEN the 404 raises instead of looking like an empty thread
    with pytest.raises(MemorySessionsCheckpointError) as info:
        if op == "get":
            saver.get_tuple(_cfg("t1"))
        elif op == "put":
            _put(saver, _cfg("t1"))
        else:
            saver.delete_thread("t1")
    assert info.value.status_code == 404


def test_wrong_token_raises(fake: FakeMemorySessions) -> None:
    # GIVEN a saver with a bad token, WHEN it reads, THEN the 401 raises
    with pytest.raises(MemorySessionsCheckpointError) as info:
        _saver(fake, api_token="nope").get_tuple(_cfg("t1"))
    assert info.value.status_code == 401


@pytest.mark.parametrize(
    "failure",
    [
        _status(500),
        _status(503),
        _status(429, {"Retry-After": "0"}),
        _raise(httpx.ConnectError("refused")),
        _raise(httpx.ReadTimeout("slow")),
    ],
    ids=["500", "503", "429", "connect", "timeout"],
)
def test_transient_failures_are_retried(
    fake: FakeMemorySessions, sleeps: list[float], failure: Any
) -> None:
    # GIVEN a service that fails twice before answering
    saver = _saver(fake)
    fake.injected.extend([failure, failure])

    # WHEN a checkpoint is stored
    out = _put(saver, _cfg("t1"))

    # THEN it succeeds after two retries
    assert len(sleeps) == 2
    assert _saver(fake).get_tuple(out) is not None


async def test_transient_failures_are_retried_async(
    fake: FakeMemorySessions, sleeps: list[float]
) -> None:
    # GIVEN a service that fails once with 502 and once with a connection error
    saver = _saver(fake)
    fake.injected.extend([_status(502), _raise(httpx.ConnectError("refused"))])

    # WHEN a checkpoint is stored asynchronously
    out = await saver.aput(_cfg("t1"), empty_checkpoint(), {"step": 0}, {})

    # THEN it succeeds after two retries
    assert await saver.aget_tuple(out) is not None
    assert len(sleeps) == 2


def test_retry_that_duplicates_a_batch_is_harmless(
    fake: FakeMemorySessions, sleeps: list[float]
) -> None:
    # GIVEN a batch the service stores but whose response is lost, so the client retries it
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"))

    def _store_then_fail(request: httpx.Request) -> httpx.Response | None:
        if request.url.path.endswith("/events/batch/"):
            fake.injected.insert(0, lambda r: None)
            fake.handle(request)
            raise httpx.ReadTimeout("response lost")
        return None

    fake.injected.append(_store_then_fail)

    # WHEN writes are stored
    saver.put_writes(out, [("a", 1), ("__interrupt__", "x")], "task")

    # THEN the log holds the unit twice and a reader applies it once
    units = [e["body"]["unit"] for e in _only_session(fake).events]
    assert len(units) == 3 and units[1] == units[2]
    tup = _saver(fake).get_tuple(out)
    assert tup is not None and sorted(tup.pending_writes or []) == [
        ("task", "__interrupt__", "x"),
        ("task", "a", 1),
    ]


async def test_retries_exhausted_raise_without_status(
    fake: FakeMemorySessions, sleeps: list[float]
) -> None:
    # GIVEN a service that always times out
    saver = _saver(fake, max_retries=1)
    fake.injected.extend([_raise(httpx.ReadTimeout("slow"))] * 2)

    # WHEN reading, THEN both attempts run and the error keeps the cause
    with pytest.raises(MemorySessionsCheckpointError) as info:
        await saver.aget_tuple(_cfg("t1"))
    assert len(fake.requests) == 2
    assert info.value.status_code is None
    assert isinstance(info.value.__cause__, httpx.ReadTimeout)


def test_user_supplied_client_is_not_retried(fake: FakeMemorySessions, sleeps: list[float]) -> None:
    # GIVEN a saver using the caller's own client
    saver = MemorySessionsCheckpointSaver(
        endpoint=BASE_URL, api_token=TOKEN, memory_space_id=SPACE_ID, client=fake.client()
    )
    fake.injected.append(_status(503))

    # WHEN the service answers 503, THEN the error surfaces after one attempt
    with pytest.raises(MemorySessionsCheckpointError) as info:
        saver.get_tuple(_cfg("t1"))
    assert info.value.status_code == 503
    assert len(fake.requests) == 1
    assert sleeps == []


def test_evicted_threads_are_replayed(fake: FakeMemorySessions) -> None:
    # GIVEN a saver that caches one thread
    saver = _saver(fake, cached_threads=1)
    first = _put(saver, _cfg("t1"), {"v": 1})

    # WHEN a second thread pushes the first out of the cache
    _put(saver, _cfg("t2"), {"v": 2})
    tup = saver.get_tuple(first)

    # THEN the first is read back from its log
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}


def test_ids_may_be_ints_or_uuids(fake: FakeMemorySessions) -> None:
    # GIVEN thread ids that are not strings, as InMemorySaver accepts
    saver = _saver(fake)
    thread_uuid = uuid.uuid4()

    # WHEN storing, reading, listing and deleting with them
    out = _put(saver, _cfg(42))
    _put(saver, _cfg(thread_uuid))
    listed = list(saver.list({"configurable": {"thread_id": 42}}))
    saver.delete_thread(thread_uuid)  # type: ignore[arg-type]

    # THEN they behave as their string form
    assert out["configurable"]["thread_id"] == "42"
    assert len(listed) == 1
    assert saver.get_tuple(_cfg("42")) is not None
    assert saver.get_tuple(_cfg(str(thread_uuid))) is None


def test_list_without_thread_id_raises(fake: FakeMemorySessions) -> None:
    # GIVEN a saver, WHEN listing across threads, THEN it raises
    with pytest.raises(ValueError, match="thread_id"):
        list(_saver(fake).list(None))


def test_from_env_reads_documented_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    # GIVEN the documented environment variables
    monkeypatch.setenv("DATAROBOT_ENDPOINT", "https://dr.example.test/api/v2/")
    monkeypatch.setenv("DATAROBOT_API_TOKEN", "env-token")
    monkeypatch.setenv("AGENT_MEMORY_SPACE_ID", "env-space")

    # WHEN building from the environment, with and without an override
    saver = MemorySessionsCheckpointSaver.from_env()
    override = MemorySessionsCheckpointSaver.from_env(memory_space_id="explicit")

    # THEN the memory mount and the space come from the environment unless overridden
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
        MemorySessionsCheckpointSaver.from_env()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint": ""},
        {"api_token": ""},
        {"memory_space_id": ""},
        {"max_retries": -1},
        {"max_event_chars": 0},
        {"max_event_chars": 999},
        {"max_event_chars": 1000, "max_batch_chars": 999},
        {"cached_threads": 0},
        {"session_ttl_seconds": 0},
        {"session_idle_seconds": 0},
        {"session_ttl_seconds": 60, "session_idle_seconds": 60},
        {"max_event_chars": 900_001},
        {"max_batch_chars": 18_000_001},
        {"replay_window_events": 0},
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
        MemorySessionsCheckpointSaver(**args)


def test_both_savers_number_versions_the_same_way(fake: FakeMemorySessions) -> None:
    # GIVEN both savers
    sessions = _saver(fake)
    fs = DataRobotFileSystemCheckpointSaver(fs=None, root="/v")  # type: ignore[arg-type]

    # WHEN versions are chained
    v1 = sessions.get_next_version(None, None)
    v2 = fs.get_next_version(v1, None)

    # THEN both use the shared fixed-width counter
    assert v1.startswith(f"{1:032}.") and v2.startswith(f"{2:032}.")


def test_async_clients_are_kept_per_loop_and_all_closed(fake: FakeMemorySessions) -> None:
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


def test_aclose_closes_clients_from_finished_loops(fake: FakeMemorySessions) -> None:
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


async def test_close_inside_running_loop_points_to_aclose(fake: FakeMemorySessions) -> None:
    # GIVEN a saver with an open async client
    saver = _saver(fake)
    await saver.aget_tuple(_cfg("t1"))

    # WHEN close() is called inside the loop, THEN it asks for aclose()
    with pytest.raises(RuntimeError, match="aclose"):
        saver.close()
    await saver.aclose()


def _pending(saver: MemorySessionsCheckpointSaver, config: RunnableConfig) -> list[Any]:
    tup = saver.get_tuple(config)
    assert tup is not None
    return sorted(tup.pending_writes or [])


def test_unreadable_unit_fails_every_read_and_applies_nothing(fake: FakeMemorySessions) -> None:
    # GIVEN a unit whose blob record is fine but whose checkpoint record is corrupt
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"), {"v": 1})
    event = _only_session(fake).events[0]
    original = event["body"]["content"]
    payload = json.loads(original)
    payload["records"][-1]["cp"] = ["msgpack", "not base64!"]
    event["body"]["content"] = json.dumps(payload)

    # WHEN a new saver reads it twice
    reader = _saver(fake)
    for _ in range(2):
        with pytest.raises(MemorySessionsCheckpointError, match=event["body"]["unit"]):
            reader.get_tuple(out)

    # THEN nothing of the unit reached the cache, and once the log is repaired it applies
    state = reader._threads["t1"]
    assert state.watermark is None and dict(state.cache.blobs) == {}
    event["body"]["content"] = original
    tup = reader.get_tuple(out)
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_writes_after_the_session_expired_raise(fake: FakeMemorySessions, mode: str) -> None:
    # GIVEN a run whose thread session expires after its first checkpoint
    saver = _saver(fake)
    out = _put(saver, _cfg("t1"), {"v": 1})
    assert saver.get_tuple(out) is not None
    _only_session(fake).deleted = True

    # WHEN the run stores writes, then continues from that checkpoint
    with pytest.raises(msc.MemorySessionsThreadStateLostError, match="expired or was deleted"):
        if mode == "async":
            await saver.aput_writes(out, [("a", 1)], "task")
        else:
            saver.put_writes(out, [("a", 1)], "task")
    child = empty_checkpoint()
    with pytest.raises(msc.MemorySessionsThreadStateLostError, match="no longer holds"):
        if mode == "async":
            await saver.aput(out, child, {"step": 1}, {})
        else:
            saver.put(out, child, {"step": 1}, {})

    # THEN no session was recreated with a checkpoint pointing at missing state
    assert fake.live() == []

    # AND a new run on the thread starts a new session
    _put(saver, _cfg("t1"), {"v": 2})
    assert len(fake.live()) == 1


def test_a_fresh_replica_cannot_continue_an_expired_thread(fake: FakeMemorySessions) -> None:
    # GIVEN a thread whose session expired, and a replica that never cached it
    out = _put(_saver(fake), _cfg("t1"), {"v": 1})
    _only_session(fake).deleted = True

    # WHEN that replica continues from the old checkpoint, THEN it raises and creates nothing
    with pytest.raises(msc.MemorySessionsThreadStateLostError, match="no longer holds"):
        _saver(fake).put(out, empty_checkpoint(), {"step": 1}, {})
    assert fake.live() == []


@pytest.mark.parametrize(
    ("kwargs", "strategies"),
    [
        ({}, []),
        ({"session_ttl_seconds": 3600}, [{"type": "soft_delete", "trigger": {"ttl": 3600}}]),
        ({"session_idle_seconds": 600}, [{"type": "soft_delete", "trigger": {"idle": 600}}]),
    ],
)
def test_retention_options_become_lifecycle_strategies(
    fake: FakeMemorySessions, kwargs: dict[str, Any], strategies: list[Any]
) -> None:
    # GIVEN a saver with a retention option, WHEN it creates a session
    _put(_saver(fake, **kwargs), _cfg("t1"))

    # THEN the session carries the matching soft-delete strategy
    assert _only_session(fake).body["lifecycleStrategies"] == strategies


async def test_eviction_during_a_read_does_not_lose_the_answer(fake: FakeMemorySessions) -> None:
    # GIVEN two stored threads and a saver that caches one thread, whose read of t1 is held
    writer = _saver(fake)
    t1 = _put(writer, _cfg("t1"), {"v": 1})
    _put(writer, _cfg("t2"), {"v": 2})
    t1_session = next(s.id for s in fake.live() if s.dedup_key == msc._dedup_key("t1"))
    gate = asyncio.Event()

    class _Held(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await request.aread()
            if t1_session in request.url.path and request.url.path.endswith("/events/"):
                await gate.wait()
            return fake.handle(request)

    saver = MemorySessionsCheckpointSaver(
        endpoint=BASE_URL,
        api_token=TOKEN,
        memory_space_id=SPACE_ID,
        async_transport=_Held(),
        cached_threads=1,
    )

    # WHEN t2 is read, evicting t1, while the read of t1 waits on the service
    read_t1 = asyncio.create_task(saver.aget_tuple(t1))
    await asyncio.sleep(0)
    assert await saver.aget_tuple(_cfg("t2")) is not None
    gate.set()

    # THEN the read of t1 still answers from the state it replayed
    tup = await read_t1
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}
    await saver.aclose()


def test_interleaved_writers_resolve_like_a_fresh_replay(fake: FakeMemorySessions) -> None:
    # GIVEN two replicas that both read a checkpoint
    first = _saver(fake)
    second = _saver(fake)
    out = _put(first, _cfg("t1"))
    assert second.get_tuple(out) is not None

    # WHEN both write the same task's regular and special channels, each unaware of the other
    first.put_writes(out, [("a", "first"), ("__interrupt__", "first")], "task")
    second.put_writes(out, [("a", "second"), ("__interrupt__", "second")], "task")
    first.put_writes(out, [("b", "first"), ("__error__", "first")], "task-2")

    # THEN every replica, and a fresh one, sees log order: regular first wins, special last wins
    expected = [
        ("task", "__interrupt__", "second"),
        ("task", "a", "first"),
        ("task-2", "__error__", "first"),
        ("task-2", "b", "first"),
    ]
    assert _pending(first, out) == expected
    assert _pending(second, out) == expected
    assert _pending(_saver(fake), out) == expected


def test_sessions_with_another_dedup_key_are_never_used(fake: FakeMemorySessions) -> None:
    # GIVEN a session list response that also returns a session with a different key
    saver = _saver(fake)
    _put(_saver(fake), _cfg("other"))
    other = _only_session(fake)

    def _loose_filter(request: httpx.Request) -> httpx.Response | None:
        if request.method == "GET" and request.url.path.endswith("/sessions/"):
            item = {"id": other.id, "deduplicationKey": other.dedup_key, "participants": []}
            return httpx.Response(
                200, json={"items": [item], "offset": 0, "limit": 100, "total": 1}
            )
        return None

    # WHEN the saver reads and deletes thread t1
    fake.injected.append(_loose_filter)
    assert saver.get_tuple(_cfg("t1")) is None
    fake.injected.append(_loose_filter)
    saver.delete_thread("t1")

    # THEN the other thread's session was neither read nor deleted
    assert fake.live() == [other]
    assert not [r for r in fake.requests if r.method == "DELETE"]


def test_sequence_ids_need_not_start_at_zero(fake: FakeMemorySessions) -> None:
    # GIVEN a service whose first event id is large
    fake.first_sequence = 123_456
    saver = _saver(fake)

    # WHEN a thread is written and read by a new saver
    config = _put(saver, _cfg("t1"), {"v": 1})
    config = _put(saver, config, {"v": 2}, step=1)

    # THEN both savers see both checkpoints
    assert [e["sequenceId"] for e in _only_session(fake).events] == [123_456, 123_457]
    assert len(list(saver.list(_cfg("t1")))) == 2
    assert len(list(_saver(fake).list(_cfg("t1")))) == 2


def test_deleted_events_make_the_reader_replay_again(fake: FakeMemorySessions) -> None:
    # GIVEN a reader that replayed a log holding a foreign event
    writer = _saver(fake)
    reader = _saver(fake)
    config = _put(writer, _cfg("t1"), {"v": 1})
    session = _only_session(fake)
    session.events.append({"body": {"content": "note"}, "sequenceId": session.next_sequence()})
    config = _put(writer, config, {"v": 2}, step=1)
    assert len(list(reader.list(_cfg("t1")))) == 2

    # WHEN the foreign event is deleted, shifting positions, and the writer appends again
    session.delete_event(session.events[1]["sequenceId"])
    newest = _put(writer, config, {"v": 3}, step=2)

    # THEN the reader notices and still sees the newest checkpoint
    tup = reader.get_tuple(_cfg("t1"))
    assert tup is not None
    assert tup.config["configurable"]["checkpoint_id"] == newest["configurable"]["checkpoint_id"]


def test_reused_sequence_ids_make_the_reader_replay_again(fake: FakeMemorySessions) -> None:
    # GIVEN a reader that replayed two units
    writer = _saver(fake)
    reader = _saver(fake)
    config = _put(writer, _cfg("t1"), {"v": 1})
    _put(writer, config, {"v": 2}, step=1)
    assert len(list(reader.list(_cfg("t1")))) == 2

    # WHEN the last event is deleted and a new unit takes its sequence id
    session = _only_session(fake)
    reused = session.events[-1]["sequenceId"]
    session.delete_event(reused)
    replacement = _put(writer, config, {"v": 9}, step=5)

    # THEN the reader replays the log and sees exactly what it now holds
    assert session.events[-1]["sequenceId"] == reused
    listed = list(reader.list(_cfg("t1")))
    assert {t.metadata["step"] for t in listed} == {0, 5}
    assert reader.get_tuple(replacement) is not None


def test_many_small_records_stay_under_the_event_budget(fake: FakeMemorySessions) -> None:
    # GIVEN a small event budget and a unit of many small records
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=5000)
    out = _put(saver, _cfg("t1"))

    # WHEN many tiny writes are stored
    saver.put_writes(out, [(f"c{i}", i) for i in range(300)], "task")

    # THEN every serialized event fits the budget, and every batch fits its budget
    for request in _posts(fake, "/events/batch/"):
        events = _body(request)["events"]
        assert all(len(json.dumps(e)) <= 1000 for e in events)
        assert sum(len(json.dumps(e)) + 2 for e in events) + 2 <= 5000
    assert len(_pending(_saver(fake), out)) == 300


def test_largest_events_fit_the_service_limit(fake: FakeMemorySessions) -> None:
    # GIVEN the largest event budget the saver allows
    saver = _saver(fake, max_event_chars=msc.MAX_EVENT_CHARS, max_batch_chars=msc.MAX_BATCH_CHARS)

    # WHEN a value larger than one event is stored
    out = _put(saver, _cfg("t1"), {"doc": "q" * 2_000_000})

    # THEN each event is within the budget and the fake, which counts whole bodies, took them
    events = _only_session(fake).events
    assert len(events) >= 3
    assert all(len(json.dumps(e["body"])) <= msc.MAX_EVENT_CHARS for e in events)
    tup = _saver(fake).get_tuple(out)
    assert tup is not None and len(tup.checkpoint["channel_values"]["doc"]) == 2_000_000


def test_stale_partial_units_and_old_unit_ids_are_dropped(
    fake: FakeMemorySessions, caplog: pytest.LogCaptureFixture
) -> None:
    # GIVEN a unit cut short, followed by many complete units, and a small replay window
    writer = _saver(fake, max_event_chars=1000, max_batch_chars=2000)
    out = _put(writer, _cfg("t1"))
    fake.injected.append(_fail_nth_batch(fake, 2))
    with pytest.raises(MemorySessionsCheckpointError):
        writer.put_writes(out, [(f"c{i}", "z" * 400) for i in range(20)], "lost")
    for i in range(30):
        writer.put_writes(out, [("n", i)], f"task-{i}")

    # WHEN a reader with a ten-event window replays the log
    reader = _saver(fake, replay_window_events=10)
    with caplog.at_level("WARNING"):
        writes = _pending(reader, out)

    # THEN the partial unit is dropped with a warning and only recent unit ids are kept
    state = reader._threads["t1"]
    assert state.pending == {}
    assert len(state.done) <= 11
    assert "Dropping incomplete checkpoint unit" in caplog.text
    assert len(writes) == 30


def test_clients_are_created_once_across_threads(fake: FakeMemorySessions) -> None:
    # GIVEN a saver used from many threads and event loops at once
    import concurrent.futures

    saver = _saver(fake)
    _put(saver, _cfg("t1"))

    def _work(i: int) -> None:
        assert saver.get_tuple(_cfg("t1")) is not None

        async def _a() -> None:
            assert await saver.aget_tuple(_cfg("t1")) is not None

        asyncio.run(_a())

    # WHEN they all read
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_work, range(32)))
    clients = [c for _, c in saver._async_clients.values()] + list(saver._stale_async_clients)
    sync_client = saver._client

    # THEN one sync client exists, and closing closes every async client created
    saver.close()
    assert sync_client is not None and sync_client.is_closed
    assert clients and all(c.is_closed for c in clients)
    assert not saver._async_clients and not saver._stale_async_clients


def _within(seconds: float, fn: Any) -> Any:
    """Run ``fn`` in a thread and fail if it does not finish in time (guards against hangs)."""
    result: dict[str, Any] = {}

    def _target() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:
            result["error"] = exc

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"did not finish within {seconds} seconds"
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _assert_split(content: str, budget: int) -> None:
    unit = "u" * 32
    chunks = _within(10, lambda: msc._split_content(content, unit, budget))
    assert all(chunks), "empty chunk"
    assert "".join(chunks) == content
    for i, chunk in enumerate(chunks):
        assert len(json.dumps(msc._event(unit, i, len(chunks), chunk))) <= budget


@pytest.mark.parametrize("budget", [1000, msc.MAX_EVENT_CHARS])
@pytest.mark.parametrize(
    "payload",
    ["\n", "\t", "\\", '"', "\x01", '\n\\"\t\x02', "é\U0001f600"],
    ids=["newline", "tab", "backslash", "quote", "control", "mix", "unicode"],
)
def test_split_terminates_and_fits_when_every_character_escapes(budget: int, payload: str) -> None:
    # GIVEN content where every character grows when JSON-escaped
    content = payload * (3 * budget // len(payload))

    # WHEN it is split, THEN it finishes quickly, fits the budget and joins back unchanged
    _assert_split(content, budget)


def test_split_random_strings_round_trip() -> None:
    # GIVEN random strings mixing plain, escaped, control and non-ASCII characters
    rng = random.Random(1234)
    alphabet = 'abcXYZ019 "\\\n\t\r\x00\x01\x1f\x7féü中\U0001f600/'
    for _ in range(200):
        content = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6000)))
        budget = rng.randint(1000, 4000)

        # WHEN each is split, THEN every chunk fits and the chunks join back
        _assert_split(content, budget)


def test_split_rejects_a_budget_that_cannot_hold_the_envelope() -> None:
    # GIVEN a budget smaller than an event's own envelope, WHEN splitting, THEN it refuses
    with pytest.raises(ValueError, match="too small"):
        msc._split_content("abc", "u" * 32, 100)


def test_units_full_of_escaped_characters_round_trip(fake: FakeMemorySessions) -> None:
    # GIVEN a stored checkpoint and writes whose channel names escape twice in an event
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=20_000)
    out = _put(saver, _cfg("t1"))
    channels = ["\n" * 700, "\\" * 700, '"' * 700, '\t"\\\n' * 175]

    # WHEN they are stored (guarded against hanging)
    _within(10, lambda: saver.put_writes(out, [(c, i) for i, c in enumerate(channels)], "t"))

    # THEN every event fits the budget and a new replica reads the writes back
    for request in _posts(fake, "/events/batch/"):
        assert all(len(json.dumps(e)) <= 1000 for e in _body(request)["events"])
    assert _pending(_saver(fake), out) == sorted(("t", c, i) for i, c in enumerate(channels))


def _history_chain(saver: MemorySessionsCheckpointSaver) -> tuple[RunnableConfig, RunnableConfig]:
    root = _put(saver, _cfg("t1"), {"msgs": ["a"]})
    saver.put_writes(root, [("msgs", "b"), ("other", 1)], "task")
    middle = saver.put(root, empty_checkpoint(), {"step": 1}, {})
    saver.put_writes(middle, [("msgs", "c")], "task")
    target = saver.put(middle, empty_checkpoint(), {"step": 2}, {})
    saver.put_writes(target, [("msgs", "pending")], "task")
    return root, target


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_delta_channel_history_walks_the_log(fake: FakeMemorySessions, mode: str) -> None:
    # GIVEN a seed value, writes on two ancestors, and a pending write on the target
    saver = _saver(fake)
    _, target = _history_chain(saver)

    # WHEN the history is read by the writer and by a restarted replica
    results = []
    for reader in (saver, _saver(fake)):
        fake.requests.clear()
        if mode == "async":
            results.append(
                await reader.aget_delta_channel_history(config=target, channels=["msgs"])
            )
        else:
            results.append(reader.get_delta_channel_history(config=target, channels=["msgs"]))
        assert any(r.url.path.endswith("/events/") for r in fake.requests)

    # THEN both see the seed and the ancestors' writes, oldest first, without the target's own
    for result in results:
        assert result["msgs"]["seed"] == ["a"]
        assert [w[2] for w in result["msgs"]["writes"]] == ["b", "c"]


def test_find_session_pages_past_non_matching_sessions(fake: FakeMemorySessions) -> None:
    # GIVEN a service whose session list ignores the key filter, with the match on page two
    for i in range(msc.PAGE_SIZE + 20):
        _put(_saver(fake), _cfg(f"other-{i}"))
    out = _put(_saver(fake), _cfg("t1"), {"v": 1})
    fake.ignore_dedup_filter = True
    fake.requests.clear()

    # WHEN a new saver reads the thread
    tup = _saver(fake).get_tuple(out)

    # THEN it paged through the list and used only the matching session
    offsets = [
        r.url.params["offset"]
        for r in fake.requests
        if r.method == "GET" and r.url.path.endswith("/sessions/")
    ]
    assert offsets == ["0", str(msc.PAGE_SIZE)]
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}


class _Yielding(httpx.AsyncBaseTransport):
    """Yields to the event loop before every request, so concurrent calls interleave."""

    def __init__(self, fake: FakeMemorySessions) -> None:
        self.fake = fake

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        for _ in range(3):
            await asyncio.sleep(0)
        return self.fake.handle(request)


async def test_concurrent_multi_batch_calls_on_one_saver(fake: FakeMemorySessions) -> None:
    # GIVEN one saver whose units each need several batch calls, with interleaving requests
    saver = MemorySessionsCheckpointSaver(
        endpoint=BASE_URL,
        api_token=TOKEN,
        memory_space_id=SPACE_ID,
        async_transport=_Yielding(fake),
        max_event_chars=1000,
        max_batch_chars=2000,
    )
    out = await saver.aput(_cfg("t1"), empty_checkpoint(), {"step": 0}, {})
    big = "w" * 3000
    child = empty_checkpoint()
    child["channel_values"]["doc"] = big
    child["channel_versions"]["doc"] = next_channel_version(None)

    # WHEN two put_writes calls and a put run at once on the same saver
    await asyncio.gather(
        saver.aput_writes(out, [("a", big), ("__interrupt__", "x")], "task-a"),
        saver.aput_writes(out, [("a", big + "b"), ("__interrupt__", "y")], "task-b"),
        saver.aput(out, child, {"step": 1}, dict(child["channel_versions"])),
    )

    # THEN their batches interleaved in the log, each unit applied once, and a fresh replica agrees
    units = [e["body"]["unit"] for e in _only_session(fake).events]
    runs = sum(1 for i in range(1, len(units)) if units[i] != units[i - 1])
    assert runs > 3
    fresh = _saver(fake)
    for reader_tuple in (await saver.aget_tuple(out), fresh.get_tuple(out)):
        assert reader_tuple is not None
        assert sorted(reader_tuple.pending_writes or []) == [
            ("task-a", "__interrupt__", "x"),
            ("task-a", "a", big),
            ("task-b", "__interrupt__", "y"),
            ("task-b", "a", big + "b"),
        ]
    latest_here = await saver.aget_tuple(_cfg("t1"))
    latest_fresh = fresh.get_tuple(_cfg("t1"))
    assert latest_here is not None and latest_fresh is not None
    assert latest_here.checkpoint["channel_values"] == latest_fresh.checkpoint["channel_values"]
    assert latest_here.checkpoint["channel_values"] == {"doc": big}
    await saver.aclose()


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_session_expiring_between_batches_of_one_unit(
    fake: FakeMemorySessions, mode: str
) -> None:
    # GIVEN a unit that needs several batches, and a session that answers 404 to the second
    saver = _saver(fake, max_event_chars=1000, max_batch_chars=2000)
    out = _put(saver, _cfg("t1"))
    seen = {"batches": 0}

    def _expire_on_second(request: httpx.Request) -> httpx.Response | None:
        if request.url.path.endswith("/events/batch/"):
            seen["batches"] += 1
            if seen["batches"] == 2:
                return httpx.Response(404, json={"detail": "Session not found"})
        fake.injected.insert(0, _expire_on_second)
        return None

    fake.injected.append(_expire_on_second)
    writes = [(f"c{i}", "z" * 400) for i in range(20)]

    # WHEN the call is made
    with pytest.raises(msc.MemorySessionsThreadStateLostError):
        if mode == "async":
            await saver.aput_writes(out, writes, "task")
        else:
            saver.put_writes(out, writes, "task")
    fake.injected.clear()

    # THEN the first batch is in the log, and neither this saver nor a new one applies it
    assert len(_only_session(fake).events) > 1
    for reader in (saver, _saver(fake)):
        tup = reader.get_tuple(out)
        assert tup is not None and tup.pending_writes == []
