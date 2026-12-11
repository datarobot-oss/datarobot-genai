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
"""Log behaviour of MemorySessionsCheckpointSaver against a fake memory sessions API."""

from __future__ import annotations

import json
import random
import threading
from typing import Any

import httpx
import pytest
from datarobot.application_utils.persistence import DRMemoryNotFoundError
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint

import datarobot_genai.langgraph.memory_sessions_checkpointer as msc
from datarobot_genai.langgraph.checkpoint_versions import next_channel_version
from datarobot_genai.langgraph.memory_sessions_checkpointer import CheckpointLogError
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointConfig
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver
from datarobot_genai.langgraph.memory_sessions_checkpointer import ThreadStateLostError
from tests.langgraph.fake_memory_sessions import SPACE_ID
from tests.langgraph.fake_memory_sessions import FakeMemorySessions
from tests.langgraph.fake_memory_sessions import FakeSession


@pytest.fixture
def fake() -> FakeMemorySessions:
    return FakeMemorySessions()


@pytest.fixture
def small_events(monkeypatch: pytest.MonkeyPatch) -> None:
    # Small budgets so a unit spans several events and batch calls.
    monkeypatch.setattr(msc, "EVENT_CHARS", 1000)
    monkeypatch.setattr(msc, "BATCH_CHARS", 2000)


def _saver(fake: FakeMemorySessions, **config: Any) -> MemorySessionsCheckpointSaver:
    settings = MemorySessionsCheckpointConfig(agent_memory_space_id=SPACE_ID, **config)
    return MemorySessionsCheckpointSaver(settings, client=fake.memory_client())


def _cfg(thread_id: str, checkpoint_id: str | None = None) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ""}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


async def _put(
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
    return await saver.aput(config, cp, {"step": step}, versions)


async def _pending(saver: MemorySessionsCheckpointSaver, config: RunnableConfig) -> list[Any]:
    tup = await saver.aget_tuple(config)
    assert tup is not None
    return sorted(tup.pending_writes or [])


def _only_session(fake: FakeMemorySessions) -> FakeSession:
    (session,) = fake.live()
    return session


def _fail_batch(fake: FakeMemorySessions, n: int, status: int = 422) -> None:
    seen = {"batches": 0}

    def _inner(request: httpx.Request) -> httpx.Response | None:
        if request.url.path.endswith("/events/batch/"):
            seen["batches"] += 1
            if seen["batches"] == n:
                return httpx.Response(status, json={"detail": "injected"})
        fake.injected.insert(0, _inner)
        return None

    fake.injected.append(_inner)


# Splitting.


def _assert_split(content: str, budget: int) -> None:
    result: dict[str, Any] = {}
    worker = threading.Thread(
        target=lambda: result.update(chunks=msc._split_content(content, "u" * 32, budget)),
        daemon=True,
    )
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "split did not finish"
    chunks = result["chunks"]
    assert all(chunks) and "".join(chunks) == content
    for i, chunk in enumerate(chunks):
        assert len(json.dumps(msc._wire_event("u" * 32, i, len(chunks), chunk))) <= budget


@pytest.mark.parametrize("budget", [1000, msc.EVENT_CHARS])
@pytest.mark.parametrize("payload", ["\n", "\t", "\\", '"', "\x01", '\n\\"\t\x02', "é\U0001f600"])
def test_split_terminates_and_fits_when_every_character_escapes(budget: int, payload: str) -> None:
    # GIVEN content where every character grows when JSON-escaped, WHEN split, THEN it fits
    _assert_split(payload * (3 * budget // len(payload)), budget)


def test_split_random_strings_round_trip() -> None:
    # GIVEN random strings mixing plain, escaped, control and non-ASCII characters
    rng = random.Random(1234)
    alphabet = 'abcXYZ019 "\\\n\t\r\x00\x01\x1f\x7féü中\U0001f600/'
    for _ in range(200):
        content = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6000)))
        # WHEN each is split, THEN every chunk fits and the chunks join back
        _assert_split(content, rng.randint(1000, 4000))


def test_split_rejects_a_budget_smaller_than_the_envelope() -> None:
    with pytest.raises(ValueError, match="too small"):
        msc._split_content("abc", "u" * 32, 100)


# Writes that fail partway.


@pytest.mark.usefixtures("small_events")
async def test_unit_cut_short_by_a_failed_batch_is_never_applied(fake: FakeMemorySessions) -> None:
    # GIVEN a stored checkpoint and a put_writes call whose second batch fails
    saver = _saver(fake)
    out = await _put(saver, _cfg("t1"))
    _fail_batch(fake, 2)

    # WHEN the call is made, THEN it raises with part of the unit in the log
    with pytest.raises(Exception, match="injected"):
        await saver.aput_writes(out, [(f"c{i}", "z" * 400) for i in range(20)], "lost")
    fake.injected.clear()
    assert len(_only_session(fake).events) > 1

    # AND neither this saver nor a new one applies it, while a later complete unit applies
    await saver.aput_writes(out, [("b", 1)], "kept")
    assert await _pending(saver, out) == [("kept", "b", 1)]
    assert await _pending(_saver(fake), out) == [("kept", "b", 1)]


@pytest.mark.usefixtures("small_events")
async def test_session_expiring_between_batches_raises_state_lost(
    fake: FakeMemorySessions,
) -> None:
    # GIVEN a unit spanning batches and a session that answers 404 to the second
    saver = _saver(fake)
    out = await _put(saver, _cfg("t1"))
    _fail_batch(fake, 2, status=404)

    # WHEN writes are stored, THEN the call raises and no reader applies the partial unit
    with pytest.raises(ThreadStateLostError):
        await saver.aput_writes(out, [(f"c{i}", "z" * 400) for i in range(20)], "task")
    fake.injected.clear()
    assert await _pending(_saver(fake), out) == []


async def test_put_after_the_session_expired_raises(fake: FakeMemorySessions) -> None:
    # GIVEN a thread whose session expired after its first checkpoint
    saver = _saver(fake)
    out = await _put(saver, _cfg("t1"), {"v": 1})
    _only_session(fake).deleted = True

    # WHEN this saver or a fresh replica continues from that checkpoint, THEN it raises
    for writer in (saver, _saver(fake)):
        with pytest.raises(ThreadStateLostError, match="expired or was deleted"):
            await writer.aput(out, empty_checkpoint(), {"step": 1}, {})

    # AND no session was recreated, while a new run starts a new one
    assert fake.live() == []
    await _put(saver, _cfg("t1"), {"v": 2})
    assert len(fake.live()) == 1


# Replay.


async def test_unreadable_unit_fails_every_read_and_applies_nothing(
    fake: FakeMemorySessions,
) -> None:
    # GIVEN a unit whose blob record is fine but whose checkpoint record is corrupt
    out = await _put(_saver(fake), _cfg("t1"), {"v": 1})
    event = _only_session(fake).events[0]
    original = event["body"]["content"]
    payload = json.loads(original)
    payload["records"][-1]["cp"] = ["msgpack", "not base64!"]
    event["body"]["content"] = json.dumps(payload)

    # WHEN a reader reads it twice, THEN both reads raise naming the unit and nothing applies
    reader = _saver(fake)
    for _ in range(2):
        with pytest.raises(CheckpointLogError, match=event["body"]["unit"]):
            await reader.aget_tuple(out)
    assert dict(reader._threads["t1"].cache.blobs) == {}

    # AND once the log is repaired the unit applies
    event["body"]["content"] = original
    tup = await reader.aget_tuple(out)
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}


async def test_interleaved_writers_resolve_like_a_fresh_replay(fake: FakeMemorySessions) -> None:
    # GIVEN two replicas that both read a checkpoint
    first, second = _saver(fake), _saver(fake)
    out = await _put(first, _cfg("t1"))
    assert await second.aget_tuple(out) is not None

    # WHEN both write the same task's regular and special channels, unaware of each other
    await first.aput_writes(out, [("a", "first"), ("__interrupt__", "first")], "task")
    await second.aput_writes(out, [("a", "second"), ("__interrupt__", "second")], "task")

    # THEN every replica and a fresh one see log order: regular first wins, special last wins
    expected = [("task", "__interrupt__", "second"), ("task", "a", "first")]
    for reader in (first, second, _saver(fake)):
        assert await _pending(reader, out) == expected


async def test_sequence_ids_need_not_start_at_zero(fake: FakeMemorySessions) -> None:
    # GIVEN a service whose first event id is large
    fake.first_sequence = 123_456
    saver = _saver(fake)
    config = await _put(saver, _cfg("t1"), {"v": 1})
    await _put(saver, config, {"v": 2}, step=1)

    # WHEN read by the writer and a new replica, THEN both see both checkpoints
    for reader in (saver, _saver(fake)):
        assert len([t async for t in reader.alist(_cfg("t1"))]) == 2


async def test_deleted_events_make_the_reader_replay_again(fake: FakeMemorySessions) -> None:
    # GIVEN a reader that replayed a log holding a foreign event
    writer, reader = _saver(fake), _saver(fake)
    config = await _put(writer, _cfg("t1"), {"v": 1})
    session = _only_session(fake)
    session.events.append({"body": {"content": "note"}, "sequenceId": session.next_sequence()})
    config = await _put(writer, config, {"v": 2}, step=1)
    assert len([t async for t in reader.alist(_cfg("t1"))]) == 2

    # WHEN the foreign event is deleted, shifting positions, and the writer appends again
    session.delete_event(session.events[1]["sequenceId"])
    newest = await _put(writer, config, {"v": 3}, step=2)

    # THEN the reader notices and sees the newest checkpoint
    tup = await reader.aget_tuple(_cfg("t1"))
    assert tup is not None
    assert tup.config["configurable"]["checkpoint_id"] == newest["configurable"]["checkpoint_id"]


async def test_reused_sequence_ids_make_the_reader_replay_again(fake: FakeMemorySessions) -> None:
    # GIVEN a reader that replayed two units
    writer, reader = _saver(fake), _saver(fake)
    config = await _put(writer, _cfg("t1"), {"v": 1})
    await _put(writer, config, {"v": 2}, step=1)
    assert len([t async for t in reader.alist(_cfg("t1"))]) == 2

    # WHEN the last event is deleted and a new unit takes its sequence id
    session = _only_session(fake)
    reused = session.events[-1]["sequenceId"]
    session.delete_event(reused)
    await _put(writer, config, {"v": 9}, step=5)
    assert session.events[-1]["sequenceId"] == reused

    # THEN the reader replays the log and sees exactly what it now holds
    assert {t.metadata["step"] async for t in reader.alist(_cfg("t1"))} == {0, 5}


# Sessions.


async def test_only_a_session_with_the_exact_key_is_used(fake: FakeMemorySessions) -> None:
    # GIVEN a list endpoint that ignores the key filter, with other threads' sessions first
    for i in range(msc.PAGE_SIZE + 20):
        await _put(_saver(fake), _cfg(f"other-{i}"))
    out = await _put(_saver(fake), _cfg("t1"), {"v": 1})
    fake.ignore_dedup_filter = True

    # WHEN a new saver reads t1 and deletes a thread that has no session
    tup = await _saver(fake).aget_tuple(out)
    await _saver(fake).adelete_thread("never-written")

    # THEN it found t1's session on the second page and deleted nothing else
    assert tup is not None and tup.checkpoint["channel_values"] == {"v": 1}
    assert len(fake.live()) == msc.PAGE_SIZE + 21


@pytest.mark.parametrize(
    ("config", "strategies"),
    [
        ({}, []),
        (
            {"checkpoint_session_ttl_seconds": 3600},
            [{"type": "soft_delete", "trigger": {"ttl": 3600}}],
        ),
        (
            {"checkpoint_session_idle_seconds": 60},
            [{"type": "soft_delete", "trigger": {"idle": 60}}],
        ),
    ],
)
async def test_retention_settings_become_lifecycle_strategies(
    fake: FakeMemorySessions, config: dict[str, Any], strategies: list[Any]
) -> None:
    await _put(_saver(fake, **config), _cfg("t1"))
    assert _only_session(fake).body["lifecycleStrategies"] == strategies


async def test_missing_memory_space_raises(fake: FakeMemorySessions) -> None:
    saver = MemorySessionsCheckpointSaver(
        MemorySessionsCheckpointConfig(agent_memory_space_id="missing"),
        client=fake.memory_client(),
    )
    with pytest.raises(DRMemoryNotFoundError):
        await saver.aget_tuple(_cfg("t1"))


def test_memory_space_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_MEMORY_SPACE_ID", raising=False)
    with pytest.raises(ValueError, match="AGENT_MEMORY_SPACE_ID"):
        MemorySessionsCheckpointSaver(MemorySessionsCheckpointConfig())


@pytest.mark.parametrize("method", ["get_tuple", "list", "put", "put_writes", "delete_thread"])
def test_sync_api_points_to_the_async_one(fake: FakeMemorySessions, method: str) -> None:
    with pytest.raises(NotImplementedError, match="async only"):
        getattr(_saver(fake), method)(_cfg("t1"))
