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
"""Async InMemorySaver made durable by an event log per thread in DataRobot memory sessions."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import uuid
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator
from collections.abc import Generator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from typing import Annotated
from typing import Any
from typing import ClassVar
from typing import NoReturn
from typing import cast

import httpx
from datarobot.application_utils.persistence import DRDeduplicationKey
from datarobot.application_utils.persistence import DREvent
from datarobot.application_utils.persistence import DRMemoryNotFoundError
from datarobot.application_utils.persistence import DRMemoryServiceClient
from datarobot.application_utils.persistence import DRMemorySpace
from datarobot.application_utils.persistence import DRSession
from datarobot.core.config import DataRobotAppFrameworkBaseSettings
from httpx_retries import Retry
from httpx_retries import RetryTransport
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.base import CheckpointMetadata
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.base import SerializerProtocol
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry import trace

from datarobot_genai.core.config import resolve_config
from datarobot_genai.langgraph.checkpoint_versions import next_channel_version

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer(__name__)

# Serialized size budgets, under the service's 1,000,000 chars per event and 20,000,000 per batch.
EVENT_CHARS = 500_000
BATCH_CHARS = 2_000_000
BATCH_EVENTS = 200
PAGE_SIZE = 100
# Events after which an incomplete unit is dropped and an applied unit id is forgotten.
REPLAY_WINDOW = 10_000
CACHED_THREADS = 256
UNIT_FORMAT = 1


class MemorySessionsCheckpointConfig(DataRobotAppFrameworkBaseSettings):
    """Memory space and optional session retention; endpoint and token come from the app config."""

    agent_memory_space_id: str | None = None
    checkpoint_session_ttl_seconds: int | None = None
    checkpoint_session_idle_seconds: int | None = None


class CheckpointLogError(RuntimeError):
    """The thread's checkpoint log cannot be used."""


class ThreadStateLostError(CheckpointLogError):
    """A write continues from state the thread's session no longer holds."""


class _CheckpointLog(DRSession):
    __description_prefix__ = "langgraph-checkpoints"
    __lifecycle_strategies__: ClassVar[list[dict[str, Any]]] = []
    thread_key: Annotated[str, DRDeduplicationKey]


class _CheckpointEvent(DREvent, session=_CheckpointLog):  # type: ignore[call-arg]
    __event_type__ = "status"
    unit: str = ""
    part: int = 0
    parts: int = 1


@dataclass
class _Log:
    session: DRSession | None = None
    # Last replayed event (sequence id and body digest) and how many events were read.
    watermark: int | None = None
    digest: str | None = None
    read_count: int = 0
    pending: dict[str, tuple[int, dict[int, str]]] = field(default_factory=dict)
    done: dict[str, int] = field(default_factory=dict)


# Threads already read from the log in the current agent run.
_run_synced: ContextVar[set[str] | None] = ContextVar("checkpoint_run_synced", default=None)


def _b64(typed: tuple[str, bytes]) -> list[str]:
    return [typed[0], base64.b64encode(typed[1]).decode("ascii")]


def _typed(value: Any) -> tuple[str, bytes]:
    if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], str):
        raise ValueError("typed value must be [type, base64 data]")
    return value[0], base64.b64decode(value[1], validate=True)


def _digest(event: _CheckpointEvent) -> str:
    return hashlib.sha256(json.dumps([event.content, event.unit, event.part]).encode()).hexdigest()


def _wire_event(unit: str, part: int, parts: int, content: str) -> dict[str, Any]:
    body = {"content": content, "unit": unit, "part": part, "parts": parts}
    return {"type": "status", "body": body, "emitter": {"type": "agent"}}


def _split_content(content: str, unit: str, budget: int) -> list[str]:
    """Split ``content`` so every serialized event, escapes included, fits ``budget``."""
    room = budget - len(json.dumps(_wire_event(unit, len(content), len(content), "")))
    if room < 64:
        raise ValueError("Event budget is too small to hold an event envelope.")
    chunks: list[str] = []
    start = 0
    while start < len(content):
        size = min(room, len(content) - start)
        while (cost := len(json.dumps(content[start : start + size])) - 2) > room:
            if size == 1:
                raise ValueError("A single character does not fit in an event.")
            # Escaping only grows a chunk; shrink in proportion, keeping at least one character.
            size = max(1, min(size - 1, size * room // cost))
        chunks.append(content[start : start + size])
        start += size
    return chunks


def _unit_batches(unit: str, records: list[Any]) -> list[list[dict[str, Any]]]:
    """Encode records as one unit of events, grouped into batch calls within the service limits."""
    chunks = _split_content(json.dumps({"v": UNIT_FORMAT, "records": records}), unit, EVENT_CHARS)
    batches: list[list[dict[str, Any]]] = [[]]
    size = 0
    for part, chunk in enumerate(chunks):
        chars = len(json.dumps(_wire_event(unit, part, len(chunks), chunk)))
        if batches[-1] and (len(batches[-1]) == BATCH_EVENTS or size + chars > BATCH_CHARS):
            batches.append([])
            size = 0
        event = {"content": chunk, "emitter_type": "agent", "unit": unit, "part": part}
        batches[-1].append({**event, "parts": len(chunks)})
        size += chars
    return batches


def _normalize(config: RunnableConfig) -> RunnableConfig:
    configurable = dict(config.get("configurable") or {})
    if configurable.get("thread_id") in (None, ""):
        raise ValueError("config['configurable']['thread_id'] must be set.")
    configurable["thread_id"] = str(configurable["thread_id"])
    configurable["checkpoint_ns"] = str(configurable.get("checkpoint_ns") or "")
    if configurable.get("checkpoint_id") not in (None, ""):
        configurable["checkpoint_id"] = str(configurable["checkpoint_id"])
    return {**config, "configurable": configurable}


class MemorySessionsCheckpointSaver(InMemorySaver):
    """Async LangGraph checkpointer on DataRobot memory sessions; see the LangGraph HITL docs."""

    def __init__(
        self,
        config: MemorySessionsCheckpointConfig | None = None,
        *,
        client: DRMemoryServiceClient | None = None,
        serde: SerializerProtocol | None = None,
    ) -> None:
        """Create a saver for the configured memory space, optionally on a given client."""
        super().__init__(serde=serde)
        config = config or MemorySessionsCheckpointConfig()
        if not config.agent_memory_space_id:
            raise ValueError("Set AGENT_MEMORY_SPACE_ID to the memory space for checkpoints.")
        self.memory_space_id = config.agent_memory_space_id
        trigger = (
            {"ttl": config.checkpoint_session_ttl_seconds}
            if config.checkpoint_session_ttl_seconds
            else {"idle": config.checkpoint_session_idle_seconds}
            if config.checkpoint_session_idle_seconds
            else None
        )
        strategies = [{"type": "soft_delete", "trigger": trigger}] if trigger else []
        self._log_cls: type[_CheckpointLog] = (
            type("_CheckpointLog", (_CheckpointLog,), {"__lifecycle_strategies__": strategies})
            if strategies
            else _CheckpointLog
        )
        self._user_client = client
        # One client per event loop; an httpx pool is bound to the loop that opened it.
        self._spaces: dict[int, tuple[weakref.ref[asyncio.AbstractEventLoop], DRMemorySpace]] = {}
        self._owned_http: list[httpx.AsyncClient] = []
        self._logs: OrderedDict[str, _Log] = OrderedDict()

    @staticmethod
    @contextmanager
    def run_scope() -> Generator[None]:
        """Within one agent run, the run's only writer, read each thread from the log once."""
        token = _run_synced.set(set())
        try:
            yield
        finally:
            try:
                _run_synced.reset(token)
            except ValueError:
                pass  # Finalized from another context; the scope ends with it.

    async def _space(self) -> DRMemorySpace:
        loop = asyncio.get_running_loop()
        for key, (ref, _) in list(self._spaces.items()):
            owner = ref()
            if owner is None or owner.is_closed():
                del self._spaces[key]
        entry = self._spaces.get(id(loop))
        if entry is not None and entry[0]() is loop:
            return entry[1]
        client = self._user_client
        if client is None:
            app = resolve_config()
            retry = Retry(total=3, backoff_factor=0.5, allowed_methods=["GET", "POST", "DELETE"])
            http = httpx.AsyncClient(timeout=30.0, transport=RetryTransport(retry=retry))
            self._owned_http.append(http)
            client = DRMemoryServiceClient(
                endpoint=app.resolve_datarobot_endpoint(),
                api_token=app.resolve_datarobot_api_token(),
                http_client=http,
            )
        # Fails early with a 404 when the memory space does not exist.
        space = await DRMemorySpace.get(client, self.memory_space_id)
        self._spaces[id(loop)] = (weakref.ref(loop), space)
        return space

    async def aclose(self) -> None:
        """Close the HTTP clients this saver created."""
        owned, self._owned_http = self._owned_http, []
        self._spaces.clear()
        for http in owned:
            try:
                await http.aclose()
            except Exception:
                logger.debug("Could not close a memory sessions client", exc_info=True)

    def _log(self, thread_id: str) -> _Log:
        log = self._logs.get(thread_id)
        if log is None:
            log = self._logs[thread_id] = _Log()
        self._logs.move_to_end(thread_id)
        while len(self._logs) > CACHED_THREADS:
            evicted, _ = self._logs.popitem(last=False)
            InMemorySaver.delete_thread(self, evicted)
        return log

    def _forget(self, thread_id: str, session: DRSession | None = None) -> _Log:
        """Drop the thread's cache so the next read replays its log from the start."""
        self._logs.pop(thread_id, None)
        InMemorySaver.delete_thread(self, thread_id)
        if (synced := _run_synced.get()) is not None:
            synced.discard(thread_id)
        log = self._log(thread_id)
        log.session = session
        return log

    async def _find(self, thread_id: str) -> DRSession | None:
        space = await self._space()
        key = "lgcp:" + hashlib.sha256(thread_id.encode()).hexdigest()
        try:
            # The SDK pages the list and returns only a session whose key matches exactly.
            return await self._log_cls.get(space, thread_key=key)
        except DRMemoryNotFoundError:
            return None

    # Replay.

    def _apply_unit(self, thread_id: str, unit: str, content: str) -> None:
        """Decode a whole unit, then store it in the in-memory saver."""
        try:
            payload = json.loads(content)
            if payload.get("v") != UNIT_FORMAT:
                raise ValueError(f"unsupported format {payload.get('v')!r}")
            changes: list[tuple[str, tuple[Any, ...], Any]] = []
            for kind, ns, *rest in payload["records"]:
                if kind == "blob":
                    channel, version, value = rest
                    changes.append((kind, (thread_id, ns, channel, version), _typed(value)))
                elif kind == "checkpoint":
                    checkpoint_id, cp, meta, parent = rest
                    entry = (_typed(cp), _typed(meta), parent)
                    changes.append((kind, (thread_id, ns, checkpoint_id), entry))
                elif kind == "write" and isinstance(rest[2], int):
                    checkpoint_id, task, idx, channel, value, path = rest
                    write = (task, idx, channel, _typed(value), path)
                    changes.append((kind, (thread_id, ns, checkpoint_id), write))
                else:
                    raise ValueError(f"bad record {kind!r}")
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            msg = f"Checkpoint unit {unit} of thread {thread_id!r} is unreadable: {exc}"
            raise CheckpointLogError(msg) from exc
        for kind, key, value in changes:
            if kind == "blob":
                self.blobs[key] = value
            elif kind == "checkpoint":
                self.storage[thread_id][key[1]][key[2]] = value
            else:
                task, idx, channel, typed, path = value
                writes = self.writes[key]
                # Same rule as InMemorySaver.put_writes: regular writes keep their first value.
                if idx < 0 or (task, idx) not in writes:
                    writes[(task, idx)] = (task, channel, typed, path)

    def _apply_event(self, thread_id: str, log: _Log, event: _CheckpointEvent) -> None:
        horizon = event.sequence_id - REPLAY_WINDOW
        for unit, (first, _) in list(log.pending.items()):
            if first < horizon:
                logger.warning("Dropping incomplete checkpoint unit %s of %r", unit, thread_id)
                del log.pending[unit]
        log.done = {unit: seq for unit, seq in log.done.items() if seq >= horizon}
        if event.unit and event.unit not in log.done:
            parts = log.pending.setdefault(event.unit, (event.sequence_id, {}))[1]
            parts[event.part] = event.content
            if len(parts) == event.parts:
                # Parts stay buffered until the unit applies, so a bad unit fails every read.
                content = "".join(parts[i] for i in range(event.parts))
                self._apply_unit(thread_id, event.unit, content)
                del log.pending[event.unit]
                log.done[event.unit] = event.sequence_id
        log.watermark, log.digest = event.sequence_id, _digest(event)
        log.read_count += 1

    async def _sync(self, thread_id: str) -> None:
        """Replay log events this process has not applied yet."""
        synced = _run_synced.get()
        if synced is not None and thread_id in synced and thread_id in self._logs:
            return
        with _tracer.start_as_current_span("langgraph.checkpoint.sync"):
            await self._sync_log(thread_id)
        if synced is not None:
            synced.add(thread_id)

    async def _sync_log(self, thread_id: str) -> None:
        log = self._log(thread_id)
        if log.session is None:
            log.session = await self._find(thread_id)
            if log.session is None:
                return
        for _ in range(3):
            while True:
                # Re-read the last replayed event to notice deleted events or reused ids.
                offset = max(log.read_count - 1, 0)
                try:
                    events = await _CheckpointEvent.list(
                        log.session, offset=offset, limit=PAGE_SIZE
                    )
                except DRMemoryNotFoundError:
                    # Deleted or expired elsewhere: start over without a session.
                    self._forget(thread_id)
                    return
                page = cast("list[_CheckpointEvent]", events)
                if log.watermark is not None:
                    anchor = [e for e in page if e.sequence_id == log.watermark]
                    if page and not anchor and page[-1].sequence_id < log.watermark:
                        continue  # A concurrent read already moved past this page.
                    if not anchor or _digest(anchor[0]) != log.digest:
                        # Events were deleted or an id was reused: replay from the start.
                        log = self._forget(thread_id, log.session)
                        break
                    page = [e for e in page if e.sequence_id > log.watermark]
                for event in page:
                    self._apply_event(thread_id, log, event)
                if len(events) < PAGE_SIZE:
                    return
        raise CheckpointLogError(f"The checkpoint log of thread {thread_id!r} keeps changing.")

    # Appends.

    async def _append(self, thread_id: str, records: list[Any]) -> None:
        with _tracer.start_as_current_span("langgraph.checkpoint.append"):
            log = self._log(thread_id)
            if log.session is None:
                space = await self._space()
                key = "lgcp:" + hashlib.sha256(thread_id.encode()).hexdigest()
                found = await self._find(thread_id)
                log.session = found or await self._log_cls.post(space, thread_key=key)
            session, unit = log.session, uuid.uuid4().hex
            posted: list[_CheckpointEvent] = []
            for batch in _unit_batches(unit, records):
                try:
                    stored = await _CheckpointEvent.post_batch(session, events=batch)
                    posted += cast("list[_CheckpointEvent]", stored)
                except DRMemoryNotFoundError as exc:
                    self._forget(thread_id)
                    msg = f"The checkpoint session of thread {thread_id!r} expired or was deleted."
                    raise ThreadStateLostError(msg) from exc
            sequences = [e.sequence_id for e in posted]
            # Apply our own unit directly only when it is the next thing in the log.
            if (
                log is self._logs.get(thread_id)
                and log.watermark is not None
                and sequences == list(range(log.watermark + 1, log.watermark + 1 + len(sequences)))
            ):
                for event in posted:
                    self._apply_event(thread_id, log, event)
                return
        # Otherwise replay the tail, which applies our unit in log order.
        synced = _run_synced.get()
        if synced is not None:
            synced.discard(thread_id)
        await self._sync(thread_id)

    # Async API: the in-memory saver computes the records, the log makes them durable.

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        await self._sync(cfg["configurable"]["thread_id"])
        return InMemorySaver.get_tuple(self, cfg)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            raise ValueError("alist needs a thread_id; checkpoints are stored per thread.")
        cfg = _normalize(config)
        # No namespace means every namespace, as in LangGraph's savers.
        if (config.get("configurable") or {}).get("checkpoint_ns") is None:
            del cfg["configurable"]["checkpoint_ns"]
        await self._sync(cfg["configurable"]["thread_id"])
        for item in list(InMemorySaver.list(self, cfg, filter=filter, before=before, limit=limit)):
            yield item

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        await self._sync(cfg["configurable"]["thread_id"])
        return InMemorySaver.get_delta_channel_history(self, config=cfg, channels=channels)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = _normalize(config)
        thread_id, ns = cfg["configurable"]["thread_id"], cfg["configurable"]["checkpoint_ns"]
        if parent := cfg["configurable"].get("checkpoint_id"):
            if parent not in self.storage.get(thread_id, {}).get(ns, {}):
                await self._sync(thread_id)
            if parent not in self.storage.get(thread_id, {}).get(ns, {}):
                raise ThreadStateLostError(
                    f"Thread {thread_id!r} no longer holds checkpoint {parent!r}; its session "
                    "expired or was deleted. Start a new run on the thread."
                )
        # A scratch saver serializes the call; records reach this cache only in log order.
        scratch = InMemorySaver(serde=self.serde)
        result = scratch.put(cfg, checkpoint, metadata, new_versions)
        records: list[Any] = [
            ["blob", key[1], key[2], key[3], _b64(value)] for key, value in scratch.blobs.items()
        ]
        cp_id, (cp, meta, parent_id) = next(iter(scratch.storage[thread_id][ns].items()))
        records.append(["checkpoint", ns, cp_id, _b64(cp), _b64(meta), parent_id])
        await self._append(thread_id, records)
        return result

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = _normalize(config)
        scratch = InMemorySaver(serde=self.serde)
        scratch.put_writes(cfg, writes, task_id, task_path)
        records = [
            ["write", key[1], key[2], task, idx, channel, _b64(value), path]
            for key, stored in scratch.writes.items()
            for (task, idx), (_, channel, value, path) in stored.items()
        ]
        # LangGraph may store writes before their checkpoint's put lands, so no parent check.
        if records:
            await self._append(cfg["configurable"]["thread_id"], records)

    async def adelete_thread(self, thread_id: str) -> None:
        session = await self._find(str(thread_id))
        if session is not None:
            try:
                await session.delete()
            except DRMemoryNotFoundError:
                pass
        self._forget(str(thread_id))
        self._logs.pop(str(thread_id), None)

    def get_next_version(self, current: str | int | float | None, channel: None) -> str:  # type: ignore[override]
        return next_channel_version(current)

    def _async_only(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(
            "MemorySessionsCheckpointSaver is async only; use aget_tuple, alist, aput, "
            "aput_writes and adelete_thread (for example graph.ainvoke)."
        )

    get_tuple = _async_only  # type: ignore[assignment]
    list = _async_only  # type: ignore[assignment]
    put = _async_only  # type: ignore[assignment]
    put_writes = _async_only  # type: ignore[assignment]
    delete_thread = _async_only  # type: ignore[assignment]
