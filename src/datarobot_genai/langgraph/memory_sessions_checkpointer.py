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
"""Async LangGraph checkpointer that keeps each thread as an event log in a memory session.

Every ``aput``/``aput_writes`` call appends one unit (a JSON list of records) as ``status``
events. Readers replay the log in sequence order into a per-thread ``InMemorySaver`` and apply
a unit only once all of its events are present.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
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
from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.base import ChannelVersions
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.base import CheckpointMetadata
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.base import SerializerProtocol
from langgraph.checkpoint.base import get_checkpoint_metadata
from langgraph.checkpoint.memory import InMemorySaver

from datarobot_genai.core.config import resolve_config
from datarobot_genai.langgraph.checkpoint_versions import next_channel_version

logger = logging.getLogger(__name__)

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
    """A write continues from state the thread's session no longer holds (expired or deleted)."""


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
class _Pending:
    first_sequence: int
    parts: dict[int, str] = field(default_factory=dict)


@dataclass
class _Thread:
    serde: SerializerProtocol
    session: DRSession | None = None
    # Last replayed event (sequence id and body digest) and how many events were read.
    watermark: int | None = None
    digest: str | None = None
    read_count: int = 0
    pending: dict[str, _Pending] = field(default_factory=dict)
    done: dict[str, int] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    cache: InMemorySaver = field(init=False)

    def __post_init__(self) -> None:
        self.cache = InMemorySaver(serde=self.serde)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _typed(value: Any) -> tuple[str, bytes]:
    if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], str):
        raise ValueError("typed value must be [type, base64 data]")
    return value[0], base64.b64decode(value[1], validate=True)


def _thread_key(thread_id: str) -> str:
    return "lgcp:" + hashlib.sha256(thread_id.encode()).hexdigest()


def _digest(event: _CheckpointEvent) -> str:
    raw = json.dumps([event.content, event.unit, event.part, event.parts])
    return hashlib.sha256(raw.encode()).hexdigest()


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


def _unit_batches(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Encode records as one unit of events, grouped into batch calls within the service limits."""
    unit = uuid.uuid4().hex
    content = json.dumps({"v": UNIT_FORMAT, "records": records}, separators=(",", ":"))
    chunks = _split_content(content, unit, EVENT_CHARS)
    batches: list[list[dict[str, Any]]] = [[]]
    size = 0
    for part, chunk in enumerate(chunks):
        chars = len(json.dumps(_wire_event(unit, part, len(chunks), chunk)))
        if batches[-1] and (len(batches[-1]) == BATCH_EVENTS or size + chars > BATCH_CHARS):
            batches.append([])
            size = 0
        batches[-1].append(
            {
                "content": chunk,
                "emitter_type": "agent",
                "unit": unit,
                "part": part,
                "parts": len(chunks),
            }
        )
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


class MemorySessionsCheckpointSaver(BaseCheckpointSaver[str]):
    """Async LangGraph checkpointer on DataRobot memory sessions; see the LangGraph HITL docs."""

    def __init__(
        self,
        config: MemorySessionsCheckpointConfig | None = None,
        *,
        client: DRMemoryServiceClient | None = None,
        serde: SerializerProtocol | None = None,
    ) -> None:
        """Create a saver for the configured memory space.

        :param config: memory space and retention; read from the environment when omitted.
        :param client: memory service client to use instead of one built from the app config.
        :param serde: optional serializer; defaults to LangGraph's.
        """
        super().__init__(serde=serde)
        config = config or MemorySessionsCheckpointConfig()
        if not config.agent_memory_space_id:
            raise ValueError("Set AGENT_MEMORY_SPACE_ID to the memory space for checkpoints.")
        self.memory_space_id = config.agent_memory_space_id
        strategies = []
        if config.checkpoint_session_ttl_seconds:
            strategies = [
                {"type": "soft_delete", "trigger": {"ttl": config.checkpoint_session_ttl_seconds}}
            ]
        elif config.checkpoint_session_idle_seconds:
            strategies = [
                {"type": "soft_delete", "trigger": {"idle": config.checkpoint_session_idle_seconds}}
            ]
        self._log_cls: type[_CheckpointLog] = (
            type("_CheckpointLog", (_CheckpointLog,), {"__lifecycle_strategies__": strategies})
            if strategies
            else _CheckpointLog
        )
        self._user_client = client
        # Owned clients per event loop; an httpx pool is bound to the loop that opened it.
        self._conns: dict[int, tuple[weakref.ref[asyncio.AbstractEventLoop], DRMemorySpace]] = {}
        self._owned_http: list[httpx.AsyncClient] = []
        self._lock = threading.Lock()
        self._threads: OrderedDict[str, _Thread] = OrderedDict()

    # Connection.

    def _new_client(self) -> DRMemoryServiceClient:
        app_config = resolve_config()
        retry = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST", "DELETE"],
        )
        http = httpx.AsyncClient(timeout=30.0, transport=RetryTransport(retry=retry))
        with self._lock:
            self._owned_http.append(http)
        return DRMemoryServiceClient(
            endpoint=app_config.resolve_datarobot_endpoint(),
            api_token=app_config.resolve_datarobot_api_token(),
            http_client=http,
        )

    async def _space(self) -> DRMemorySpace:
        loop = asyncio.get_running_loop()
        with self._lock:
            for key, (ref, _) in list(self._conns.items()):
                owner = ref()
                if owner is None or owner.is_closed():
                    del self._conns[key]
            entry = self._conns.get(id(loop))
            if entry is not None and entry[0]() is loop:
                return entry[1]
        client = self._user_client or self._new_client()
        # Fails early with a 404 when the memory space does not exist.
        space = await DRMemorySpace.get(client, self.memory_space_id)
        with self._lock:
            self._conns[id(loop)] = (weakref.ref(loop), space)
        return space

    async def aclose(self) -> None:
        """Close the HTTP clients this saver created."""
        with self._lock:
            owned, self._owned_http = self._owned_http, []
            self._conns.clear()
        for http in owned:
            try:
                await http.aclose()
            except Exception:
                # A client opened on a loop that has since closed may not shut down cleanly.
                logger.debug("Could not close a memory sessions client", exc_info=True)

    # Per-thread state.

    def _state(self, thread_id: str, *, reset: bool = False) -> _Thread:
        with self._lock:
            state = self._threads.get(thread_id)
            if state is None or reset:
                session = state.session if state is not None else None
                state = self._threads[thread_id] = _Thread(serde=self.serde, session=session)
            self._threads.move_to_end(thread_id)
            while len(self._threads) > CACHED_THREADS:
                self._threads.popitem(last=False)
            return state

    def _forget(self, thread_id: str) -> None:
        with self._lock:
            self._threads.pop(thread_id, None)

    async def _find(self, thread_id: str) -> DRSession | None:
        space = await self._space()
        try:
            # The SDK pages the list and returns only a session whose key matches exactly.
            return await self._log_cls.get(space, thread_key=_thread_key(thread_id))
        except DRMemoryNotFoundError:
            return None

    # Records and units.

    def _checkpoint_records(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> list[dict[str, Any]]:
        ns = config["configurable"]["checkpoint_ns"]
        c = checkpoint.copy()
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]
        records = []
        for channel, version in new_versions.items():
            typed = self.serde.dumps_typed(values[channel]) if channel in values else ("empty", b"")
            records.append(
                {
                    "k": "blob",
                    "ns": ns,
                    "ch": channel,
                    "ver": version,
                    "val": [typed[0], _b64(typed[1])],
                }
            )
        cp = self.serde.dumps_typed(c)
        meta = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        records.append(
            {
                "k": "checkpoint",
                "ns": ns,
                "id": str(checkpoint["id"]),
                "cp": [cp[0], _b64(cp[1])],
                "meta": [meta[0], _b64(meta[1])],
                "parent": config["configurable"].get("checkpoint_id"),
            }
        )
        return records

    def _write_records(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> list[dict[str, Any]]:
        configurable = config["configurable"]
        by_idx: dict[int, dict[str, Any]] = {}
        for position, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, position)
            # Regular writes keep their first value; special channels keep the last.
            if idx >= 0 and idx in by_idx:
                continue
            typed = self.serde.dumps_typed(value)
            by_idx[idx] = {
                "k": "write",
                "ns": configurable["checkpoint_ns"],
                "cid": configurable["checkpoint_id"],
                "task": task_id,
                "idx": idx,
                "ch": channel,
                "val": [typed[0], _b64(typed[1])],
                "path": task_path,
            }
        return list(by_idx.values())

    @staticmethod
    def _decode(thread_id: str, unit: str, content: str) -> list[tuple[Any, ...]]:
        """Decode a whole unit before any of it is applied."""
        try:
            payload = json.loads(content)
            if payload.get("v") != UNIT_FORMAT:
                raise ValueError(f"unsupported format {payload.get('v')!r}")
            changes: list[tuple[Any, ...]] = []
            for r in payload["records"]:
                if r["k"] == "blob":
                    changes.append(
                        ("blob", (thread_id, r["ns"], r["ch"], r["ver"]), _typed(r["val"]))
                    )
                elif r["k"] == "checkpoint":
                    entry = (_typed(r["cp"]), _typed(r["meta"]), r["parent"])
                    changes.append(("checkpoint", (thread_id, r["ns"], str(r["id"])), entry))
                elif r["k"] == "write" and isinstance(r["idx"], int):
                    value = (r["task"], r["ch"], _typed(r["val"]), r["path"])
                    changes.append(
                        ("write", (thread_id, r["ns"], r["cid"]), (r["task"], r["idx"]), value)
                    )
                else:
                    raise ValueError(f"bad record {r.get('k')!r}")
            return changes
        except (KeyError, TypeError, ValueError, AttributeError, binascii.Error) as exc:
            raise CheckpointLogError(
                f"Checkpoint unit {unit} of thread {thread_id!r} is unreadable: {exc}"
            ) from exc

    @staticmethod
    def _apply(cache: InMemorySaver, changes: list[tuple[Any, ...]]) -> None:
        for kind, key, *rest in changes:
            if kind == "blob":
                cache.blobs[key] = rest[0]
            elif kind == "checkpoint":
                cache.storage[key[0]][key[1]][key[2]] = rest[0]
            else:
                inner, value = rest
                writes = cache.writes[key]
                if inner[1] < 0 or inner not in writes:
                    writes[inner] = value

    def _apply_event(self, thread_id: str, state: _Thread, event: _CheckpointEvent) -> None:
        sequence = event.sequence_id
        horizon = sequence - REPLAY_WINDOW
        for unit, pending in list(state.pending.items()):
            if pending.first_sequence < horizon:
                logger.warning(
                    "Dropping incomplete checkpoint unit %s of thread %r", unit, thread_id
                )
                del state.pending[unit]
        state.done = {u: s for u, s in state.done.items() if s >= horizon}
        if not event.unit or event.unit in state.done:
            return
        pending = state.pending.setdefault(event.unit, _Pending(first_sequence=sequence))
        pending.parts[event.part] = event.content
        if len(pending.parts) < event.parts:
            return
        content = "".join(pending.parts.get(i, "") for i in range(event.parts))
        # Parts stay buffered until the unit applies, so an unreadable unit fails every read.
        self._apply(state.cache, self._decode(thread_id, event.unit, content))
        del state.pending[event.unit]
        state.done[event.unit] = sequence

    def _apply_page(self, thread_id: str, state: _Thread, events: list[_CheckpointEvent]) -> bool:
        """Apply a page that starts at the last replayed event; False if the log changed."""
        with state.lock:
            if state.read_count:
                first = events[0] if events else None
                if (
                    first is None
                    or first.sequence_id != state.watermark
                    or _digest(first) != state.digest
                ):
                    return False
                events = events[1:]
            for event in events:
                if state.watermark is not None and event.sequence_id <= state.watermark:
                    return False
                self._apply_event(thread_id, state, event)
                state.watermark, state.digest = event.sequence_id, _digest(event)
                state.read_count += 1
            return True

    async def _sync(self, thread_id: str, *, retry_missing: bool = True) -> _Thread:
        state = self._state(thread_id)
        if state.session is None:
            state.session = await self._find(thread_id)
            if state.session is None:
                return state
        for _ in range(3):
            while True:
                # Re-read the last replayed event to detect deleted events or reused ids.
                offset = max(state.read_count - 1, 0)
                try:
                    events = cast(
                        "list[_CheckpointEvent]",
                        await _CheckpointEvent.list(state.session, offset=offset, limit=PAGE_SIZE),
                    )
                except DRMemoryNotFoundError:
                    self._forget(thread_id)
                    if retry_missing:
                        return await self._sync(thread_id, retry_missing=False)
                    return self._state(thread_id)
                if not self._apply_page(thread_id, state, events):
                    logger.info("Checkpoint log of thread %r changed; replaying it", thread_id)
                    state = self._state(thread_id, reset=True)
                    break
                if len(events) < PAGE_SIZE:
                    return state
        raise CheckpointLogError(f"The checkpoint log of thread {thread_id!r} keeps changing.")

    async def _append(
        self, thread_id: str, records: list[dict[str, Any]], parent: tuple[str, str] | None
    ) -> None:
        state = self._state(thread_id)
        if parent is not None and parent[1] not in state.cache.storage.get(thread_id, {}).get(
            parent[0], {}
        ):
            state = await self._sync(thread_id)
            if parent[1] not in state.cache.storage.get(thread_id, {}).get(parent[0], {}):
                raise ThreadStateLostError(
                    f"Thread {thread_id!r} no longer holds checkpoint {parent[1]!r}; "
                    "its session expired or was deleted. Start a new run on the thread."
                )
        if state.session is None:
            state.session = await self._find(thread_id) or await self._log_cls.post(
                await self._space(), thread_key=_thread_key(thread_id)
            )
        session = state.session
        posted: list[_CheckpointEvent] = []
        for batch in _unit_batches(records):
            try:
                posted += cast(
                    "list[_CheckpointEvent]",
                    await _CheckpointEvent.post_batch(session, events=batch),
                )
            except DRMemoryNotFoundError as exc:
                self._forget(thread_id)
                msg = f"The checkpoint session of thread {thread_id!r} expired or was deleted."
                raise ThreadStateLostError(msg) from exc
        with state.lock:
            sequences = [e.sequence_id for e in posted]
            # Apply our own unit directly only when it is the next thing in the log.
            if (
                state.session is session
                and state.watermark is not None
                and sequences
                == list(range(state.watermark + 1, state.watermark + 1 + len(sequences)))
            ):
                for event in posted:
                    self._apply_event(thread_id, state, event)
                state.watermark, state.digest = sequences[-1], _digest(posted[-1])
                state.read_count += len(sequences)
                return
        await self._sync(thread_id)

    # BaseCheckpointSaver API (async only).

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        state = await self._sync(cfg["configurable"]["thread_id"])
        with state.lock:
            return state.cache.get_tuple(cfg)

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
        before_id = ((before or {}).get("configurable") or {}).get("checkpoint_id")
        before_cfg: RunnableConfig | None = (
            {"configurable": {"checkpoint_id": str(before_id)}} if before_id else None
        )
        state = await self._sync(cfg["configurable"]["thread_id"])
        with state.lock:
            items = list(state.cache.list(cfg, filter=filter, before=before_cfg, limit=limit))
        for item in items:
            yield item

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        state = await self._sync(cfg["configurable"]["thread_id"])
        with state.lock:
            return state.cache.get_delta_channel_history(config=cfg, channels=channels)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = _normalize(config)
        conf = cfg["configurable"]
        parent = (
            (conf["checkpoint_ns"], conf["checkpoint_id"]) if conf.get("checkpoint_id") else None
        )
        records = self._checkpoint_records(cfg, checkpoint, metadata, new_versions)
        await self._append(conf["thread_id"], records, parent)
        return {
            "configurable": {
                "thread_id": conf["thread_id"],
                "checkpoint_ns": conf["checkpoint_ns"],
                "checkpoint_id": str(checkpoint["id"]),
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = _normalize(config)
        records = self._write_records(cfg, writes, task_id, task_path)
        if records:
            # LangGraph may store writes before their checkpoint's put lands, so no parent check.
            await self._append(cfg["configurable"]["thread_id"], records, None)

    async def adelete_thread(self, thread_id: str) -> None:
        session = await self._find(str(thread_id))
        if session is not None:
            try:
                await session.delete()
            except DRMemoryNotFoundError:
                pass
        self._forget(str(thread_id))

    def get_next_version(self, current: str | int | float | None, channel: None) -> str:
        return next_channel_version(current)

    def _async_only(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(
            "MemorySessionsCheckpointSaver is async only; use aget_tuple, alist, aput, "
            "aput_writes and adelete_thread (for example graph.ainvoke)."
        )

    get_tuple = _async_only  # type: ignore[assignment]
    put = _async_only  # type: ignore[assignment]
    put_writes = _async_only  # type: ignore[assignment]
    delete_thread = _async_only  # type: ignore[assignment]

    def list(self, *args: Any, **kwargs: Any) -> Iterator[CheckpointTuple]:
        self._async_only()
