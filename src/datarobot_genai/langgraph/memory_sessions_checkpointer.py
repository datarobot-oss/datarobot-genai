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
"""LangGraph checkpoints stored as an event log in DataRobot memory sessions.

Each LangGraph thread gets one memory session in a memory space. Every ``put`` and
``put_writes`` call appends one *unit* to that session: a JSON list of records (channel
blobs, the checkpoint, pending writes) split into ``status`` events that share a unit id.
A reader replays the log into an in-process :class:`~langgraph.checkpoint.memory.InMemorySaver`
and answers from it, so LangGraph's own logic serves ``get_tuple``, ``list`` and delta channel
history. Only complete units are applied; a unit whose events did not all arrive (a failed or
interrupted append) is never seen by readers.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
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
from typing import Any
from urllib.parse import quote

import httpx
from httpx_retries import Retry
from httpx_retries import RetryTransport
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.base import ChannelProtocol
from langgraph.checkpoint.base import ChannelVersions
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.base import CheckpointMetadata
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.base import SerializerProtocol
from langgraph.checkpoint.base import get_checkpoint_metadata
from langgraph.checkpoint.memory import InMemorySaver

from datarobot_genai.langgraph.checkpoint_versions import next_channel_version

logger = logging.getLogger(__name__)

ENDPOINT_ENV = "DATAROBOT_ENDPOINT"
API_TOKEN_ENV = "DATAROBOT_API_TOKEN"
MEMORY_SPACE_ID_ENV = "AGENT_MEMORY_SPACE_ID"

# Gateway mount of the Memory Service under the DataRobot API endpoint.
DEFAULT_BASE_PATH = "memory"
# Sessions API limits: page size, events per batch, chars per status event, chars per batch.
PAGE_SIZE = 100
MAX_BATCH_EVENTS = 200
MAX_EVENT_CHARS = 1_000_000
MAX_BATCH_CHARS = 20_000_000
DEFAULT_EVENT_CHARS = 500_000
DEFAULT_BATCH_CHARS = 2_000_000
# Same sentinel participant the DataRobot SDK uses for sessions no user owns.
SYSTEM_PARTICIPANT = "000000000000000000000000"
SESSION_DESCRIPTION = "langgraph-checkpoints"
DEDUP_KEY_PREFIX = "lgcp:"
RECORD_FORMAT = 1
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.ProxyError,
)
_MAX_BACKOFF_SECONDS = 30.0
_MAX_ERROR_DETAIL_CHARS = 500


class MemorySessionsCheckpointError(RuntimeError):
    """A memory sessions request made by the checkpoint saver failed.

    ``status_code`` is the HTTP status of the last response, or ``None`` when no response
    arrived (timeout or connection error after all retries).
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, detail: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    # Statuses returned to the caller instead of raising.
    allow: frozenset[int] = frozenset()


@dataclass
class _ThreadState:
    session_id: str | None = None
    # Next log position to replay; events before it are in the cache already.
    applied: int = 0
    # Parts of units seen but not complete yet: unit id to {part: content}.
    parts: dict[str, dict[int, str]] = field(default_factory=dict)
    done: set[str] = field(default_factory=set)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _typed(value: Sequence[str]) -> tuple[str, bytes]:
    return value[0], base64.b64decode(value[1])


def _dedup_key(thread_id: str) -> str:
    return DEDUP_KEY_PREFIX + hashlib.sha256(thread_id.encode("utf-8")).hexdigest()


def _normalize(config: RunnableConfig) -> RunnableConfig:
    configurable = dict(config.get("configurable") or {})
    thread_id = configurable.get("thread_id")
    if thread_id is None or str(thread_id) == "":
        raise ValueError("config['configurable']['thread_id'] must be set and non-empty.")
    configurable["thread_id"] = str(thread_id)
    configurable["checkpoint_ns"] = str(configurable.get("checkpoint_ns") or "")
    if configurable.get("checkpoint_id") not in (None, ""):
        configurable["checkpoint_id"] = str(configurable["checkpoint_id"])
    return {**config, "configurable": configurable}


def _before_config(before: RunnableConfig | None) -> RunnableConfig | None:
    checkpoint_id = (before or {}).get("configurable", {}).get("checkpoint_id")
    if checkpoint_id in (None, ""):
        return None
    return {"configurable": {"checkpoint_id": str(checkpoint_id)}}


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:_MAX_ERROR_DETAIL_CHARS]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:_MAX_ERROR_DETAIL_CHARS]
    return str(body)[:_MAX_ERROR_DETAIL_CHARS]


def _chunk(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


class MemorySessionsCheckpointSaver(BaseCheckpointSaver[str]):
    """Persist LangGraph checkpoints in DataRobot memory sessions.

    Drop-in replacement for ``InMemorySaver`` that survives restarts and is shared by every
    replica of an agent::

        checkpointer = MemorySessionsCheckpointSaver.from_env()  # was: InMemorySaver()

    It uses the existing memory sessions API, so no extra service is needed.

    **Environment** (read by :meth:`from_env`; explicit arguments win):

    - ``DATAROBOT_ENDPOINT``: DataRobot API endpoint, for example
      ``https://app.datarobot.com/api/v2``. Sessions are reached at
      ``{DATAROBOT_ENDPOINT}/memory``, the same mount the DataRobot SDK's memory client uses.
    - ``DATAROBOT_API_TOKEN``: API token; the memory space's access checks apply to it.
    - ``AGENT_MEMORY_SPACE_ID``: ID of an existing memory space, the same variable agent
      memory uses. The saver does not create memory spaces.

    **Storage model**

    - One session per LangGraph thread, found by a deduplication key derived from the
      ``thread_id`` (all checkpoint namespaces of the thread share it). Replicas that create
      it at the same time end up with the same session.
    - Each ``put`` or ``put_writes`` call appends one unit of records. Channel values are stored
      once per channel version, as in LangGraph's in-memory saver, so unchanged state is not
      written again with every checkpoint.
    - A unit is split into ``status`` events of at most ``max_event_chars`` characters and
      appended with as few batch calls as possible; a batch is atomic on the service. A unit
      larger than ``max_batch_chars`` (or 200 events) needs several batches. Readers apply a
      unit only when all of its events are present, so a unit cut short by a failure is
      ignored and the call raises.
    - Reads replay new log events into an in-process cache, then answer from it. Each read
      costs one request when nothing changed. ``cached_threads`` bounds how many threads the
      cache keeps; an evicted thread is replayed from the log on its next read.
    - ``list`` needs a ``thread_id``, because the log is per thread.
    - ``thread_id``, ``checkpoint_ns`` and ``checkpoint_id`` may be ints or UUIDs; they are
      converted with ``str()``.
    - Sessions get ``session_ttl_seconds`` as a soft-delete lifecycle strategy when it is set;
      otherwise the service applies its default session retention.

    **Errors and retries**

    Clients the saver creates retry timeouts, connection errors, HTTP 429 and HTTP 5xx with
    exponential backoff, honouring ``Retry-After``. A retried append can store a unit twice;
    readers apply each unit once. Clients passed in with ``client=`` or ``async_client=`` are
    used as they are and retry only if their own transport does. Other failures raise
    :class:`MemorySessionsCheckpointError`. ``get_tuple`` returns ``None`` only when the thread
    has no such checkpoint; a missing memory space raises.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        api_token: str,
        memory_space_id: str,
        base_path: str = DEFAULT_BASE_PATH,
        serde: SerializerProtocol | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        session_ttl_seconds: int | None = None,
        max_event_chars: int = DEFAULT_EVENT_CHARS,
        max_batch_chars: int = DEFAULT_BATCH_CHARS,
        cached_threads: int = 256,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the saver.

        :param endpoint: DataRobot API endpoint, for example ``https://app.datarobot.com/api/v2``.
        :param api_token: DataRobot API token.
        :param memory_space_id: existing memory space that holds the sessions.
        :param base_path: Memory Service mount under ``endpoint``; defaults to ``memory``.
        :param serde: optional serializer; defaults to LangGraph's.
        :param timeout: per-request timeout in seconds for clients the saver creates.
        :param max_retries: retries after the first attempt, for clients the saver creates.
        :param backoff_factor: base backoff in seconds; retry n waits between
            ``backoff_factor * 2**(n-1)`` and ``backoff_factor * 2**n``.
        :param session_ttl_seconds: soft-delete sessions this long after creation; ``None``
            leaves the service's default retention.
        :param max_event_chars: characters per event, at most 1,000,000 (the service limit).
        :param max_batch_chars: characters per batch call, at most 20,000,000 (the service
            limit) and at least ``max_event_chars``.
        :param cached_threads: threads kept in the in-process cache.
        :param client: optional ``httpx.Client`` for sync calls; the caller owns it and its
            retry behaviour.
        :param async_client: optional ``httpx.AsyncClient`` for async calls; the caller owns it
            and its retry behaviour.
        :param transport: base transport for the sync client the saver creates; the saver wraps
            it with retries. Cannot be combined with ``client``.
        :param async_transport: base transport for the async clients the saver creates; the saver
            wraps it with retries. Cannot be combined with ``async_client``.
        :raises ValueError: if a required value is missing or an argument is invalid.
        """
        if not endpoint:
            raise ValueError("endpoint must be set (see DATAROBOT_ENDPOINT).")
        if not api_token:
            raise ValueError("api_token must be set (see DATAROBOT_API_TOKEN).")
        if not memory_space_id:
            raise ValueError("memory_space_id must be set (see AGENT_MEMORY_SPACE_ID).")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if not 0 < max_event_chars <= MAX_EVENT_CHARS:
            raise ValueError(f"max_event_chars must be between 1 and {MAX_EVENT_CHARS}.")
        if not max_event_chars <= max_batch_chars <= MAX_BATCH_CHARS:
            raise ValueError(
                f"max_batch_chars must be between max_event_chars and {MAX_BATCH_CHARS}."
            )
        if cached_threads < 1:
            raise ValueError("cached_threads must be >= 1.")
        if session_ttl_seconds is not None and session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be > 0.")
        if client is not None and transport is not None:
            raise ValueError("Pass either client or transport, not both.")
        if async_client is not None and async_transport is not None:
            raise ValueError("Pass either async_client or async_transport, not both.")
        super().__init__(serde=serde)
        self.base_url = f"{endpoint.rstrip('/')}/{base_path.strip('/')}"
        self.memory_space_id = memory_space_id
        self._space_path = quote(memory_space_id, safe="")
        self._headers = {"Authorization": f"Bearer {api_token}", "Accept": "application/json"}
        self._timeout = timeout
        self._retry = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            backoff_jitter=0.5,
            max_backoff_wait=_MAX_BACKOFF_SECONDS,
            respect_retry_after_header=True,
            status_forcelist=sorted(RETRY_STATUSES),
            allowed_methods=["GET", "POST", "DELETE"],
            retry_on_exceptions=RETRY_EXCEPTIONS,
        )
        self._session_ttl_seconds = session_ttl_seconds
        self._max_event_chars = max_event_chars
        self._max_batch_chars = max_batch_chars
        self._cached_threads = cached_threads
        self._transport = transport
        self._async_transport = async_transport
        self._client = client
        self._owns_client = client is None
        self._user_async_client = async_client
        # Owned async clients by loop id; an httpx.AsyncClient pool is bound to its loop.
        self._async_clients: dict[
            int, tuple[weakref.ref[asyncio.AbstractEventLoop], httpx.AsyncClient]
        ] = {}
        self._stale_async_clients: list[httpx.AsyncClient] = []
        self._lock = threading.RLock()
        self._threads: OrderedDict[str, _ThreadState] = OrderedDict()
        self._cache = InMemorySaver(serde=self.serde)

    @classmethod
    def from_env(
        cls,
        *,
        endpoint: str | None = None,
        api_token: str | None = None,
        memory_space_id: str | None = None,
        **kwargs: Any,
    ) -> MemorySessionsCheckpointSaver:
        """Build a saver from ``DATAROBOT_ENDPOINT``, ``DATAROBOT_API_TOKEN`` and
        ``AGENT_MEMORY_SPACE_ID``.

        Explicit arguments take precedence over the environment. Other keyword arguments are
        passed to the constructor.

        :raises ValueError: if a required value is missing from both arguments and environment.
        """
        resolved_endpoint = endpoint or os.environ.get(ENDPOINT_ENV, "").strip()
        resolved_token = api_token or os.environ.get(API_TOKEN_ENV, "").strip()
        resolved_space = memory_space_id or os.environ.get(MEMORY_SPACE_ID_ENV, "").strip()
        missing = [
            name
            for name, value in (
                (ENDPOINT_ENV, resolved_endpoint),
                (API_TOKEN_ENV, resolved_token),
                (MEMORY_SPACE_ID_ENV, resolved_space),
            )
            if not value
        ]
        if missing:
            msg = f"MemorySessionsCheckpointSaver.from_env: set {', '.join(missing)}."
            raise ValueError(msg)
        return cls(
            endpoint=resolved_endpoint,
            api_token=resolved_token,
            memory_space_id=resolved_space,
            **kwargs,
        )

    # Requests, shared by the sync and async paths.

    def _sessions_path(self) -> str:
        return f"{self._space_path}/sessions/"

    def _find_request(self, thread_id: str) -> _Request:
        params = {"deduplicationKey": _dedup_key(thread_id), "limit": "1"}
        return _Request("GET", self._sessions_path(), params=params)

    def _create_request(self, thread_id: str) -> _Request:
        strategies: list[dict[str, Any]] = []
        if self._session_ttl_seconds is not None:
            strategies.append(
                {"type": "soft_delete", "trigger": {"ttl": self._session_ttl_seconds}}
            )
        body = {
            "participants": [SYSTEM_PARTICIPANT],
            "lifecycleStrategies": strategies,
            "deduplicationKey": _dedup_key(thread_id),
            "description": SESSION_DESCRIPTION,
        }
        return _Request("POST", self._sessions_path(), body=body, allow=frozenset({409}))

    def _events_request(self, session_id: str, offset: int) -> _Request:
        return _Request(
            "GET",
            f"{self._sessions_path()}{quote(session_id, safe='')}/events/",
            params={"offset": str(offset), "limit": str(PAGE_SIZE)},
            allow=frozenset({404}),
        )

    def _batch_request(self, session_id: str, events: list[dict[str, Any]]) -> _Request:
        return _Request(
            "POST",
            f"{self._sessions_path()}{quote(session_id, safe='')}/events/batch/",
            body={"events": events},
        )

    def _delete_request(self, session_id: str) -> _Request:
        return _Request(
            "DELETE",
            f"{self._sessions_path()}{quote(session_id, safe='')}/",
            allow=frozenset({404}),
        )

    # Record encoding.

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
        records: list[dict[str, Any]] = []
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
        c_typed = self.serde.dumps_typed(c)
        m_typed = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        records.append(
            {
                "k": "checkpoint",
                "ns": ns,
                "id": str(checkpoint["id"]),
                "cp": [c_typed[0], _b64(c_typed[1])],
                "meta": [m_typed[0], _b64(m_typed[1])],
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
        ns = config["configurable"]["checkpoint_ns"]
        checkpoint_id = config["configurable"]["checkpoint_id"]
        by_idx: dict[int, dict[str, Any]] = {}
        for position, (channel, value) in enumerate(writes):
            idx = WRITES_IDX_MAP.get(channel, position)
            # Regular writes keep their first value; special channels keep the last.
            if idx >= 0 and idx in by_idx:
                continue
            typed = self.serde.dumps_typed(value)
            by_idx[idx] = {
                "k": "write",
                "ns": ns,
                "cid": checkpoint_id,
                "task": task_id,
                "idx": idx,
                "ch": channel,
                "val": [typed[0], _b64(typed[1])],
                "path": task_path,
            }
        return list(by_idx.values())

    def _unit_batches(
        self, records: list[dict[str, Any]]
    ) -> tuple[str, list[list[dict[str, Any]]]]:
        unit = uuid.uuid4().hex
        content = json.dumps({"v": RECORD_FORMAT, "records": records}, separators=(",", ":"))
        chunks = _chunk(content, self._max_event_chars)
        events: list[dict[str, Any]] = [
            {
                "type": "status",
                "emitter": {"type": "agent"},
                "body": {"content": chunk, "unit": unit, "part": i, "parts": len(chunks)},
            }
            for i, chunk in enumerate(chunks)
        ]
        batches: list[list[dict[str, Any]]] = []
        batch: list[dict[str, Any]] = []
        size = 0
        for event in events:
            chars = len(event["body"]["content"])
            if batch and (len(batch) == MAX_BATCH_EVENTS or size + chars > self._max_batch_chars):
                batches.append(batch)
                batch, size = [], 0
            batch.append(event)
            size += chars
        batches.append(batch)
        return unit, batches

    # Cache bookkeeping; callers hold self._lock.

    def _state(self, thread_id: str) -> _ThreadState:
        state = self._threads.get(thread_id)
        if state is None:
            state = self._threads[thread_id] = _ThreadState()
        self._threads.move_to_end(thread_id)
        while len(self._threads) > self._cached_threads:
            evicted, _ = self._threads.popitem(last=False)
            self._cache.delete_thread(evicted)
        return state

    def _forget(self, thread_id: str) -> None:
        with self._lock:
            self._threads.pop(thread_id, None)
            self._cache.delete_thread(thread_id)

    def _apply_records(self, thread_id: str, records: list[dict[str, Any]]) -> None:
        for r in records:
            if r["k"] == "blob":
                self._cache.blobs[(thread_id, r["ns"], r["ch"], r["ver"])] = _typed(r["val"])
            elif r["k"] == "checkpoint":
                self._cache.storage[thread_id][r["ns"]][r["id"]] = (
                    _typed(r["cp"]),
                    _typed(r["meta"]),
                    r["parent"],
                )
            elif r["k"] == "write":
                writes = self._cache.writes[(thread_id, r["ns"], r["cid"])]
                key = (r["task"], r["idx"])
                if r["idx"] >= 0 and key in writes:
                    continue
                writes[key] = (r["task"], r["ch"], _typed(r["val"]), r["path"])

    def _apply_event(self, thread_id: str, state: _ThreadState, event: dict[str, Any]) -> None:
        body = event.get("body") or {}
        unit, part, parts = body.get("unit"), body.get("part"), body.get("parts")
        if not isinstance(unit, str) or not isinstance(part, int) or not isinstance(parts, int):
            logger.debug("Skipping an event the checkpoint saver did not write")
            return
        if unit in state.done:
            return
        pending = state.parts.setdefault(unit, {})
        pending[part] = body.get("content", "")
        if len(pending) < parts:
            return
        del state.parts[unit]
        content = "".join(pending[i] for i in range(parts))
        payload = json.loads(content)
        if payload.get("v") != RECORD_FORMAT:
            msg = f"Unsupported checkpoint record format {payload.get('v')!r} in thread log."
            raise MemorySessionsCheckpointError(msg)
        self._apply_records(thread_id, payload["records"])
        state.done.add(unit)

    def _apply_page(
        self, thread_id: str, state: _ThreadState, offset: int, items: list[dict[str, Any]]
    ) -> bool:
        """Apply one page of events; returns False when the thread was reset meanwhile."""
        with self._lock:
            if self._threads.get(thread_id) is not state:
                return False
            for i, event in enumerate(items):
                position = offset + i
                if position < state.applied:
                    continue
                self._apply_event(thread_id, state, event)
                state.applied = position + 1
            return True

    def _commit(
        self,
        thread_id: str,
        session_id: str,
        unit: str,
        records: list[dict[str, Any]],
        posted: list[list[dict[str, Any]]],
    ) -> None:
        with self._lock:
            state = self._state(thread_id)
            if state.session_id != session_id:
                return
            self._apply_records(thread_id, records)
            state.done.add(unit)
            for items in posted:
                # Count our own events as replayed only when they follow what was replayed.
                if items and items[0].get("sequenceId") == state.applied:
                    state.applied = int(items[-1]["sequenceId"]) + 1

    # Transport.

    def _sync_client(self) -> httpx.Client:
        if self._client is None:
            base = self._transport or httpx.HTTPTransport()
            self._client = httpx.Client(
                timeout=self._timeout, transport=RetryTransport(transport=base, retry=self._retry)
            )
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._user_async_client is not None:
            return self._user_async_client
        loop = asyncio.get_running_loop()
        for key, (ref, client) in list(self._async_clients.items()):
            owner = ref()
            if owner is None or owner.is_closed():
                # Its loop is gone; closed later by aclose() or close().
                self._stale_async_clients.append(client)
                del self._async_clients[key]
        entry = self._async_clients.get(id(loop))
        if entry is not None and entry[0]() is loop:
            return entry[1]
        base = self._async_transport or httpx.AsyncHTTPTransport()
        client = httpx.AsyncClient(
            timeout=self._timeout, transport=RetryTransport(transport=base, retry=self._retry)
        )
        self._async_clients[id(loop)] = (weakref.ref(loop), client)
        return client

    def _result(self, request: _Request, response: httpx.Response) -> tuple[int, Any]:
        if response.is_error and response.status_code not in request.allow:
            detail = _error_detail(response)
            msg = (
                f"Memory sessions request {request.method} {request.path} failed with "
                f"HTTP {response.status_code}: {detail}"
            )
            raise MemorySessionsCheckpointError(
                msg, status_code=response.status_code, detail=detail
            )
        if response.status_code == 204 or not response.content:
            return response.status_code, {}
        return response.status_code, response.json()

    def _transport_error(
        self, request: _Request, exc: httpx.TransportError
    ) -> MemorySessionsCheckpointError:
        msg = f"Memory sessions request {request.method} {request.path} failed: {exc!r}"
        return MemorySessionsCheckpointError(msg)

    def _send(self, request: _Request) -> tuple[int, Any]:
        try:
            response = self._sync_client().request(
                request.method,
                f"{self.base_url}/{request.path}",
                params=request.params or None,
                json=request.body,
                headers=self._headers,
            )
        except httpx.TransportError as exc:
            raise self._transport_error(request, exc) from exc
        return self._result(request, response)

    async def _asend(self, request: _Request) -> tuple[int, Any]:
        try:
            response = await self._get_async_client().request(
                request.method,
                f"{self.base_url}/{request.path}",
                params=request.params or None,
                json=request.body,
                headers=self._headers,
            )
        except httpx.TransportError as exc:
            raise self._transport_error(request, exc) from exc
        return self._result(request, response)

    def _owned_async_clients(self) -> list[httpx.AsyncClient]:
        clients = [client for _, client in self._async_clients.values()]
        clients += self._stale_async_clients
        self._async_clients.clear()
        self._stale_async_clients = []
        return clients

    async def _close_async_clients(self, clients: list[httpx.AsyncClient]) -> None:
        for client in clients:
            try:
                await client.aclose()
            except Exception:
                # A client whose loop has already closed cannot always shut its sockets cleanly.
                logger.debug("Could not close a memory sessions async client", exc_info=True)

    def close(self) -> None:
        """Close every HTTP client the saver created.

        Async clients are closed too when no event loop is running; inside a running loop use
        :meth:`aclose`.

        :raises RuntimeError: if async clients are open and an event loop is running.
        """
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        if not self._async_clients and not self._stale_async_clients:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._close_async_clients(self._owned_async_clients()))
            return
        raise RuntimeError(
            "MemorySessionsCheckpointSaver.close() called in a running loop; use aclose()."
        )

    async def aclose(self) -> None:
        """Close every HTTP client the saver created, sync and async."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        await self._close_async_clients(self._owned_async_clients())

    # Session lookup, log replay and appends (sync).

    @staticmethod
    def _created_session_id(status: int, data: Any) -> str | None:
        if status == 409:
            existing = data.get("existingSessionId") if isinstance(data, dict) else None
            return str(existing) if existing else None
        return str(data["id"])

    def _find_session(self, thread_id: str) -> str | None:
        _, data = self._send(self._find_request(thread_id))
        items = data.get("items") or []
        return str(items[0]["id"]) if items else None

    def _session_for_write(self, thread_id: str) -> str:
        with self._lock:
            session_id = self._state(thread_id).session_id
        if session_id is None:
            session_id = self._find_session(thread_id)
        if session_id is None:
            status, data = self._send(self._create_request(thread_id))
            session_id = self._created_session_id(status, data) or self._find_session(thread_id)
        if session_id is None:
            msg = f"Could not create or find the checkpoint session for thread {thread_id!r}."
            raise MemorySessionsCheckpointError(msg)
        with self._lock:
            state = self._state(thread_id)
            if state.session_id is None:
                state.session_id = session_id
            return state.session_id

    def _sync(self, thread_id: str, *, retry_missing: bool = True) -> None:
        with self._lock:
            state = self._state(thread_id)
            session_id = state.session_id
        if session_id is None:
            session_id = self._find_session(thread_id)
            if session_id is None:
                return
            with self._lock:
                if state.session_id is None:
                    state.session_id = session_id
        offset = state.applied
        while True:
            status, page = self._send(self._events_request(session_id, offset))
            if status == 404:
                # Deleted or expired elsewhere: drop the cache and look the thread up again.
                self._forget(thread_id)
                if retry_missing:
                    self._sync(thread_id, retry_missing=False)
                return
            items = page.get("items") or []
            if not self._apply_page(thread_id, state, offset, items):
                return
            offset += len(items)
            if len(items) < PAGE_SIZE:
                return

    def _append(self, thread_id: str, records: list[dict[str, Any]]) -> None:
        session_id = self._session_for_write(thread_id)
        unit, batches = self._unit_batches(records)
        posted: list[list[dict[str, Any]]] = []
        try:
            for batch in batches:
                _, data = self._send(self._batch_request(session_id, batch))
                posted.append(data.get("items") or [])
        except MemorySessionsCheckpointError as exc:
            if exc.status_code == 404:
                self._forget(thread_id)
            raise
        self._commit(thread_id, session_id, unit, records, posted)

    # Session lookup, log replay and appends (async).

    async def _afind_session(self, thread_id: str) -> str | None:
        _, data = await self._asend(self._find_request(thread_id))
        items = data.get("items") or []
        return str(items[0]["id"]) if items else None

    async def _asession_for_write(self, thread_id: str) -> str:
        with self._lock:
            session_id = self._state(thread_id).session_id
        if session_id is None:
            session_id = await self._afind_session(thread_id)
        if session_id is None:
            status, data = await self._asend(self._create_request(thread_id))
            session_id = self._created_session_id(status, data) or await self._afind_session(
                thread_id
            )
        if session_id is None:
            msg = f"Could not create or find the checkpoint session for thread {thread_id!r}."
            raise MemorySessionsCheckpointError(msg)
        with self._lock:
            state = self._state(thread_id)
            if state.session_id is None:
                state.session_id = session_id
            return state.session_id

    async def _async(self, thread_id: str, *, retry_missing: bool = True) -> None:
        with self._lock:
            state = self._state(thread_id)
            session_id = state.session_id
        if session_id is None:
            session_id = await self._afind_session(thread_id)
            if session_id is None:
                return
            with self._lock:
                if state.session_id is None:
                    state.session_id = session_id
        offset = state.applied
        while True:
            status, page = await self._asend(self._events_request(session_id, offset))
            if status == 404:
                # Deleted or expired elsewhere: drop the cache and look the thread up again.
                self._forget(thread_id)
                if retry_missing:
                    await self._async(thread_id, retry_missing=False)
                return
            items = page.get("items") or []
            if not self._apply_page(thread_id, state, offset, items):
                return
            offset += len(items)
            if len(items) < PAGE_SIZE:
                return

    async def _aappend(self, thread_id: str, records: list[dict[str, Any]]) -> None:
        session_id = await self._asession_for_write(thread_id)
        unit, batches = self._unit_batches(records)
        posted: list[list[dict[str, Any]]] = []
        try:
            for batch in batches:
                _, data = await self._asend(self._batch_request(session_id, batch))
                posted.append(data.get("items") or [])
        except MemorySessionsCheckpointError as exc:
            if exc.status_code == 404:
                self._forget(thread_id)
            raise
        self._commit(thread_id, session_id, unit, records, posted)

    # BaseCheckpointSaver API.

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        self._sync(cfg["configurable"]["thread_id"])
        with self._lock:
            return self._cache.get_tuple(cfg)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        await self._async(cfg["configurable"]["thread_id"])
        with self._lock:
            return self._cache.get_tuple(cfg)

    def _list_config(self, config: RunnableConfig | None) -> RunnableConfig:
        if config is None:
            msg = (
                "MemorySessionsCheckpointSaver.list needs config['configurable']['thread_id']; "
                "checkpoints are stored per thread."
            )
            raise ValueError(msg)
        cfg = _normalize(config)
        # Keep "no namespace" meaning every namespace, as in LangGraph's savers.
        if (config.get("configurable") or {}).get("checkpoint_ns") is None:
            del cfg["configurable"]["checkpoint_ns"]
        return cfg

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        cfg = self._list_config(config)
        self._sync(cfg["configurable"]["thread_id"])
        with self._lock:
            items = list(
                self._cache.list(cfg, filter=filter, before=_before_config(before), limit=limit)
            )
        yield from items

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        cfg = self._list_config(config)
        await self._async(cfg["configurable"]["thread_id"])
        with self._lock:
            items = list(
                self._cache.list(cfg, filter=filter, before=_before_config(before), limit=limit)
            )
        for item in items:
            yield item

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        self._sync(cfg["configurable"]["thread_id"])
        with self._lock:
            return self._cache.get_delta_channel_history(config=cfg, channels=channels)

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        await self._async(cfg["configurable"]["thread_id"])
        with self._lock:
            return self._cache.get_delta_channel_history(config=cfg, channels=channels)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = _normalize(config)
        thread_id = cfg["configurable"]["thread_id"]
        self._append(thread_id, self._checkpoint_records(cfg, checkpoint, metadata, new_versions))
        return self._next_config(cfg, checkpoint)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = _normalize(config)
        thread_id = cfg["configurable"]["thread_id"]
        records = self._checkpoint_records(cfg, checkpoint, metadata, new_versions)
        await self._aappend(thread_id, records)
        return self._next_config(cfg, checkpoint)

    @staticmethod
    def _next_config(cfg: RunnableConfig, checkpoint: Checkpoint) -> RunnableConfig:
        return {
            "configurable": {
                "thread_id": cfg["configurable"]["thread_id"],
                "checkpoint_ns": cfg["configurable"]["checkpoint_ns"],
                "checkpoint_id": str(checkpoint["id"]),
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = _normalize(config)
        records = self._write_records(cfg, writes, task_id, task_path)
        if records:
            self._append(cfg["configurable"]["thread_id"], records)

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
            await self._aappend(cfg["configurable"]["thread_id"], records)

    def delete_thread(self, thread_id: str) -> None:
        """Delete the thread's session and every checkpoint and write in it.

        A thread with no session is already deleted. A missing memory space raises
        :class:`MemorySessionsCheckpointError`.
        """
        thread = str(thread_id)
        session_id = self._find_session(thread)
        if session_id is not None:
            self._send(self._delete_request(session_id))
        self._forget(thread)

    async def adelete_thread(self, thread_id: str) -> None:
        """Async version of :meth:`delete_thread`."""
        thread = str(thread_id)
        session_id = await self._afind_session(thread)
        if session_id is not None:
            await self._asend(self._delete_request(session_id))
        self._forget(thread)

    def get_next_version(
        self,
        current: str | int | float | None,
        channel: ChannelProtocol[Any, Any, Any] | None,
    ) -> str:
        return next_channel_version(current)
