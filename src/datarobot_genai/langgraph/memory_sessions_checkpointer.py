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
A reader replays the log in sequence order into a per-thread
:class:`~langgraph.checkpoint.memory.InMemorySaver` and answers from it, so LangGraph's own
logic serves ``get_tuple``, ``list`` and delta channel history. Only complete units are
applied; a unit whose events did not all arrive (a failed or interrupted append) is never seen
by readers.

The control flow of every operation is written once, as a generator that yields requests; a
sync runner and an async runner send them.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator
from collections.abc import Generator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import TypeVar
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
# Sessions API limits.
PAGE_SIZE = 100
MAX_BATCH_EVENTS = 200
SERVICE_MAX_EVENT_CHARS = 1_000_000
SERVICE_MAX_BATCH_CHARS = 20_000_000
# Largest budgets the saver accepts, leaving a margin under the service limits.
MAX_EVENT_CHARS = 900_000
MAX_BATCH_CHARS = 18_000_000
DEFAULT_EVENT_CHARS = 500_000
DEFAULT_BATCH_CHARS = 2_000_000
DEFAULT_REPLAY_WINDOW_EVENTS = 10_000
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
_MAX_RESYNCS = 3

T = TypeVar("T")


class MemorySessionsCheckpointError(RuntimeError):
    """A memory sessions request made by the checkpoint saver failed.

    ``status_code`` is the HTTP status of the last response, or ``None`` when no response
    arrived (timeout or connection error after all retries) or the log itself is unusable.
    """

    def __init__(
        self, message: str, *, status_code: int | None = None, detail: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class MemorySessionsThreadStateLostError(MemorySessionsCheckpointError):
    """A write refers to a checkpoint the thread's session no longer holds.

    Raised when the session expired or was deleted after the run started, so writing on would
    store a checkpoint whose parent and channel values are gone.
    """


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    # Statuses returned to the caller instead of raising.
    allow: frozenset[int] = frozenset()


_Op = Generator[_Request, tuple[int, Any], T]


@dataclass
class _Pending:
    first_sequence: int
    parts: dict[int, str] = field(default_factory=dict)


@dataclass
class _ThreadState:
    serde: SerializerProtocol
    session_id: str | None = None
    # Sequence id of the last event replayed, and how many events were read to get there.
    watermark: int | None = None
    # Digest of the watermark event's body, to notice a sequence id reused after a delete.
    watermark_digest: str | None = None
    read_count: int = 0
    pending: dict[str, _Pending] = field(default_factory=dict)
    # Applied unit ids, with the sequence id at which each completed.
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


def _digest(event: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(event.get("body"), sort_keys=True).encode()).hexdigest()


def _event(unit: str, part: int, parts: int, content: str) -> dict[str, Any]:
    body = {"content": content, "unit": unit, "part": part, "parts": parts}
    return {"type": "status", "emitter": {"type": "agent"}, "body": body}


def _event_chars(event: dict[str, Any]) -> int:
    return len(json.dumps(event))


def _split_content(content: str, unit: str, budget: int) -> list[str]:
    """Split ``content`` so each serialized event, escapes and envelope included, fits."""
    # The envelope with the largest part numbers a unit of this size can reach.
    envelope = _event_chars(_event(unit, len(content), len(content), ""))
    room = budget - envelope
    if room < 64:
        raise ValueError("max_event_chars is too small to hold an event envelope.")
    chunks: list[str] = []
    start = 0
    while start < len(content):
        size = min(room, len(content) - start)
        while True:
            cost = len(json.dumps(content[start : start + size])) - 2
            if cost <= room:
                break
            if size == 1:
                raise ValueError("A single character does not fit in max_event_chars.")
            # Escaping only grows a chunk; shrink in proportion, keeping at least one character.
            size = max(1, min(size - 1, size * room // cost))
        chunk = content[start : start + size]
        if not chunk:
            raise RuntimeError("Splitting a checkpoint unit produced an empty chunk.")
        chunks.append(chunk)
        start += size
    return chunks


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
    - A unit is split into ``status`` events whose serialized form is at most
      ``max_event_chars`` and sent in batch calls of at most 200 events and ``max_batch_chars``;
      a batch is atomic on the service. Readers apply a unit only when all of its events are
      present, in log order, and all or nothing; a unit cut short by a failure is ignored and
      the call raises. A unit that cannot be read raises on every read rather than being
      skipped.
    - Reads replay new log events (by sequence id) into a per-thread cache, then answer from
      it. Each read costs one request when nothing changed. ``cached_threads`` bounds how many
      threads stay cached; an evicted thread is replayed from its log on its next read.
    - Checkpoints are ordinary ``status`` events in the memory space: anyone who can read that
      space's sessions and events can read the agent's state. Use a memory space dedicated to the
      agent (or to one tenant) for checkpoints.
    - The log is never compacted: a thread's session keeps every unit until the thread is
      deleted or the session expires, and a replica that has not cached the thread replays the
      whole log on its first read.
    - Parts of a unit still incomplete ``replay_window_events`` events after its first part are
      dropped with a warning, and applied unit ids are remembered for the same window to apply a
      retried (duplicated) unit once.
    - ``list`` needs a ``thread_id``, because the log is per thread.
    - ``thread_id``, ``checkpoint_ns`` and ``checkpoint_id`` may be ints or UUIDs; they are
      converted with ``str()``.

    **Retention**

    With neither ``session_ttl_seconds`` nor ``session_idle_seconds`` the service applies its
    default session strategy, which soft-deletes a session a fixed time after it was created,
    however active it is. ``session_ttl_seconds`` sets that age explicitly; a thread that must
    live longer needs a longer TTL. ``session_idle_seconds`` instead deletes a session that has
    had no new events for that long, which suits long-lived threads. When a session is gone, a
    ``put`` that continues from an earlier checkpoint, or any write to a session the saver was
    using, raises :class:`MemorySessionsThreadStateLostError`; a new run on the thread starts a
    new session.

    **Errors and retries**

    Clients the saver creates retry timeouts, connection errors, HTTP 429 and HTTP 5xx with
    exponential backoff, honouring ``Retry-After``. Clients passed in with ``client=`` or
    ``async_client=`` are used as they are and retry only if their own transport does. Other
    failures raise :class:`MemorySessionsCheckpointError`. ``get_tuple`` returns ``None`` only
    when the thread has no such checkpoint; a missing memory space raises.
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
        session_idle_seconds: int | None = None,
        max_event_chars: int = DEFAULT_EVENT_CHARS,
        max_batch_chars: int = DEFAULT_BATCH_CHARS,
        replay_window_events: int = DEFAULT_REPLAY_WINDOW_EVENTS,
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
        :param session_ttl_seconds: soft-delete new sessions this long after creation.
        :param session_idle_seconds: soft-delete new sessions after this long without events.
            Cannot be combined with ``session_ttl_seconds``.
        :param max_event_chars: serialized characters per event, at most 900,000 (the service
            allows 1,000,000).
        :param max_batch_chars: serialized characters per batch call, at most 18,000,000 (the
            service allows 20,000,000) and at least ``max_event_chars``.
        :param replay_window_events: events after which an incomplete unit is dropped and an
            applied unit id is forgotten.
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
        if not 1_000 <= max_event_chars <= MAX_EVENT_CHARS:
            raise ValueError(f"max_event_chars must be between 1000 and {MAX_EVENT_CHARS}.")
        if not max_event_chars <= max_batch_chars <= MAX_BATCH_CHARS:
            raise ValueError(
                f"max_batch_chars must be between max_event_chars and {MAX_BATCH_CHARS}."
            )
        if replay_window_events < 1:
            raise ValueError("replay_window_events must be >= 1.")
        if cached_threads < 1:
            raise ValueError("cached_threads must be >= 1.")
        if session_ttl_seconds is not None and session_idle_seconds is not None:
            raise ValueError("Pass either session_ttl_seconds or session_idle_seconds, not both.")
        for name, value in (
            ("session_ttl_seconds", session_ttl_seconds),
            ("session_idle_seconds", session_idle_seconds),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0.")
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
        if session_ttl_seconds is not None:
            self._strategies: list[dict[str, Any]] = [
                {"type": "soft_delete", "trigger": {"ttl": session_ttl_seconds}}
            ]
        elif session_idle_seconds is not None:
            self._strategies = [{"type": "soft_delete", "trigger": {"idle": session_idle_seconds}}]
        else:
            self._strategies = []
        self._max_event_chars = max_event_chars
        self._max_batch_chars = max_batch_chars
        self._replay_window = replay_window_events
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
        self._clients_lock = threading.Lock()
        self._threads_lock = threading.Lock()
        self._threads: OrderedDict[str, _ThreadState] = OrderedDict()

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

    # Requests.

    def _sessions_path(self) -> str:
        return f"{self._space_path}/sessions/"

    def _session_path(self, session_id: str) -> str:
        return f"{self._sessions_path()}{quote(session_id, safe='')}/"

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
    ) -> tuple[str, str, list[list[dict[str, Any]]]]:
        unit = uuid.uuid4().hex
        content = json.dumps({"v": RECORD_FORMAT, "records": records}, separators=(",", ":"))
        chunks = _split_content(content, unit, self._max_event_chars)
        events = [_event(unit, i, len(chunks), chunk) for i, chunk in enumerate(chunks)]
        batches: list[list[dict[str, Any]]] = []
        batch: list[dict[str, Any]] = []
        size = 2
        for event in events:
            chars = _event_chars(event) + 2
            if batch and (len(batch) == MAX_BATCH_EVENTS or size + chars > self._max_batch_chars):
                batches.append(batch)
                batch, size = [], 2
            batch.append(event)
            size += chars
        batches.append(batch)
        return unit, content, batches

    # Per-thread state.

    def _state(self, thread_id: str) -> _ThreadState:
        with self._threads_lock:
            state = self._threads.get(thread_id)
            if state is None:
                state = self._threads[thread_id] = _ThreadState(serde=self.serde)
            self._threads.move_to_end(thread_id)
            while len(self._threads) > self._cached_threads:
                self._threads.popitem(last=False)
            return state

    def _reset(self, thread_id: str, session_id: str | None) -> _ThreadState:
        with self._threads_lock:
            state = self._threads[thread_id] = _ThreadState(serde=self.serde, session_id=session_id)
            self._threads.move_to_end(thread_id)
            return state

    def _forget(self, thread_id: str) -> None:
        with self._threads_lock:
            self._threads.pop(thread_id, None)

    # Unit decoding and application.

    def _decode_unit(self, thread_id: str, unit: str, content: str) -> list[tuple[Any, ...]]:
        """Decode and validate a whole unit before anything is applied."""
        try:
            payload = json.loads(content)
            if payload.get("v") != RECORD_FORMAT:
                raise ValueError(f"unsupported record format {payload.get('v')!r}")
            changes: list[tuple[Any, ...]] = []
            for r in payload["records"]:
                kind = r["k"]
                if kind == "blob":
                    changes.append(
                        ("blob", (thread_id, r["ns"], r["ch"], r["ver"]), _typed(r["val"]))
                    )
                elif kind == "checkpoint":
                    parent = r["parent"]
                    if parent is not None and not isinstance(parent, str):
                        raise ValueError("parent must be a string")
                    entry = (_typed(r["cp"]), _typed(r["meta"]), parent)
                    changes.append(("checkpoint", thread_id, r["ns"], str(r["id"]), entry))
                elif kind == "write":
                    idx = r["idx"]
                    if not isinstance(idx, int):
                        raise ValueError("idx must be an int")
                    value = (r["task"], r["ch"], _typed(r["val"]), r["path"])
                    changes.append(
                        ("write", (thread_id, r["ns"], r["cid"]), (r["task"], idx), value)
                    )
                else:
                    raise ValueError(f"unknown record kind {kind!r}")
            return changes
        except (KeyError, TypeError, ValueError, AttributeError, binascii.Error) as exc:
            msg = (
                f"Checkpoint log unit {unit} of thread {thread_id!r} cannot be read ({exc}); "
                "the thread's log needs repair before it can be used."
            )
            raise MemorySessionsCheckpointError(msg) from exc

    @staticmethod
    def _apply_changes(cache: InMemorySaver, changes: list[tuple[Any, ...]]) -> None:
        for change in changes:
            if change[0] == "blob":
                cache.blobs[change[1]] = change[2]
            elif change[0] == "checkpoint":
                _, thread_id, ns, checkpoint_id, entry = change
                cache.storage[thread_id][ns][checkpoint_id] = entry
            else:
                _, outer, inner, value = change
                writes = cache.writes[outer]
                if inner[1] >= 0 and inner in writes:
                    continue
                writes[inner] = value

    def _prune(self, thread_id: str, state: _ThreadState, sequence: int) -> None:
        horizon = sequence - self._replay_window
        for unit, pending in list(state.pending.items()):
            if pending.first_sequence < horizon:
                logger.warning(
                    "Dropping incomplete checkpoint unit %s of thread %r (%d parts arrived)",
                    unit,
                    thread_id,
                    len(pending.parts),
                )
                del state.pending[unit]
        for unit, completed in list(state.done.items()):
            if completed < horizon:
                del state.done[unit]

    def _apply_event(self, thread_id: str, state: _ThreadState, event: dict[str, Any]) -> None:
        sequence = int(event["sequenceId"])
        self._prune(thread_id, state, sequence)
        body = event.get("body") or {}
        unit, part, parts = body.get("unit"), body.get("part"), body.get("parts")
        if not isinstance(unit, str) or not isinstance(part, int) or not isinstance(parts, int):
            logger.debug("Skipping an event the checkpoint saver did not write")
            return
        if unit in state.done:
            return
        pending = state.pending.setdefault(unit, _Pending(first_sequence=sequence))
        pending.parts[part] = body.get("content", "")
        if len(pending.parts) < parts:
            return
        content = "".join(pending.parts.get(i, "") for i in range(parts))
        # Parts stay buffered until the unit applies, so a bad unit fails every read.
        changes = self._decode_unit(thread_id, unit, content)
        self._apply_changes(state.cache, changes)
        del state.pending[unit]
        state.done[unit] = sequence

    # Operations, written once as generators of requests.

    def _find_session_op(self, thread_id: str) -> _Op[str | None]:
        key = _dedup_key(thread_id)
        offset = 0
        while True:
            params = {"deduplicationKey": key, "limit": str(PAGE_SIZE), "offset": str(offset)}
            _, data = yield _Request("GET", self._sessions_path(), params=params)
            items = data.get("items") or []
            for item in items:
                # Never act on a session whose key does not match exactly.
                if item.get("deduplicationKey") == key:
                    return str(item["id"])
            if len(items) < PAGE_SIZE:
                return None
            offset += len(items)

    def _create_session_op(self, thread_id: str) -> _Op[str | None]:
        body = {
            "participants": [SYSTEM_PARTICIPANT],
            "lifecycleStrategies": self._strategies,
            "deduplicationKey": _dedup_key(thread_id),
            "description": SESSION_DESCRIPTION,
        }
        status, data = yield _Request(
            "POST", self._sessions_path(), body=body, allow=frozenset({409})
        )
        if status == 409:
            existing = data.get("existingSessionId") if isinstance(data, dict) else None
            if existing:
                return str(existing)
            return (yield from self._find_session_op(thread_id))
        return str(data["id"])

    def _sync_op(self, thread_id: str, *, retry_missing: bool = True) -> _Op[_ThreadState]:
        """Replay the thread's log into its state and return that state."""
        state = self._state(thread_id)
        if state.session_id is None:
            session_id = yield from self._find_session_op(thread_id)
            if session_id is None:
                return state
            with state.lock:
                if state.session_id is None:
                    state.session_id = session_id
        session_id = str(state.session_id)
        resyncs = 0
        while True:
            # Re-read the last replayed event to prove the log did not shift or reuse ids.
            offset = max(state.read_count - 1, 0)
            params = {"offset": str(offset), "limit": str(PAGE_SIZE)}
            status, page = yield _Request(
                "GET",
                f"{self._session_path(session_id)}events/",
                params=params,
                allow=frozenset({404}),
            )
            if status == 404:
                # Deleted or expired elsewhere: drop the cache and look the thread up again.
                self._forget(thread_id)
                if retry_missing:
                    return (yield from self._sync_op(thread_id, retry_missing=False))
                return self._state(thread_id)
            items = page.get("items") or []
            with state.lock:
                consistent = self._apply_page(thread_id, state, items)
            if not consistent:
                resyncs += 1
                if resyncs > _MAX_RESYNCS:
                    msg = f"The checkpoint log of thread {thread_id!r} keeps changing under replay."
                    raise MemorySessionsCheckpointError(msg)
                logger.info("Checkpoint log of thread %r changed; replaying it again", thread_id)
                state = self._reset(thread_id, session_id)
                continue
            if len(items) < PAGE_SIZE:
                return state

    def _apply_page(self, thread_id: str, state: _ThreadState, items: list[dict[str, Any]]) -> bool:
        """Apply new events of one page; returns False if the log no longer matches the state."""
        if state.read_count > 0:
            if not items or items[0].get("sequenceId") != state.watermark:
                return False
            if _digest(items[0]) != state.watermark_digest:
                return False
            items = items[1:]
        for event in items:
            sequence = event.get("sequenceId")
            if not isinstance(sequence, int):
                return False
            if state.watermark is not None and sequence <= state.watermark:
                return False
            self._apply_event(thread_id, state, event)
            state.watermark = sequence
            state.watermark_digest = _digest(event)
            state.read_count += 1
        return True

    def _session_for_write_op(
        self, thread_id: str, requires: tuple[str, str] | None
    ) -> _Op[tuple[_ThreadState, str]]:
        """Return the thread state and session to append to.

        ``requires`` is the (namespace, checkpoint id) the write continues from; when the
        thread no longer holds it, the write raises instead of building on missing state.
        """
        state = self._state(thread_id)
        if requires is not None and not self._holds(thread_id, state, requires):
            state = yield from self._sync_op(thread_id)
            if not self._holds(thread_id, state, requires):
                ns, checkpoint_id = requires
                msg = (
                    f"Thread {thread_id!r} no longer holds checkpoint {checkpoint_id!r} "
                    f"(namespace {ns!r}); its session expired or was deleted. Start a new run "
                    "on the thread instead of continuing this one."
                )
                raise MemorySessionsThreadStateLostError(msg)
        if state.session_id is None:
            session_id = yield from self._find_session_op(thread_id)
            if session_id is None:
                session_id = yield from self._create_session_op(thread_id)
            if session_id is None:
                msg = f"Could not create or find the checkpoint session for thread {thread_id!r}."
                raise MemorySessionsCheckpointError(msg)
            with state.lock:
                if state.session_id is None:
                    state.session_id = session_id
        return state, str(state.session_id)

    @staticmethod
    def _holds(thread_id: str, state: _ThreadState, requires: tuple[str, str]) -> bool:
        ns, checkpoint_id = requires
        with state.lock:
            return checkpoint_id in state.cache.storage.get(thread_id, {}).get(ns, {})

    def _append_op(
        self,
        thread_id: str,
        records: list[dict[str, Any]],
        requires: tuple[str, str] | None,
    ) -> _Op[None]:
        state, session_id = yield from self._session_for_write_op(thread_id, requires)
        unit, content, batches = self._unit_batches(records)
        posted: list[list[dict[str, Any]]] = []
        for batch in batches:
            status, data = yield _Request(
                "POST",
                f"{self._session_path(session_id)}events/batch/",
                body={"events": batch},
                allow=frozenset({404}),
            )
            if status == 404:
                self._forget(thread_id)
                msg = (
                    f"The checkpoint session of thread {thread_id!r} disappeared during a "
                    "write; it expired or was deleted."
                )
                raise MemorySessionsThreadStateLostError(msg, status_code=404)
            posted.append(data.get("items") or [])
        if not self._fast_forward(thread_id, state, session_id, unit, content, posted):
            # Something else is in the log before our unit: replay in log order instead.
            yield from self._sync_op(thread_id)

    def _fast_forward(
        self,
        thread_id: str,
        state: _ThreadState,
        session_id: str,
        unit: str,
        content: str,
        posted: list[list[dict[str, Any]]],
    ) -> bool:
        """Apply our own unit directly when its events are exactly the next ones in the log."""
        raw = [event.get("sequenceId") for items in posted for event in items]
        sequences = [sequence for sequence in raw if isinstance(sequence, int)]
        with state.lock:
            if state.session_id != session_id or state.watermark is None or not sequences:
                return False
            if len(sequences) != len(raw):
                return False
            expected = list(range(state.watermark + 1, state.watermark + 1 + len(sequences)))
            if sequences != expected:
                return False
            last = sequences[-1]
            self._prune(thread_id, state, last)
            self._apply_changes(state.cache, self._decode_unit(thread_id, unit, content))
            state.done[unit] = last
            state.watermark = last
            state.watermark_digest = _digest(posted[-1][-1])
            state.read_count += len(sequences)
            return True

    def _delete_op(self, thread_id: str) -> _Op[None]:
        session_id = yield from self._find_session_op(thread_id)
        if session_id is not None:
            yield _Request("DELETE", self._session_path(session_id), allow=frozenset({404}))
        self._forget(thread_id)

    # Runners and transport.

    def _sync_client(self) -> httpx.Client:
        with self._clients_lock:
            if self._client is None:
                base = self._transport or httpx.HTTPTransport()
                self._client = httpx.Client(
                    timeout=self._timeout,
                    transport=RetryTransport(transport=base, retry=self._retry),
                )
            return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._user_async_client is not None:
            return self._user_async_client
        loop = asyncio.get_running_loop()
        with self._clients_lock:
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

    def _run(self, op: _Op[T]) -> T:
        try:
            request = next(op)
            while True:
                request = op.send(self._send(request))
        except StopIteration as stop:
            return stop.value  # type: ignore[no-any-return]

    async def _arun(self, op: _Op[T]) -> T:
        try:
            request = next(op)
            while True:
                request = op.send(await self._asend(request))
        except StopIteration as stop:
            return stop.value  # type: ignore[no-any-return]

    def _owned_async_clients(self) -> list[httpx.AsyncClient]:
        with self._clients_lock:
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

    def _close_sync_client(self) -> None:
        with self._clients_lock:
            client, self._client = (
                (self._client, None) if self._owns_client else (None, self._client)
            )
        if client is not None:
            client.close()

    def close(self) -> None:
        """Close every HTTP client the saver created.

        Async clients are closed too when no event loop is running; inside a running loop use
        :meth:`aclose`.

        :raises RuntimeError: if async clients are open and an event loop is running.
        """
        self._close_sync_client()
        with self._clients_lock:
            open_async = bool(self._async_clients or self._stale_async_clients)
        if not open_async:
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
        self._close_sync_client()
        await self._close_async_clients(self._owned_async_clients())

    # BaseCheckpointSaver API.

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        state = self._run(self._sync_op(cfg["configurable"]["thread_id"]))
        with state.lock:
            return state.cache.get_tuple(cfg)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = _normalize(config)
        state = await self._arun(self._sync_op(cfg["configurable"]["thread_id"]))
        with state.lock:
            return state.cache.get_tuple(cfg)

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

    @staticmethod
    def _list_from(
        state: _ThreadState,
        cfg: RunnableConfig,
        filter: dict[str, Any] | None,
        before: RunnableConfig | None,
        limit: int | None,
    ) -> list[CheckpointTuple]:
        with state.lock:
            return list(
                state.cache.list(cfg, filter=filter, before=_before_config(before), limit=limit)
            )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        cfg = self._list_config(config)
        state = self._run(self._sync_op(cfg["configurable"]["thread_id"]))
        yield from self._list_from(state, cfg, filter, before, limit)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        cfg = self._list_config(config)
        state = await self._arun(self._sync_op(cfg["configurable"]["thread_id"]))
        for item in self._list_from(state, cfg, filter, before, limit):
            yield item

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        state = self._run(self._sync_op(cfg["configurable"]["thread_id"]))
        with state.lock:
            return state.cache.get_delta_channel_history(config=cfg, channels=channels)

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, Any]:
        cfg = _normalize(config)
        state = await self._arun(self._sync_op(cfg["configurable"]["thread_id"]))
        with state.lock:
            return state.cache.get_delta_channel_history(config=cfg, channels=channels)

    def _put_op(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> _Op[RunnableConfig]:
        cfg = _normalize(config)
        configurable = cfg["configurable"]
        parent = configurable.get("checkpoint_id")
        requires = (configurable["checkpoint_ns"], parent) if parent else None
        records = self._checkpoint_records(cfg, checkpoint, metadata, new_versions)
        yield from self._append_op(configurable["thread_id"], records, requires)
        return {
            "configurable": {
                "thread_id": configurable["thread_id"],
                "checkpoint_ns": configurable["checkpoint_ns"],
                "checkpoint_id": str(checkpoint["id"]),
            }
        }

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._run(self._put_op(config, checkpoint, metadata, new_versions))

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await self._arun(self._put_op(config, checkpoint, metadata, new_versions))

    def _put_writes_op(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> _Op[None]:
        cfg = _normalize(config)
        configurable = cfg["configurable"]
        records = self._write_records(cfg, writes, task_id, task_path)
        if records:
            # LangGraph may store writes before its checkpoint put lands, so do not require it.
            yield from self._append_op(configurable["thread_id"], records, None)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._run(self._put_writes_op(config, writes, task_id, task_path))

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await self._arun(self._put_writes_op(config, writes, task_id, task_path))

    def delete_thread(self, thread_id: str) -> None:
        """Delete the thread's session and every checkpoint and write in it.

        Only a session whose deduplication key matches the thread is deleted. A thread with no
        session is already deleted. A missing memory space raises
        :class:`MemorySessionsCheckpointError`.
        """
        self._run(self._delete_op(str(thread_id)))

    async def adelete_thread(self, thread_id: str) -> None:
        """Async version of :meth:`delete_thread`."""
        await self._arun(self._delete_op(str(thread_id)))

    def get_next_version(
        self,
        current: str | int | float | None,
        channel: ChannelProtocol[Any, Any, Any] | None,
    ) -> str:
        return next_channel_version(current)
