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
"""LangGraph checkpoint persistence in a DataRobot Memory Service memory space.

The agent talks to the Memory Service checkpoint API with its DataRobot API token; it never
holds database credentials. Checkpoints, metadata and pending writes are serialized with
LangGraph's ``serde.dumps_typed`` and sent base64-encoded. The service stores them as opaque
bytes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import weakref
from collections.abc import AsyncIterator
from collections.abc import Iterator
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

from datarobot_genai.langgraph.checkpoint_versions import next_channel_version

logger = logging.getLogger(__name__)

ENDPOINT_ENV = "DATAROBOT_ENDPOINT"
API_TOKEN_ENV = "DATAROBOT_API_TOKEN"
MEMORY_SPACE_ID_ENV = "AGENT_MEMORY_SPACE_ID"

# Gateway mount of the Memory Service under the DataRobot API endpoint.
DEFAULT_BASE_PATH = "memory"
# Server-side cap on ``limit`` for list requests.
MAX_PAGE_SIZE = 100
# Server-side cap on writes in one request.
MAX_WRITES_PER_REQUEST = 1000
# Largest encoded put_writes request the saver sends, below the server's request size cap.
DEFAULT_MAX_WRITES_REQUEST_BYTES = 8 * 1024 * 1024
# Error name the service returns for a checkpoint it does not have.
CHECKPOINT_NOT_FOUND_ERROR = "CheckpointNotFound"
# Server-side length bounds, in characters.
MAX_THREAD_ID_LENGTH = 512
MAX_CHECKPOINT_ID_LENGTH = 256
MAX_CHECKPOINT_NS_LENGTH = 1024
MAX_TASK_ID_LENGTH = 256
MAX_TASK_PATH_LENGTH = 1024
MAX_CHANNEL_LENGTH = 512
# Path word the service reserves for the newest checkpoint.
RESERVED_CHECKPOINT_ID = "latest"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.ProxyError,
)
_MAX_BACKOFF_SECONDS = 30.0
_MAX_ERROR_DETAIL_CHARS = 500
_TOO_LARGE_FALLBACK = "payload exceeds the memory service's checkpoint size limit"
_DROP = object()


class MemoryServiceCheckpointError(RuntimeError):
    """A Memory Service checkpoint request failed.

    ``status_code`` is the HTTP status of the last response, or ``None`` when no response
    arrived (timeout or connection error after all retries) or the saver refused to send.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class MemoryServiceCheckpointTooLargeError(MemoryServiceCheckpointError):
    """A checkpoint, write batch or metadata is over a size or count limit.

    Raised for HTTP 413 from the service, and before sending when one ``put_writes`` call
    exceeds 1000 writes or ``max_writes_request_bytes``.
    """


class MemoryServiceCheckpointNotFoundError(MemoryServiceCheckpointError):
    """Writes targeted a checkpoint the service does not have (HTTP 404 ``CheckpointNotFound``)."""


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    missing_checkpoint_ok: bool = False


def _check_length(value: str, name: str, max_length: int) -> str:
    if len(value) > max_length:
        msg = f"{name} is {len(value)} characters; the Memory Service allows at most {max_length}."
        raise ValueError(msg)
    return value


def _segment(value: Any, name: str, max_length: int | None = None) -> str:
    text = "" if value is None else str(value)
    if not text:
        msg = f"{name} must be non-empty."
        raise ValueError(msg)
    if max_length is not None:
        _check_length(text, name, max_length)
        # The service cannot route a path segment holding "/", even percent-encoded.
        if "/" in text:
            msg = f"{name} {text!r} contains '/', which the Memory Service cannot address."
            raise ValueError(msg)
    return quote(text, safe="")


def _checkpoint_segment(checkpoint_id: Any) -> str:
    if str(checkpoint_id) == RESERVED_CHECKPOINT_ID:
        msg = f"checkpoint_id {RESERVED_CHECKPOINT_ID!r} is reserved by the Memory Service."
        raise ValueError(msg)
    return _segment(checkpoint_id, "checkpoint_id", MAX_CHECKPOINT_ID_LENGTH)


def _thread_id(config: RunnableConfig) -> str:
    return str(config["configurable"]["thread_id"])


def _config_checkpoint_id(config: RunnableConfig) -> str | None:
    value = config["configurable"].get("checkpoint_id")
    return None if value is None or value == "" else str(value)


def _namespace(config: RunnableConfig, default: str | None = "") -> str | None:
    ns = config["configurable"].get("checkpoint_ns", default)
    if ns is None:
        return None
    return _check_length(str(ns), "checkpoint_ns", MAX_CHECKPOINT_NS_LENGTH)


def _encode_typed(typed: tuple[str, bytes]) -> dict[str, str]:
    return {"type": typed[0], "data": base64.b64encode(typed[1]).decode("ascii")}


def _decode_typed(payload: dict[str, Any]) -> tuple[str, bytes]:
    return payload["type"], base64.b64decode(payload["data"])


def _json_safe(value: Any) -> Any:
    """Return ``value`` with every leaf that is not plain JSON removed, or ``_DROP``."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _DROP
    if isinstance(value, dict):
        cleaned = {k: _json_safe(v) for k, v in value.items() if isinstance(k, str)}
        return {k: v for k, v in cleaned.items() if v is not _DROP}
    if isinstance(value, (list, tuple)):
        return [c for c in (_json_safe(v) for v in value) if c is not _DROP]
    return _DROP


def _json_metadata(metadata: CheckpointMetadata) -> dict[str, Any]:
    cleaned = _json_safe(dict(metadata))
    return cleaned if isinstance(cleaned, dict) else {}


def _is_scalar_json(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, bool, int))


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:_MAX_ERROR_DETAIL_CHARS]
    if isinstance(body, dict):
        for key in ("detail", "message", "error"):
            if key in body:
                return str(body[key])[:_MAX_ERROR_DETAIL_CHARS]
    return str(body)[:_MAX_ERROR_DETAIL_CHARS]


def _error_name(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    detail = body.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("error"), str):
        return str(detail["error"])
    error = body.get("error")
    return error if isinstance(error, str) else None


def _matches_filter(metadata: CheckpointMetadata, query: dict[str, Any]) -> bool:
    return all(metadata.get(k) == v for k, v in query.items())


class MemoryServiceSaver(BaseCheckpointSaver[str]):
    """Persist LangGraph checkpoints in a DataRobot Memory Service memory space.

    Drop-in replacement for ``InMemorySaver`` that survives restarts and is shared by every
    replica of an agent::

        agent = MyLangGraphAgent(llm=llm, tools=tools, checkpointer=MemoryServiceSaver.from_env())

    **Environment** (read by :meth:`from_env`; explicit arguments win):

    - ``DATAROBOT_ENDPOINT``: DataRobot API endpoint, for example
      ``https://app.datarobot.com/api/v2``. The Memory Service is reached at
      ``{DATAROBOT_ENDPOINT}/memory``, the same mount the DataRobot Memory Service client uses.
    - ``DATAROBOT_API_TOKEN``: API token sent as ``Authorization: Bearer``. The memory space's
      access checks apply to this token.
    - ``AGENT_MEMORY_SPACE_ID``: ID of an existing memory space, the same variable agent
      memory uses. The saver does not create memory spaces.

    **Storage model**

    - Each ``put`` stores the whole checkpoint (including ``channel_values``) as one
      ``serde.dumps_typed`` payload, keyed by ``thread_id``, ``checkpoint_ns`` and
      ``checkpoint_id``. Unchanged channel values are stored again with every checkpoint, so a
      long thread whose values keep growing (for example a message list) can reach the
      service's size limit. Keep large data, such as documents or files, out of graph state.
      Storing channel values once per version is possible future work.
    - ``put_writes`` sends each call as one request, so a call is stored completely or not at
      all. Regular writes use their position in the batch; LangGraph's special channels use the
      negative index from ``WRITES_IDX_MAP``. The service keeps the first value for a
      non-negative index and overwrites on a negative one, the same rule as LangGraph's
      in-memory saver. A call over 1000 writes or ``max_writes_request_bytes`` raises
      :class:`MemoryServiceCheckpointTooLargeError` before anything is sent.
    - ``list`` needs a ``thread_id`` because the API lists one thread at a time. It follows the
      service's opaque ``nextBefore`` cursor until it is null or ``limit`` is reached; pages may
      be shorter than ``limit``. With a ``checkpoint_id`` in the config it reads only that
      checkpoint.
    - ``list(filter=...)``: top-level values that are JSON scalars are matched by the service;
      other values (objects, lists, values that are not JSON) are compared by equality on the
      client against the loaded metadata, like LangGraph's in-memory saver.
    - ``thread_id``, ``checkpoint_ns`` and ``checkpoint_id`` may be strings or values such as
      ints or UUIDs, which are converted with ``str()``. They are checked before sending:
      ``thread_id`` and ``checkpoint_id`` cannot contain ``/``, ``checkpoint_id`` cannot be
      ``latest``, and the service's length bounds apply.

    **Errors and retries**

    Clients the saver creates retry timeouts, connection errors, HTTP 429 and HTTP 5xx with
    exponential backoff, honouring ``Retry-After`` (seconds or an HTTP date); every request is
    idempotent. Clients passed in with ``client=`` or ``async_client=`` are used as they are and
    retry only if their own transport does. Any other error raises
    :class:`MemoryServiceCheckpointError`; HTTP 413 raises
    :class:`MemoryServiceCheckpointTooLargeError` with the service's reason, and writes to a
    checkpoint the service does not have raise :class:`MemoryServiceCheckpointNotFoundError`.
    ``get_tuple`` returns ``None`` only when the service answers ``CheckpointNotFound``; any
    other 404 (a wrong endpoint or a missing memory space) raises.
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
        max_writes_request_bytes: int = DEFAULT_MAX_WRITES_REQUEST_BYTES,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the saver.

        :param endpoint: DataRobot API endpoint, for example ``https://app.datarobot.com/api/v2``.
        :param api_token: DataRobot API token.
        :param memory_space_id: existing memory space that holds the checkpoints.
        :param base_path: Memory Service mount under ``endpoint``; defaults to ``memory``.
        :param serde: optional serializer; defaults to LangGraph's.
        :param timeout: per-request timeout in seconds for clients the saver creates.
        :param max_retries: retries after the first attempt, for clients the saver creates.
        :param backoff_factor: base backoff in seconds; retry n waits between
            ``backoff_factor * 2**(n-1)`` and ``backoff_factor * 2**n``.
        :param max_writes_request_bytes: largest encoded ``put_writes`` request the saver sends.
            Keep it below the service's ``CHECKPOINT_MAX_REQUEST_BYTES``.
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
        if max_writes_request_bytes <= 0:
            raise ValueError("max_writes_request_bytes must be > 0.")
        if client is not None and transport is not None:
            raise ValueError("Pass either client or transport, not both.")
        if async_client is not None and async_transport is not None:
            raise ValueError("Pass either async_client or async_transport, not both.")
        super().__init__(serde=serde)
        self.base_url = f"{endpoint.rstrip('/')}/{base_path.strip('/')}"
        self.memory_space_id = memory_space_id
        self._space_path = _segment(memory_space_id, "memory_space_id")
        self._headers = {
            "Authorization": f"Bearer {api_token}",
            "Accept": "application/json",
        }
        self._timeout = timeout
        self._retry = Retry(
            total=max_retries,
            backoff_factor=backoff_factor,
            backoff_jitter=0.5,
            max_backoff_wait=_MAX_BACKOFF_SECONDS,
            respect_retry_after_header=True,
            status_forcelist=sorted(RETRY_STATUSES),
            allowed_methods=["GET", "PUT", "POST", "DELETE"],
            retry_on_exceptions=RETRY_EXCEPTIONS,
        )
        self._max_writes_request_bytes = max_writes_request_bytes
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

    @classmethod
    def from_env(
        cls,
        *,
        endpoint: str | None = None,
        api_token: str | None = None,
        memory_space_id: str | None = None,
        **kwargs: Any,
    ) -> MemoryServiceSaver:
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
            msg = f"MemoryServiceSaver.from_env: set {', '.join(missing)}."
            raise ValueError(msg)
        return cls(
            endpoint=resolved_endpoint,
            api_token=resolved_token,
            memory_space_id=resolved_space,
            **kwargs,
        )

    # Request building, shared by the sync and async paths.

    def _thread_path(self, thread_id: Any) -> str:
        segment = _segment(thread_id, "thread_id", MAX_THREAD_ID_LENGTH)
        return f"{self._space_path}/checkpoints/{segment}/"

    def _checkpoint_path(self, thread_id: Any, checkpoint_id: Any) -> str:
        return f"{self._thread_path(thread_id)}{_checkpoint_segment(checkpoint_id)}/"

    def _get_request(self, config: RunnableConfig) -> _Request:
        thread_id = _thread_id(config)
        checkpoint_ns = _namespace(config) or ""
        checkpoint_id = _config_checkpoint_id(config)
        if checkpoint_id:
            path = self._checkpoint_path(thread_id, checkpoint_id)
        else:
            path = f"{self._thread_path(thread_id)}latest/"
        return _Request(
            "GET", path, params={"checkpointNs": checkpoint_ns}, missing_checkpoint_ok=True
        )

    def _put_request(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
    ) -> tuple[_Request, RunnableConfig]:
        thread_id = _thread_id(config)
        checkpoint_ns = _namespace(config) or ""
        checkpoint_id = str(checkpoint["id"])
        full_metadata = get_checkpoint_metadata(config, metadata)
        body = {
            "checkpointNs": checkpoint_ns,
            "parentCheckpointId": _config_checkpoint_id(config),
            "checkpoint": _encode_typed(self.serde.dumps_typed(checkpoint)),
            "metadata": _encode_typed(self.serde.dumps_typed(full_metadata)),
            "metadataJson": _json_metadata(full_metadata),
        }
        request = _Request("PUT", self._checkpoint_path(thread_id, checkpoint_id), body=body)
        next_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        return request, next_config

    def _put_writes_request(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> _Request | None:
        thread_id = _thread_id(config)
        checkpoint_ns = _namespace(config) or ""
        checkpoint_id = _config_checkpoint_id(config)
        _check_length(task_id, "task_id", MAX_TASK_ID_LENGTH)
        _check_length(task_path, "task_path", MAX_TASK_PATH_LENGTH)
        path = f"{self._checkpoint_path(thread_id, checkpoint_id)}writes/"
        by_idx: dict[int, dict[str, Any]] = {}
        for position, (channel, value) in enumerate(writes):
            _check_length(channel, "channel", MAX_CHANNEL_LENGTH)
            idx = WRITES_IDX_MAP.get(channel, position)
            # Same rule the service applies across requests: first wins unless idx is negative.
            if idx >= 0 and idx in by_idx:
                continue
            by_idx[idx] = {
                "idx": idx,
                "channel": channel,
                "value": _encode_typed(self.serde.dumps_typed(value)),
            }
        if not by_idx:
            return None
        if len(by_idx) > MAX_WRITES_PER_REQUEST:
            msg = (
                f"put_writes got {len(by_idx)} writes for task {task_id!r}; the Memory Service "
                f"accepts at most {MAX_WRITES_PER_REQUEST} in one call. Nothing was sent."
            )
            raise MemoryServiceCheckpointTooLargeError(msg)
        body = {
            "checkpointNs": checkpoint_ns,
            "taskId": task_id,
            "taskPath": task_path,
            "writes": list(by_idx.values()),
        }
        size = len(json.dumps(body))
        if size > self._max_writes_request_bytes:
            msg = (
                f"put_writes for task {task_id!r} encodes to {size} bytes, over "
                f"max_writes_request_bytes ({self._max_writes_request_bytes}). Nothing was sent; "
                "keep large data out of graph state."
            )
            raise MemoryServiceCheckpointTooLargeError(msg)
        return _Request("POST", path, body=body)

    def _list_request(
        self,
        thread_id: str,
        checkpoint_ns: str | None,
        before: str | None,
        page_size: int,
        server_filter: dict[str, Any],
    ) -> _Request:
        params: dict[str, str] = {"limit": str(page_size)}
        if checkpoint_ns is not None:
            params["checkpointNs"] = checkpoint_ns
        if before:
            params["before"] = before
        if server_filter:
            params["metadata"] = json.dumps(server_filter, sort_keys=True)
        return _Request("GET", self._thread_path(thread_id), params=params)

    def _delete_request(self, thread_id: Any) -> _Request:
        return _Request("DELETE", self._thread_path(thread_id))

    # Response handling.

    def _tuple_from_response(
        self, data: dict[str, Any], config: RunnableConfig | None = None
    ) -> CheckpointTuple:
        thread_id = data["threadId"]
        checkpoint_ns = data.get("checkpointNs") or ""
        checkpoint_id = data["checkpointId"]
        parent_id = data.get("parentCheckpointId")
        raw_writes = sorted(
            data.get("pendingWrites") or [],
            key=lambda w: (w.get("taskPath") or "", w["taskId"], w["idx"]),
        )
        return CheckpointTuple(
            config=config
            or {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=self.serde.loads_typed(_decode_typed(data["checkpoint"])),
            metadata=self.serde.loads_typed(_decode_typed(data["metadata"])),
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=[
                (w["taskId"], w["channel"], self.serde.loads_typed(_decode_typed(w["value"])))
                for w in raw_writes
            ],
        )

    def _error(self, request: _Request, response: httpx.Response) -> MemoryServiceCheckpointError:
        detail = _error_detail(response)
        if response.status_code == 404 and _error_name(response) == CHECKPOINT_NOT_FOUND_ERROR:
            msg = (
                f"Memory Service checkpoint request {request.method} {request.path} failed: the "
                f"checkpoint does not exist ({CHECKPOINT_NOT_FOUND_ERROR}). Store it with put() "
                f"before put_writes(). Server detail: {detail}"
            )
            return MemoryServiceCheckpointNotFoundError(msg, status_code=404, detail=detail)
        if response.status_code == 413:
            server_detail = detail.strip() or None
            reason = server_detail or _TOO_LARGE_FALLBACK
            msg = (
                f"Memory Service checkpoint request {request.method} {request.path} was rejected "
                f"as too large: {reason}. The limits are the service's CHECKPOINT_MAX_BYTES and "
                "CHECKPOINT_MAX_REQUEST_BYTES settings; keep large data out of graph state."
            )
            return MemoryServiceCheckpointTooLargeError(msg, status_code=413, detail=server_detail)
        msg = (
            f"Memory Service checkpoint request {request.method} {request.path} failed with "
            f"HTTP {response.status_code}: {detail}"
        )
        return MemoryServiceCheckpointError(msg, status_code=response.status_code, detail=detail)

    def _result(self, request: _Request, response: httpx.Response) -> dict[str, Any] | None:
        if (
            request.missing_checkpoint_ok
            and response.status_code == 404
            and _error_name(response) == CHECKPOINT_NOT_FOUND_ERROR
        ):
            return None
        if response.is_error:
            raise self._error(request, response)
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    def _transport_error(
        self, request: _Request, exc: httpx.TransportError
    ) -> MemoryServiceCheckpointError:
        msg = f"Memory Service checkpoint request {request.method} {request.path} failed: {exc!r}"
        return MemoryServiceCheckpointError(msg)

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

    def _send(self, request: _Request) -> dict[str, Any] | None:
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

    async def _asend(self, request: _Request) -> dict[str, Any] | None:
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
                logger.debug("Could not close a Memory Service async client", exc_info=True)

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
        raise RuntimeError("MemoryServiceSaver.close() called in a running loop; use aclose().")

    async def aclose(self) -> None:
        """Close every HTTP client the saver created, sync and async."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None
        await self._close_async_clients(self._owned_async_clients())

    # BaseCheckpointSaver API.

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        data = self._send(self._get_request(config))
        if data is None:
            return None
        return self._tuple_from_response(data, config if _config_checkpoint_id(config) else None)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        data = await self._asend(self._get_request(config))
        if data is None:
            return None
        return self._tuple_from_response(data, config if _config_checkpoint_id(config) else None)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        request, next_config = self._put_request(config, checkpoint, metadata)
        self._send(request)
        return next_config

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        request, next_config = self._put_request(config, checkpoint, metadata)
        await self._asend(request)
        return next_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        request = self._put_writes_request(config, writes, task_id, task_path)
        if request is not None:
            self._send(request)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        request = self._put_writes_request(config, writes, task_id, task_path)
        if request is not None:
            await self._asend(request)

    def delete_thread(self, thread_id: str) -> None:
        """Delete every checkpoint and write of ``thread_id``.

        Deleting a thread that has no checkpoints succeeds (the service answers 204). A 404
        means the memory space is missing or not visible to the token, and raises
        :class:`MemoryServiceCheckpointError`.
        """
        self._send(self._delete_request(thread_id))

    async def adelete_thread(self, thread_id: str) -> None:
        """Async version of :meth:`delete_thread`."""
        await self._asend(self._delete_request(thread_id))

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        plan = _ListPlan.build(config, filter, before, limit)
        if plan.exhausted:
            return
        if plan.checkpoint_id:
            data = self._send(self._get_request(plan.config))
            if data is not None and plan.accept_single(tup := self._tuple_from_response(data)):
                yield tup
            return
        cursor = plan.before_id
        while True:
            page = self._send(plan.page_request(self, cursor)) or {}
            for item in page.get("items") or []:
                tup = self._tuple_from_response(item)
                if plan.accept(tup):
                    yield tup
                    if plan.exhausted:
                        return
            # Opaque cursor: passed back verbatim, and short pages do not mean the end.
            cursor = page.get("nextBefore")
            if not cursor:
                return

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        plan = _ListPlan.build(config, filter, before, limit)
        if plan.exhausted:
            return
        if plan.checkpoint_id:
            data = await self._asend(self._get_request(plan.config))
            if data is not None and plan.accept_single(tup := self._tuple_from_response(data)):
                yield tup
            return
        cursor = plan.before_id
        while True:
            page = await self._asend(plan.page_request(self, cursor)) or {}
            for item in page.get("items") or []:
                tup = self._tuple_from_response(item)
                if plan.accept(tup):
                    yield tup
                    if plan.exhausted:
                        return
            # Opaque cursor: passed back verbatim, and short pages do not mean the end.
            cursor = page.get("nextBefore")
            if not cursor:
                return

    def get_next_version(
        self,
        current: str | int | float | None,
        channel: ChannelProtocol[Any, Any, Any] | None,
    ) -> str:
        return next_channel_version(current)


@dataclass
class _ListPlan:
    """Client-side state for one ``list`` call: scope, paging and the filters the server skips."""

    config: RunnableConfig
    thread_id: str
    checkpoint_ns: str | None
    checkpoint_id: str | None
    before_id: str | None
    remaining: int | None
    filter: dict[str, Any]
    client_filter: dict[str, Any]
    server_filter: dict[str, Any]

    @classmethod
    def build(
        cls,
        config: RunnableConfig | None,
        filter: dict[str, Any] | None,
        before: RunnableConfig | None,
        limit: int | None,
    ) -> _ListPlan:
        configurable = (config or {}).get("configurable") or {}
        if config is None or configurable.get("thread_id") in (None, ""):
            msg = (
                "MemoryServiceSaver.list needs config['configurable']['thread_id']; the Memory "
                "Service lists checkpoints one thread at a time."
            )
            raise ValueError(msg)
        query = dict(filter or {})
        # Top-level JSON scalars go to the server; objects, lists and non-JSON values stay local.
        server_filter = {k: v for k, v in query.items() if _is_scalar_json(v)}
        return cls(
            config=config,
            thread_id=_thread_id(config),
            checkpoint_ns=_namespace(config, None),
            checkpoint_id=_config_checkpoint_id(config),
            before_id=_config_checkpoint_id(before) if before else None,
            remaining=limit,
            filter=query,
            client_filter={k: v for k, v in query.items() if k not in server_filter},
            server_filter=server_filter,
        )

    @property
    def exhausted(self) -> bool:
        return self.remaining is not None and self.remaining <= 0

    def page_request(self, saver: MemoryServiceSaver, cursor: str | None) -> _Request:
        if self.remaining is None or self.client_filter:
            page_size = MAX_PAGE_SIZE
        else:
            page_size = min(self.remaining, MAX_PAGE_SIZE)
        return saver._list_request(
            self.thread_id, self.checkpoint_ns, cursor, page_size, self.server_filter
        )

    def accept_single(self, tup: CheckpointTuple) -> bool:
        cid = str(tup.config["configurable"]["checkpoint_id"])
        if self.before_id and cid >= self.before_id:
            return False
        return _matches_filter(tup.metadata, self.filter)

    def accept(self, tup: CheckpointTuple) -> bool:
        cid = tup.config["configurable"]["checkpoint_id"]
        if self.before_id and cid >= self.before_id:
            return False
        if not _matches_filter(tup.metadata, self.client_filter):
            return False
        if self.remaining is not None:
            self.remaining -= 1
        return True
