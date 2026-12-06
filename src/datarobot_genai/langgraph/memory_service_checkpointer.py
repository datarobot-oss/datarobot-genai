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
import os
import random
import time
from collections.abc import AsyncIterator
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from urllib.parse import quote

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import WRITES_IDX_MAP
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.base import ChannelProtocol
from langgraph.checkpoint.base import ChannelVersions
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.base import CheckpointMetadata
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.base import SerializerProtocol
from langgraph.checkpoint.base import get_checkpoint_id
from langgraph.checkpoint.base import get_checkpoint_metadata

ENDPOINT_ENV = "DATAROBOT_ENDPOINT"
API_TOKEN_ENV = "DATAROBOT_API_TOKEN"
MEMORY_SPACE_ID_ENV = "AGENT_MEMORY_SPACE_ID"

# Gateway mount of the Memory Service under the DataRobot API endpoint.
DEFAULT_BASE_PATH = "memory"
# Server-side cap on ``limit`` for list requests.
MAX_PAGE_SIZE = 100
# Server-side cap on writes in one request; larger batches are split.
MAX_WRITES_PER_REQUEST = 1000
# Client budget for the encoded writes in one request, below the server's request size cap.
DEFAULT_MAX_WRITES_REQUEST_BYTES = 8 * 1024 * 1024
# Error name the service returns when writes target a checkpoint that does not exist.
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
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRY_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.ProxyError,
)
_MAX_BACKOFF_SECONDS = 30.0
_MAX_ERROR_DETAIL_CHARS = 500
_TOO_LARGE_FALLBACK = "payload exceeds the memory service's checkpoint size limit"


class MemoryServiceCheckpointError(RuntimeError):
    """A Memory Service checkpoint request failed.

    ``status_code`` is the HTTP status of the last response, or ``None`` when no response
    arrived (timeout or connection error after all retries).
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
    """The service rejected a checkpoint, write or metadata over its size limit (HTTP 413)."""


class MemoryServiceCheckpointNotFoundError(MemoryServiceCheckpointError):
    """Writes targeted a checkpoint the service does not have (HTTP 404 ``CheckpointNotFound``)."""


@dataclass(frozen=True)
class _Request:
    method: str
    path: str
    params: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    not_found_ok: bool = False


def _check_length(value: str, name: str, max_length: int) -> str:
    if len(value) > max_length:
        msg = f"{name} is {len(value)} characters; the Memory Service allows at most {max_length}."
        raise ValueError(msg)
    return value


def _segment(value: str, name: str, max_length: int | None = None) -> str:
    if not value:
        msg = f"{name} must be a non-empty string."
        raise ValueError(msg)
    if max_length is not None:
        _check_length(value, name, max_length)
        # The service cannot route a path segment holding "/", even percent-encoded.
        if "/" in value:
            msg = f"{name} {value!r} contains '/', which the Memory Service cannot address."
            raise ValueError(msg)
    return quote(value, safe="")


def _checkpoint_segment(checkpoint_id: str) -> str:
    if checkpoint_id == RESERVED_CHECKPOINT_ID:
        msg = f"checkpoint_id {checkpoint_id!r} is reserved by the Memory Service."
        raise ValueError(msg)
    return _segment(checkpoint_id, "checkpoint_id", MAX_CHECKPOINT_ID_LENGTH)


def _namespace(config: RunnableConfig, default: str | None = "") -> str | None:
    ns = config["configurable"].get("checkpoint_ns", default)
    return None if ns is None else _check_length(ns, "checkpoint_ns", MAX_CHECKPOINT_NS_LENGTH)


def _encode_typed(typed: tuple[str, bytes]) -> dict[str, str]:
    return {"type": typed[0], "data": base64.b64encode(typed[1]).decode("ascii")}


def _decode_typed(payload: dict[str, Any]) -> tuple[str, bytes]:
    return payload["type"], base64.b64decode(payload["data"])


def _is_json_value(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def _json_metadata(metadata: CheckpointMetadata) -> dict[str, Any]:
    return {k: v for k, v in metadata.items() if _is_json_value(v)}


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


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _chunk_writes(writes: list[dict[str, Any]], max_bytes: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for write in writes:
        size = len(json.dumps(write))
        if current and (len(current) >= MAX_WRITES_PER_REQUEST or current_bytes + size > max_bytes):
            chunks.append(current)
            current, current_bytes = [], 0
        # A single write over the budget still goes alone; the service answers 413 if it must.
        current.append(write)
        current_bytes += size
    if current:
        chunks.append(current)
    return chunks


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
      ``checkpoint_id``. Payloads are opaque to the service and limited in size by it.
    - ``put_writes`` sends each write with its index. Regular writes use their position in
      the batch; LangGraph's special channels use the negative index from ``WRITES_IDX_MAP``.
      The service keeps the first value for a non-negative index and overwrites on a negative
      one, the same rule as LangGraph's in-memory saver.
    - ``list`` needs a ``thread_id`` because the API lists one thread at a time.
    - ``list(filter=...)`` uses JSON containment on the server, like LangGraph's Postgres saver:
      a nested object or list in the filter matches when the stored value contains it.
    - Large ``put_writes`` batches are sent in several requests, in order: at most 1000 writes
      and ``max_writes_request_bytes`` of encoded writes per request.
    - ``list`` follows the service's opaque ``nextBefore`` cursor until it is null or ``limit``
      is reached; pages may be shorter than ``limit``.
    - IDs are checked before sending: ``thread_id`` and ``checkpoint_id`` cannot contain ``/``,
      ``checkpoint_id`` cannot be ``latest``, and the service's length bounds apply.

    **Errors**

    Timeouts, connection errors, HTTP 429 and HTTP 5xx are retried with exponential backoff
    (every request is idempotent). Any other error raises :class:`MemoryServiceCheckpointError`;
    HTTP 413 (over the service's ``CHECKPOINT_MAX_BYTES`` or ``CHECKPOINT_MAX_REQUEST_BYTES``)
    raises :class:`MemoryServiceCheckpointTooLargeError`, and writes to a checkpoint the service
    does not have raise :class:`MemoryServiceCheckpointNotFoundError`.
    A missing checkpoint on ``get_tuple`` returns ``None``.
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
    ) -> None:
        """Initialize the saver.

        :param endpoint: DataRobot API endpoint, for example ``https://app.datarobot.com/api/v2``.
        :param api_token: DataRobot API token.
        :param memory_space_id: existing memory space that holds the checkpoints.
        :param base_path: Memory Service mount under ``endpoint``; defaults to ``memory``.
        :param serde: optional serializer; defaults to LangGraph's.
        :param timeout: per-request timeout in seconds for clients the saver creates.
        :param max_retries: retries after the first attempt for retryable failures.
        :param backoff_factor: first backoff in seconds; doubles each retry, with jitter.
        :param max_writes_request_bytes: budget for the encoded writes in one ``put_writes``
            request; larger batches are split. Keep it below the service's
            ``CHECKPOINT_MAX_REQUEST_BYTES``.
        :param client: optional ``httpx.Client`` for sync calls; the caller owns it.
        :param async_client: optional ``httpx.AsyncClient`` for async calls; the caller owns it.
        :raises ValueError: if ``endpoint``, ``api_token`` or ``memory_space_id`` is empty.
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
        super().__init__(serde=serde)
        self.base_url = f"{endpoint.rstrip('/')}/{base_path.strip('/')}"
        self.memory_space_id = memory_space_id
        self._space_path = _segment(memory_space_id, "memory_space_id")
        self._headers = {
            "Authorization": f"Bearer {api_token}",
            "Accept": "application/json",
        }
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_factor = backoff_factor
        self._max_writes_request_bytes = max_writes_request_bytes
        self._client = client
        self._owns_client = client is None
        self._async_client = async_client
        self._owns_async_client = async_client is None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None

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

    def _thread_path(self, thread_id: str) -> str:
        segment = _segment(thread_id, "thread_id", MAX_THREAD_ID_LENGTH)
        return f"{self._space_path}/checkpoints/{segment}/"

    def _checkpoint_path(self, thread_id: str, checkpoint_id: str) -> str:
        return f"{self._thread_path(thread_id)}{_checkpoint_segment(checkpoint_id)}/"

    def _get_request(self, config: RunnableConfig) -> _Request:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns = _namespace(config) or ""
        checkpoint_id = get_checkpoint_id(config)
        if checkpoint_id:
            path = self._checkpoint_path(thread_id, checkpoint_id)
        else:
            path = f"{self._thread_path(thread_id)}latest/"
        return _Request("GET", path, params={"checkpointNs": checkpoint_ns}, not_found_ok=True)

    def _put_request(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
    ) -> tuple[_Request, RunnableConfig]:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns = _namespace(config) or ""
        full_metadata = get_checkpoint_metadata(config, metadata)
        body = {
            "checkpointNs": checkpoint_ns,
            "parentCheckpointId": config["configurable"].get("checkpoint_id"),
            "checkpoint": _encode_typed(self.serde.dumps_typed(checkpoint)),
            "metadata": _encode_typed(self.serde.dumps_typed(full_metadata)),
            "metadataJson": _json_metadata(full_metadata),
        }
        request = _Request("PUT", self._checkpoint_path(thread_id, checkpoint["id"]), body=body)
        next_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }
        return request, next_config

    def _put_writes_request(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> list[_Request]:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns = _namespace(config) or ""
        checkpoint_id: str = config["configurable"]["checkpoint_id"]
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
        # Deduped over the whole batch first, so no chunk repeats an idx.
        return [
            _Request(
                "POST",
                path,
                body={
                    "checkpointNs": checkpoint_ns,
                    "taskId": task_id,
                    "taskPath": task_path,
                    "writes": chunk,
                },
            )
            for chunk in _chunk_writes(list(by_idx.values()), self._max_writes_request_bytes)
        ]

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

    def _delete_request(self, thread_id: str) -> _Request:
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
        if response.status_code == 404 and CHECKPOINT_NOT_FOUND_ERROR in response.text:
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
        if response.status_code == 404 and request.not_found_ok:
            return None
        if response.is_error:
            raise self._error(request, response)
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    def _backoff(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None and (retry_after := _retry_after_seconds(response)) is not None:
            return min(retry_after, _MAX_BACKOFF_SECONDS)
        delay = self._backoff_factor * (2**attempt)
        return min(delay + random.uniform(0, delay / 2), _MAX_BACKOFF_SECONDS)

    def _give_up(
        self, request: _Request, response: httpx.Response | None, exc: Exception | None
    ) -> MemoryServiceCheckpointError:
        if response is not None:
            return self._error(request, response)
        msg = (
            f"Memory Service checkpoint request {request.method} {request.path} failed after "
            f"{self._max_retries + 1} attempts: {exc!r}"
        )
        return MemoryServiceCheckpointError(msg)

    # Transport.

    def _sync_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._async_client is None or (
            self._owns_async_client and self._async_client_loop is not loop
        ):
            # An httpx.AsyncClient pool is bound to the loop that opened it.
            self._async_client = httpx.AsyncClient(timeout=self._timeout)
            self._async_client_loop = loop
        return self._async_client

    def _send(self, request: _Request) -> dict[str, Any] | None:
        client = self._sync_client()
        url = f"{self.base_url}/{request.path}"
        for attempt in range(self._max_retries + 1):
            response: httpx.Response | None = None
            error: Exception | None = None
            try:
                response = client.request(
                    request.method,
                    url,
                    params=request.params or None,
                    json=request.body,
                    headers=self._headers,
                )
            except _RETRY_EXCEPTIONS as exc:
                error = exc
            if response is not None and response.status_code not in _RETRY_STATUSES:
                return self._result(request, response)
            if attempt == self._max_retries:
                raise self._give_up(request, response, error) from error
            time.sleep(self._backoff(attempt, response))
        raise AssertionError("unreachable")

    async def _asend(self, request: _Request) -> dict[str, Any] | None:
        client = self._get_async_client()
        url = f"{self.base_url}/{request.path}"
        for attempt in range(self._max_retries + 1):
            response: httpx.Response | None = None
            error: Exception | None = None
            try:
                response = await client.request(
                    request.method,
                    url,
                    params=request.params or None,
                    json=request.body,
                    headers=self._headers,
                )
            except _RETRY_EXCEPTIONS as exc:
                error = exc
            if response is not None and response.status_code not in _RETRY_STATUSES:
                return self._result(request, response)
            if attempt == self._max_retries:
                raise self._give_up(request, response, error) from error
            await asyncio.sleep(self._backoff(attempt, response))
        raise AssertionError("unreachable")

    def close(self) -> None:
        """Close the sync HTTP client if the saver created it."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        """Close the async HTTP client if the saver created it."""
        if self._owns_async_client and self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
            self._async_client_loop = None

    # BaseCheckpointSaver API.

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        data = self._send(self._get_request(config))
        if data is None:
            return None
        return self._tuple_from_response(data, config if get_checkpoint_id(config) else None)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        data = await self._asend(self._get_request(config))
        if data is None:
            return None
        return self._tuple_from_response(data, config if get_checkpoint_id(config) else None)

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
        for request in self._put_writes_request(config, writes, task_id, task_path):
            self._send(request)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        for request in self._put_writes_request(config, writes, task_id, task_path):
            await self._asend(request)

    def delete_thread(self, thread_id: str) -> None:
        self._send(self._delete_request(thread_id))

    async def adelete_thread(self, thread_id: str) -> None:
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
        cursor = plan.before_id
        while True:
            page_size = plan.page_size()
            request = self._list_request(
                plan.thread_id, plan.checkpoint_ns, cursor, page_size, plan.server_filter
            )
            page = self._send(request) or {}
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
        cursor = plan.before_id
        while True:
            page_size = plan.page_size()
            request = self._list_request(
                plan.thread_id, plan.checkpoint_ns, cursor, page_size, plan.server_filter
            )
            page = await self._asend(request) or {}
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
        if current is None:
            current_v = 0
        elif isinstance(current, (int, float)):
            current_v = int(current)
        else:
            current_v = int(str(current).split(".")[0])
        return f"{current_v + 1:032}.{random.randrange(10**16):016d}"


@dataclass
class _ListPlan:
    """Client-side state for one ``list`` call: scope, paging and the filters the server skips."""

    thread_id: str
    checkpoint_ns: str | None
    checkpoint_id: str | None
    before_id: str | None
    remaining: int | None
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
        if not config or not config.get("configurable", {}).get("thread_id"):
            msg = (
                "MemoryServiceSaver.list needs config['configurable']['thread_id']; the Memory "
                "Service lists checkpoints one thread at a time."
            )
            raise ValueError(msg)
        query = filter or {}
        # JSON values go to the server (containment); others cannot be sent, so the client compares.
        server_filter = {k: v for k, v in query.items() if _is_json_value(v)}
        return cls(
            thread_id=config["configurable"]["thread_id"],
            checkpoint_ns=_namespace(config, None),
            checkpoint_id=get_checkpoint_id(config),
            before_id=get_checkpoint_id(before) if before else None,
            remaining=limit,
            client_filter={k: v for k, v in query.items() if k not in server_filter},
            server_filter=server_filter,
        )

    @property
    def exhausted(self) -> bool:
        return self.remaining is not None and self.remaining <= 0

    def page_size(self) -> int:
        if self.remaining is None or self.checkpoint_id or self.client_filter:
            return MAX_PAGE_SIZE
        return min(self.remaining, MAX_PAGE_SIZE)

    def accept(self, tup: CheckpointTuple) -> bool:
        cid = tup.config["configurable"]["checkpoint_id"]
        if self.checkpoint_id and cid != self.checkpoint_id:
            return False
        if self.before_id and cid >= self.before_id:
            return False
        if not _matches_filter(tup.metadata, self.client_filter):
            return False
        if self.remaining is not None:
            self.remaining -= 1
        return True
