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
"""In-memory fake of the Memory Service checkpoint API, served through ``httpx.MockTransport``."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from urllib.parse import unquote

import httpx

BASE_URL = "https://memory.example.test/api/v2"
SPACE_ID = "space-1"
TOKEN = "test-token"

Injected = Callable[[httpx.Request], httpx.Response | None]

MAX_WRITES = 1000
LENGTH_LIMITS = {
    "threadId": 512,
    "checkpointId": 256,
    "checkpointNs": 1024,
    "taskId": 256,
    "taskPath": 1024,
    "channel": 512,
}


def _contains(stored: Any, query: Any) -> bool:
    """JSONB ``@>`` for the cases the saver produces: objects, arrays and scalars."""
    if isinstance(query, dict):
        return isinstance(stored, dict) and all(
            k in stored and _contains(stored[k], v) for k, v in query.items()
        )
    if isinstance(query, list):
        return isinstance(stored, list) and all(any(_contains(s, q) for s in stored) for q in query)
    # JSONB keeps booleans and numbers apart, unlike Python's True == 1.
    if isinstance(stored, bool) or isinstance(query, bool):
        return type(stored) is type(query) and stored == query
    return bool(stored == query)


PUT_FIELDS = {"checkpointNs", "parentCheckpointId", "checkpoint", "metadata", "metadataJson"}
WRITES_FIELDS = {"checkpointNs", "taskId", "taskPath", "writes"}
WRITE_FIELDS = {"idx", "channel", "value"}
TYPED_FIELDS = {"type", "data"}
LIST_PARAMS = {"checkpointNs", "before", "limit", "metadata"}
GET_PARAMS = {"checkpointNs"}
CURSOR_PREFIX = "cur."


def _encode_cursor(checkpoint_id: str, ns: str) -> str:
    raw = json.dumps([checkpoint_id, ns]).encode()
    return CURSOR_PREFIX + base64.urlsafe_b64encode(raw).decode()


def _decode_cursor(value: str) -> tuple[str, str] | None:
    if not value.startswith(CURSOR_PREFIX):
        return None
    try:
        checkpoint_id, ns = json.loads(base64.urlsafe_b64decode(value[len(CURSOR_PREFIX) :]))
    except (ValueError, binascii.Error):
        return None
    return checkpoint_id, ns


def _strict_base64(payload: dict[str, Any]) -> bool:
    data = payload["data"]
    try:
        decoded = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return False
    return base64.b64encode(decoded).decode() == data


def _unknown_fields(body: dict[str, Any], allowed: set[str]) -> set[str]:
    return set(body) - allowed


def _checkpoint_not_found() -> httpx.Response:
    detail = {"error": "CheckpointNotFound", "message": "checkpoint not found"}
    return httpx.Response(404, json={"detail": detail})


def _unprocessable(detail: str) -> httpx.Response:
    return httpx.Response(422, json={"detail": detail})


def _too_long(fields: dict[str, Any]) -> str | None:
    for name, value in fields.items():
        if isinstance(value, str) and len(value) > LENGTH_LIMITS[name]:
            return f"{name} too long"
    return None


@dataclass
class FakeMemoryService:
    """Implements the contract: upserts, latest, paging, first-write-wins writes, delete."""

    space_id: str = SPACE_ID
    token: str = TOKEN
    max_limit: int = 100
    max_bytes: int = 10 * 1024 * 1024
    too_large_detail: str = "checkpoint is 4100 bytes; the limit is 2048 bytes"
    max_request_bytes: int = 10 * 1024 * 1024
    # When set, a list page stops once its items exceed this many bytes, like the service.
    max_page_bytes: int | None = None
    checkpoints: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    writes: dict[tuple[str, str, str, str, int], dict[str, Any]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    # Each entry runs before normal handling; return a response or raise to simulate failures.
    injected: list[Injected] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport())

    def async_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport())

    def handle(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911
        self.requests.append(request)
        if self.injected:
            injected = self.injected.pop(0)(request)
            if injected is not None:
                return injected
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"detail": "bad token"})
        raw = request.url.raw_path.decode().split("?", 1)[0]
        prefix = "/api/v2/memory/"
        if not raw.startswith(prefix):
            return httpx.Response(404, json={"detail": "no route"})
        parts = [unquote(p) for p in raw[len(prefix) :].strip("/").split("/")]
        if parts[0] != self.space_id:
            return httpx.Response(404, json={"detail": "memory space not found"})
        if len(parts) < 3 or parts[1] != "checkpoints":
            return httpx.Response(404, json={"detail": "no route"})
        thread_id = parts[2]
        rest = parts[3:]
        if (detail := _too_long({"threadId": thread_id})) or (
            rest and (detail := _too_long({"checkpointId": rest[0]}))
        ):
            return _unprocessable(detail)
        method = request.method
        params = request.url.params
        if method in {"PUT", "POST"} and len(request.content) > self.max_request_bytes:
            detail = "request body exceeds CHECKPOINT_MAX_REQUEST_BYTES"
            return httpx.Response(413, json={"detail": detail})
        allowed_params = LIST_PARAMS if not rest else GET_PARAMS
        if method == "GET" and (extra := set(params) - allowed_params):
            return _unprocessable(f"unknown query parameters {sorted(extra)}")
        if not rest and method == "GET":
            return self._list(thread_id, params)
        if not rest and method == "DELETE":
            return self._delete(thread_id)
        if len(rest) == 1 and method == "PUT":
            return self._put(thread_id, rest[0], json.loads(request.content))
        if len(rest) == 1 and method == "GET":
            return self._get(thread_id, rest[0], params.get("checkpointNs", ""))
        if len(rest) == 2 and rest[1] == "writes" and method == "POST":
            return self._put_writes(thread_id, rest[0], json.loads(request.content))
        return httpx.Response(405, json={"detail": "method not allowed"})

    def _oversized(self, *payloads: dict[str, Any]) -> bool:
        return any(len(base64.b64decode(p["data"])) > self.max_bytes for p in payloads)

    def _invalid_payloads(self, *payloads: dict[str, Any]) -> str | None:
        for payload in payloads:
            if extra := _unknown_fields(payload, TYPED_FIELDS):
                return f"unknown fields {sorted(extra)}"
            if not _strict_base64(payload):
                return "data is not standard padded base64"
        return None

    def _put(self, thread_id: str, checkpoint_id: str, body: dict[str, Any]) -> httpx.Response:
        if extra := _unknown_fields(body, PUT_FIELDS):
            return _unprocessable(f"unknown fields {sorted(extra)}")
        if detail := self._invalid_payloads(body["checkpoint"], body["metadata"]):
            return _unprocessable(detail)
        ns = body["checkpointNs"]
        if checkpoint_id == "latest":
            return _unprocessable("checkpoint id 'latest' is reserved")
        if detail := _too_long({"checkpointNs": ns}):
            return _unprocessable(detail)
        meta_size = len(json.dumps(body["metadataJson"]).encode())
        if meta_size > self.max_bytes or self._oversized(body["checkpoint"], body["metadata"]):
            return httpx.Response(413, json={"detail": self.too_large_detail})
        self.checkpoints[(thread_id, ns, checkpoint_id)] = {**body, "checkpointId": checkpoint_id}
        return httpx.Response(
            200, json={"threadId": thread_id, "checkpointNs": ns, "checkpointId": checkpoint_id}
        )

    def _response(self, thread_id: str, ns: str, checkpoint_id: str) -> dict[str, Any]:
        stored = self.checkpoints[(thread_id, ns, checkpoint_id)]
        pending = [
            {
                "taskId": w["taskId"],
                "taskPath": w["taskPath"],
                "idx": w["idx"],
                "channel": w["channel"],
                "value": w["value"],
            }
            for (t, n, c, _task, _idx), w in self.writes.items()
            if (t, n, c) == (thread_id, ns, checkpoint_id)
        ]
        return {
            "threadId": thread_id,
            "checkpointNs": ns,
            "checkpointId": checkpoint_id,
            "parentCheckpointId": stored["parentCheckpointId"],
            "checkpoint": stored["checkpoint"],
            "metadata": stored["metadata"],
            "metadataJson": stored["metadataJson"],
            "pendingWrites": pending,
            "createdAt": "2026-01-01T00:00:00Z",
        }

    def _get(self, thread_id: str, checkpoint_id: str, ns: str) -> httpx.Response:
        if checkpoint_id == "latest":
            ids = [c for (t, n, c) in self.checkpoints if t == thread_id and n == ns]
            if not ids:
                return _checkpoint_not_found()
            checkpoint_id = max(ids)
        if (thread_id, ns, checkpoint_id) not in self.checkpoints:
            return _checkpoint_not_found()
        return httpx.Response(200, json=self._response(thread_id, ns, checkpoint_id))

    def _list(self, thread_id: str, params: httpx.QueryParams) -> httpx.Response:
        limit = int(params.get("limit", "10"))
        if limit > self.max_limit:
            return httpx.Response(422, json={"detail": "limit too large"})
        ns = params.get("checkpointNs")
        before = params.get("before")
        cursor = _decode_cursor(before) if before else None
        meta_filter = json.loads(params["metadata"]) if "metadata" in params else {}
        keys = sorted(
            (
                k
                for k in self.checkpoints
                if k[0] == thread_id
                and (ns is None or k[1] == ns)
                and (
                    before is None
                    or (cursor is not None and (k[2], k[1]) < cursor)
                    or (cursor is None and k[2] < before)
                )
                and _contains(self.checkpoints[k]["metadataJson"] or {}, meta_filter)
            ),
            key=lambda k: (k[2], k[1]),
            reverse=True,
        )
        page: list[tuple[str, str, str]] = []
        page_bytes = 0
        for k in keys[:limit]:
            size = len(json.dumps(self._response(*k)))
            if page and self.max_page_bytes is not None and page_bytes + size > self.max_page_bytes:
                break
            page.append(k)
            page_bytes += size
        next_before = _encode_cursor(page[-1][2], page[-1][1]) if len(keys) > len(page) else None
        return httpx.Response(
            200,
            json={
                "items": [self._response(*k) for k in page],
                "limit": limit,
                "nextBefore": next_before,
            },
        )

    def _writes_unprocessable(self, body: dict[str, Any]) -> str | None:
        writes = body["writes"]
        if extra := _unknown_fields(body, WRITES_FIELDS) or next(
            (e for w in writes if (e := _unknown_fields(w, WRITE_FIELDS))), None
        ):
            return f"unknown fields {sorted(extra)}"
        fields = {"checkpointNs": body["checkpointNs"], "taskId": body["taskId"]}
        fields["taskPath"] = body["taskPath"]
        if len(writes) > MAX_WRITES:
            return "too many writes"
        if len({w["idx"] for w in writes}) != len(writes):
            return "duplicate idx in one request"
        return (
            self._invalid_payloads(*(w["value"] for w in writes))
            or _too_long(fields)
            or next((d for w in writes if (d := _too_long({"channel": w["channel"]}))), None)
        )

    def _put_writes(
        self, thread_id: str, checkpoint_id: str, body: dict[str, Any]
    ) -> httpx.Response:
        if detail := self._writes_unprocessable(body):
            return _unprocessable(detail)
        ns = body["checkpointNs"]
        if self._oversized(*(w["value"] for w in body["writes"])):
            return httpx.Response(413, json={"detail": self.too_large_detail})
        if (thread_id, ns, checkpoint_id) not in self.checkpoints:
            return _checkpoint_not_found()
        for w in body["writes"]:
            key = (thread_id, ns, checkpoint_id, body["taskId"], w["idx"])
            if w["idx"] >= 0 and key in self.writes:
                continue
            self.writes[key] = {**w, "taskId": body["taskId"], "taskPath": body["taskPath"]}
        return httpx.Response(204)

    def _delete(self, thread_id: str) -> httpx.Response:
        for k in [k for k in self.checkpoints if k[0] == thread_id]:
            del self.checkpoints[k]
        for k in [k for k in self.writes if k[0] == thread_id]:
            del self.writes[k]
        return httpx.Response(204)
