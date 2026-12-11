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
"""In-memory fake of the memory sessions and events API, served through ``httpx.MockTransport``."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from urllib.parse import unquote

import httpx
from datarobot.application_utils.persistence import DRMemoryServiceClient

BASE_URL = "https://memory.example.test/api/v2"
SPACE_ID = "space-1"
TOKEN = "test-token"
MAX_PAGE = 100
MAX_BATCH_EVENTS = 200
MAX_EVENT_CHARS = 1_000_000
MAX_BATCH_CHARS = 20_000_000
MAX_EXTRA_FIELDS = 20
MAX_DEDUP_KEY = 72
EVENT_TYPES = {"message", "tool_output", "status", "reasoning"}

Injected = Callable[[httpx.Request], httpx.Response | None]


def _error(status: int, detail: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": detail})


@dataclass
class FakeSession:
    id: str
    dedup_key: str | None
    body: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    deleted: bool = False
    first_sequence: int = 0

    def next_sequence(self) -> int:
        # Like the service: max(sequence_id) + 1, so ids need not start at 0 and can be reused.
        if not self.events:
            return self.first_sequence
        return max(e["sequenceId"] for e in self.events) + 1

    def delete_event(self, sequence: int) -> None:
        self.events = [e for e in self.events if e["sequenceId"] != sequence]


@dataclass
class FakeMemorySessions:
    """Sessions with dedup keys (409 on conflict), soft delete, paged events, atomic batches."""

    space_id: str = SPACE_ID
    token: str = TOKEN
    # Non-zero, so nothing may assume sequence ids equal log positions.
    first_sequence: int = 1000
    # When set, session lists ignore the deduplicationKey filter, to test client-side matching.
    ignore_dedup_filter: bool = False
    sessions: dict[str, FakeSession] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    # Each entry runs before normal handling; return a response or raise to simulate failures.
    injected: list[Injected] = field(default_factory=list)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def memory_client(self, token: str = TOKEN) -> DRMemoryServiceClient:
        http = httpx.AsyncClient(transport=self.transport())
        return DRMemoryServiceClient(endpoint=BASE_URL, api_token=token, http_client=http)

    def live(self) -> list[FakeSession]:
        return [s for s in self.sessions.values() if not s.deleted]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.injected:
            injected = self.injected.pop(0)(request)
            if injected is not None:
                return injected
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return _error(401, "bad token")
        raw = request.url.raw_path.decode().split("?", 1)[0]
        prefix = "/api/v2/memory/"
        if not raw.startswith(prefix):
            return _error(404, "Not Found")
        parts = [unquote(p) for p in raw[len(prefix) :].strip("/").split("/")]
        if parts[0] != self.space_id:
            return _error(404, "Memory Space not found")
        return self._route(request, parts[1:])

    def _route(self, request: httpx.Request, parts: list[str]) -> httpx.Response:  # noqa: PLR0911
        method = request.method
        if not parts and method == "GET":
            return httpx.Response(200, json={"memorySpaceId": self.space_id})
        if parts == ["sessions"] and method == "POST":
            return self._create(json.loads(request.content))
        if parts == ["sessions"] and method == "GET":
            return self._list_sessions(request.url.params)
        if len(parts) < 2 or parts[0] != "sessions":
            return _error(404, "Not Found")
        session = self.sessions.get(parts[1])
        if session is None or session.deleted:
            return _error(404, "Session not found")
        rest = parts[2:]
        if not rest and method == "GET":
            return httpx.Response(200, json=self._session_json(session))
        if not rest and method == "DELETE":
            session.deleted = True
            return httpx.Response(204)
        if rest == ["events"] and method == "GET":
            return self._list_events(session, request.url.params)
        if rest == ["events", "batch"] and method == "POST":
            return self._batch(session, json.loads(request.content))
        return _error(405, "Method Not Allowed")

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        if not body.get("participants") or "lifecycleStrategies" not in body:
            return _error(422, "participants and lifecycleStrategies are required")
        key = body.get("deduplicationKey")
        if key is not None and not 1 <= len(key) <= MAX_DEDUP_KEY:
            return _error(422, "deduplicationKey length")
        for existing in self.live():
            if key is not None and existing.dedup_key == key:
                return httpx.Response(
                    409,
                    json={
                        "errorName": "SessionDeduplicationConflict",
                        "detail": "exists",
                        "deduplicationKey": key,
                        "existingSessionId": existing.id,
                    },
                )
        session = FakeSession(
            id=str(uuid.uuid4()), dedup_key=key, body=body, first_sequence=self.first_sequence
        )
        self.sessions[session.id] = session
        return httpx.Response(201, json=self._session_json(session))

    def _session_json(self, session: FakeSession) -> dict[str, Any]:
        return {
            "id": session.id,
            "participants": session.body["participants"],
            "deduplicationKey": session.dedup_key,
            "description": session.body.get("description"),
            "createdAt": "2026-01-01T00:00:00Z",
        }

    def _list_sessions(self, params: httpx.QueryParams) -> httpx.Response:
        offset = int(params.get("offset", "0"))
        limit = int(params.get("limit", "100"))
        if not 0 < limit <= MAX_PAGE or offset < 0:
            return _error(422, "offset or limit")
        key = None if self.ignore_dedup_filter else params.get("deduplicationKey")
        found = [s for s in self.live() if key is None or s.dedup_key == key]
        items = [self._session_json(s) for s in found[offset : offset + limit]]
        return httpx.Response(
            200, json={"items": items, "offset": offset, "limit": limit, "total": len(found)}
        )

    def _list_events(self, session: FakeSession, params: httpx.QueryParams) -> httpx.Response:
        offset = int(params.get("offset", "0"))
        limit = int(params.get("limit", "100"))
        if not 0 < limit <= MAX_PAGE:
            return _error(422, "limit")
        page = session.events[offset : offset + limit]
        return httpx.Response(
            200,
            json={"items": page, "offset": offset, "limit": limit, "total": len(session.events)},
        )

    def _batch(self, session: FakeSession, body: dict[str, Any]) -> httpx.Response:  # noqa: PLR0911
        events = body.get("events") or []
        if not 1 <= len(events) <= MAX_BATCH_EVENTS:
            return _error(422, "a batch holds 1 to 200 events")
        total = 0
        for event in events:
            content = (event.get("body") or {}).get("content")
            if not isinstance(content, str) or not content:
                return _error(422, "content required")
            # Stricter than the service: the whole serialized body must fit the content limit.
            if len(json.dumps(event["body"])) > MAX_EVENT_CHARS:
                return _error(422, "event body too long")
            if event.get("type", "message") not in EVENT_TYPES:
                return _error(422, "event type")
            if event.get("type", "message") == "message" and len(content) > 100_000:
                return _error(422, "message content length")
            if len(event["body"]) - 1 > MAX_EXTRA_FIELDS:
                return _error(422, "too many extra fields")
            total += len(content)
        if total > MAX_BATCH_CHARS:
            return _error(422, "batch content too long")
        stored = []
        for event in events:
            item = {
                "body": event["body"],
                "eventType": event.get("type", "message"),
                "emitterType": event["emitter"]["type"],
                "emitterId": event["emitter"].get("id"),
                "sequenceId": session.next_sequence(),
                "createdAt": "2026-01-01T00:00:00Z",
            }
            session.events.append(item)
            stored.append(item)
        return httpx.Response(201, json={"items": stored})
