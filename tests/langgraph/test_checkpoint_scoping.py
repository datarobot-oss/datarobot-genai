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
"""Caller-scoped thread ids and run-scoped log reads for durable LangGraph checkpoints."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import pytest
from ag_ui.core import EventType
from ag_ui.core import RunAgentInput
from ag_ui.core import UserMessage
from langchain_core.messages import AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import START
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph

from datarobot_genai.core.utils.auth import AuthContextHeaderHandler
from datarobot_genai.langgraph.agent import LangGraphAgent
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointConfig
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver
from tests.langgraph.fake_memory_sessions import SPACE_ID
from tests.langgraph.fake_memory_sessions import FakeMemorySessions


class _EchoAgent(LangGraphAgent):
    @cached_property
    def workflow(self) -> StateGraph[MessagesState]:
        def reply(state: MessagesState) -> dict[str, Any]:
            return {"messages": [AIMessageChunk(content=f"turn {len(state['messages'])}")]}

        graph = StateGraph(MessagesState)
        graph.add_node("reply", reply)
        graph.add_edge(START, "reply")
        return graph

    @property
    def prompt_template(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages([("user", "{topic}")])

    @property
    def langgraph_config(self) -> dict[str, Any]:
        return {}


def _input(thread_id: str, text: str) -> RunAgentInput:
    return RunAgentInput(
        thread_id=thread_id,
        run_id=f"run-{text}",
        messages=[UserMessage(id=f"m-{text}", content=text)],
        tools=[],
        context=[],
        state={},
        forwarded_props={},
    )


@pytest.fixture
def fake() -> FakeMemorySessions:
    return FakeMemorySessions()


def _saver(fake: FakeMemorySessions) -> MemorySessionsCheckpointSaver:
    config = MemorySessionsCheckpointConfig(agent_memory_space_id=SPACE_ID)
    return MemorySessionsCheckpointSaver(config, client=fake.memory_client())


async def _turn(saver: Any, user: str, thread_id: str, text: str) -> tuple[str, int]:
    agent = _EchoAgent(checkpointer=saver, forwarded_headers={"X-DataRobot-User-Id": user})
    run_input = _input(thread_id, text)
    events = [e async for e, _, _ in agent.invoke(run_input)]
    started = next(e for e in events if e.type == EventType.RUN_STARTED)
    state = await saver.aget_tuple(agent.build_langgraph_runnable_config(run_input))
    return started.thread_id, len(state.checkpoint["channel_values"]["messages"])


async def test_callers_with_the_same_thread_id_get_separate_state(
    fake: FakeMemorySessions,
) -> None:
    # GIVEN one durable store and two callers using the same public thread id
    saver = _saver(fake)

    # WHEN alice takes two turns and bob one
    alice_first = await _turn(saver, "alice", "shared", "a1")
    alice_second = await _turn(_saver(fake), "alice", "shared", "a2")
    bob_first = await _turn(saver, "bob", "shared", "b1")

    # THEN events keep the public id, alice resumes her own state and bob starts fresh
    assert alice_first == ("shared", 2)
    assert alice_second == ("shared", 4)
    assert bob_first == ("shared", 2)
    assert len(fake.live()) == 2


def test_graph_thread_id_scopes_only_known_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    # GIVEN a signed authorization context for two users and an unsigned gateway header
    monkeypatch.setenv("SESSION_SECRET_KEY", "test-secret-key-for-signing-contexts-0123")
    handler = AuthContextHeaderHandler()

    def _agent(headers: dict[str, str], checkpointer: Any = object()) -> _EchoAgent:
        return _EchoAgent(checkpointer=checkpointer, forwarded_headers=headers)

    signed_u1 = handler.get_header({"user": {"id": "u1", "email": "u1@x"}, "identities": []})
    signed_u2 = handler.get_header({"user": {"id": "u2", "email": "u2@x"}, "identities": []})

    # WHEN thread ids are derived, THEN callers are scoped and everything else is unchanged
    assert _agent(signed_u1).graph_thread_id("t") == _agent(signed_u1).graph_thread_id("t")
    assert _agent(signed_u1).graph_thread_id("t") != _agent(signed_u2).graph_thread_id("t")
    assert _agent({"x-datarobot-user-id": "u1"}).graph_thread_id("t") != "t"
    assert _agent({}).graph_thread_id("t") == "t"
    assert _agent(signed_u1, checkpointer=None).graph_thread_id("t") == "t"
    with pytest.raises(PermissionError):
        _agent({"X-DataRobot-Authorization-Context": "forged"}).graph_thread_id("t")


async def test_reads_in_one_run_scope_list_the_log_once(fake: FakeMemorySessions) -> None:
    # GIVEN a stored thread and a saver that has not read it yet
    config = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    await _saver(fake).aput(config, empty_checkpoint(), {"step": 0}, {})
    saver = _saver(fake)
    fake.requests.clear()

    def _list_calls() -> int:
        return sum(
            1 for r in fake.requests if r.method == "GET" and r.url.path.endswith("/events/")
        )

    # WHEN it reads five times in one run, appends, reads again, then reads in a new run
    with saver.run_scope():
        for _ in range(5):
            assert await saver.aget_tuple(config) is not None
        in_run = _list_calls()
        newer = await saver.aput(config, empty_checkpoint(), {"step": 1}, {})
        latest = await saver.aget_tuple(config)
        after_append = _list_calls()
    with saver.run_scope():
        await saver.aget_tuple(config)

    # THEN the run listed once, its own append needed no extra list, and the new run listed again
    assert in_run == 1
    assert after_append == 1
    assert latest is not None
    assert latest.config["configurable"]["checkpoint_id"] == newer["configurable"]["checkpoint_id"]
    assert _list_calls() == 2


async def test_an_agent_run_lists_the_log_once(fake: FakeMemorySessions) -> None:
    # GIVEN a thread with one earlier turn
    await _turn(_saver(fake), "alice", "shared", "a1")
    fake.requests.clear()

    # WHEN a new process runs the next turn
    await _turn(_saver(fake), "alice", "shared", "a2")

    # THEN the run's reads cost one list call (the post-run check makes a second)
    lists = [r for r in fake.requests if r.method == "GET" and r.url.path.endswith("/events/")]
    assert len(lists) == 2
