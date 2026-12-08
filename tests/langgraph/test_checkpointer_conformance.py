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
"""Behaviour every DataRobot LangGraph checkpointer must share, run sync and async."""

from __future__ import annotations

import itertools
import operator
import uuid
from collections.abc import Callable
from collections.abc import Sequence
from typing import Annotated
from typing import Any
from typing import TypedDict

import pytest
from fsspec.implementations.memory import MemoryFileSystem
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.constants import START
from langgraph.graph import StateGraph
from langgraph.types import Command
from langgraph.types import interrupt

from datarobot_genai.langgraph.dr_fs_checkpointer import DataRobotFileSystemCheckpointSaver
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver
from tests.langgraph.fake_memory_sessions import BASE_URL
from tests.langgraph.fake_memory_sessions import SPACE_ID
from tests.langgraph.fake_memory_sessions import TOKEN
from tests.langgraph.fake_memory_sessions import FakeMemorySessions


class Ops:
    """Calls the sync or async saver API behind one awaitable interface."""

    def __init__(self, factory: Callable[[], BaseCheckpointSaver], mode: str) -> None:
        self.factory = factory
        self.saver = factory()
        self.is_async = mode == "async"

    def reopen(self) -> None:
        """Switch to a new saver over the same storage, like a restarted replica."""
        self.saver = self.factory()

    async def put(
        self, config: RunnableConfig, cp: Checkpoint, meta: dict[str, Any]
    ) -> RunnableConfig:
        versions = dict(cp["channel_versions"])
        if self.is_async:
            return await self.saver.aput(config, cp, meta, versions)  # type: ignore[arg-type]
        return self.saver.put(config, cp, meta, versions)  # type: ignore[arg-type]

    async def put_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str
    ) -> None:
        if self.is_async:
            await self.saver.aput_writes(config, writes, task_id)
        else:
            self.saver.put_writes(config, writes, task_id)

    async def get(self, config: RunnableConfig) -> CheckpointTuple | None:
        if self.is_async:
            return await self.saver.aget_tuple(config)
        return self.saver.get_tuple(config)

    async def list(self, config: RunnableConfig, **kwargs: Any) -> list[CheckpointTuple]:
        if self.is_async:
            return [t async for t in self.saver.alist(config, **kwargs)]
        return list(self.saver.list(config, **kwargs))

    async def history(self, config: RunnableConfig, channels: list[str]) -> Any:
        if self.is_async:
            return await self.saver.aget_delta_channel_history(config=config, channels=channels)
        return self.saver.get_delta_channel_history(config=config, channels=channels)

    async def delete(self, thread_id: str) -> None:
        if self.is_async:
            await self.saver.adelete_thread(thread_id)
        else:
            self.saver.delete_thread(thread_id)


def _fs_factory() -> Callable[[], BaseCheckpointSaver]:
    # MemoryFileSystem shares one store per process, so each test gets its own root.
    root = f"/cf-{uuid.uuid4()}"
    return lambda: DataRobotFileSystemCheckpointSaver(fs=MemoryFileSystem(), root=root)


def _memory_sessions_factory() -> Callable[[], BaseCheckpointSaver]:
    fake = FakeMemorySessions()
    return lambda: MemorySessionsCheckpointSaver(
        endpoint=BASE_URL,
        api_token=TOKEN,
        memory_space_id=SPACE_ID,
        transport=fake.transport(),
        async_transport=fake.transport(),
    )


@pytest.fixture(params=["fs", "memory_sessions"])
def factory(request: pytest.FixtureRequest) -> Callable[[], BaseCheckpointSaver]:
    return _fs_factory() if request.param == "fs" else _memory_sessions_factory()


@pytest.fixture(params=["sync", "async"])
def ops(request: pytest.FixtureRequest, factory: Callable[[], BaseCheckpointSaver]) -> Ops:
    return Ops(factory, request.param)


def _cfg(thread_id: str, ns: str = "", checkpoint_id: str | None = None) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread_id, "checkpoint_ns": ns}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


_versions = itertools.count(1)


def _checkpoint(values: dict[str, Any] | None = None) -> Checkpoint:
    cp = empty_checkpoint()
    for k, v in (values or {}).items():
        cp["channel_values"][k] = v
        # Savers that store blobs per version need a new version for every new value.
        cp["channel_versions"][k] = f"{next(_versions):032}.0000000000000000"
    return cp


async def _put_chain(ops: Ops, thread_id: str, n: int, ns: str = "") -> list[str]:
    config = _cfg(thread_id, ns)
    ids = []
    for step in range(n):
        config = await ops.put(config, _checkpoint({"n": step}), {"source": "loop", "step": step})
        ids.append(config["configurable"]["checkpoint_id"])
    return ids


async def test_put_then_get_round_trips_checkpoint_and_metadata(ops: Ops) -> None:
    # GIVEN a checkpoint with channel values and a config carrying extra metadata
    cp = _checkpoint({"messages": ["hi", {"role": "user"}], "count": 3})
    config = _cfg("t-round")
    config["metadata"] = {"run_label": "abc"}

    # WHEN it is stored and read back
    out = await ops.put(config, cp, {"source": "input", "step": -1})
    tup = await ops.get(out)

    # THEN the checkpoint, its values and the merged metadata survive the round trip
    assert out["configurable"] == {
        "thread_id": "t-round",
        "checkpoint_ns": "",
        "checkpoint_id": cp["id"],
    }
    assert tup is not None
    assert tup.checkpoint["id"] == cp["id"]
    assert tup.checkpoint["channel_values"] == {"messages": ["hi", {"role": "user"}], "count": 3}
    assert tup.metadata["source"] == "input"
    assert tup.metadata["step"] == -1
    assert tup.metadata["run_label"] == "abc"
    assert tup.parent_config is None


async def test_get_without_id_returns_latest_and_with_id_returns_that_one(ops: Ops) -> None:
    # GIVEN three checkpoints on one thread
    ids = await _put_chain(ops, "t-latest", 3)

    # WHEN reading without and with a checkpoint id
    latest = await ops.get(_cfg("t-latest"))
    first = await ops.get(_cfg("t-latest", checkpoint_id=ids[0]))

    # THEN latest is the newest, and the explicit id is honoured
    assert latest is not None and latest.config["configurable"]["checkpoint_id"] == ids[-1]
    assert latest.checkpoint["channel_values"] == {"n": 2}
    assert latest.parent_config is not None
    assert latest.parent_config["configurable"]["checkpoint_id"] == ids[1]
    assert first is not None and first.checkpoint["channel_values"] == {"n": 0}


async def test_get_missing_returns_none(ops: Ops) -> None:
    # GIVEN one stored checkpoint
    await _put_chain(ops, "t-missing", 1)

    # WHEN reading an unknown id, thread or namespace, THEN each read returns None
    assert (
        await ops.get(_cfg("t-missing", checkpoint_id="1ef00000-0000-6000-8000-000000000000"))
        is None
    )
    assert await ops.get(_cfg("t-other")) is None
    assert await ops.get(_cfg("t-missing", ns="sub")) is None


async def test_pending_writes_round_trip_with_first_write_wins_and_negative_overwrite(
    ops: Ops,
) -> None:
    # GIVEN a stored checkpoint
    (cid,) = await _put_chain(ops, "t-writes", 1)
    config = _cfg("t-writes", checkpoint_id=cid)

    # WHEN a task writes twice to the same regular index and twice to the interrupt channel
    await ops.put_writes(config, [("a", 1), ("__interrupt__", "first")], "task-1")
    await ops.put_writes(config, [("a", 2), ("__interrupt__", "second")], "task-1")
    await ops.put_writes(config, [("b", "x")], "task-2")
    tup = await ops.get(config)

    # THEN the regular write keeps its first value and the special channel takes the last
    assert tup is not None and tup.pending_writes is not None
    assert sorted(tup.pending_writes) == [
        ("task-1", "__interrupt__", "second"),
        ("task-1", "a", 1),
        ("task-2", "b", "x"),
    ]


async def test_list_orders_newest_first_with_before_limit_and_filter(ops: Ops) -> None:
    # GIVEN five checkpoints on one thread
    ids = await _put_chain(ops, "t-list", 5)

    # WHEN listing with no options, before, limit and a metadata filter
    everything = await ops.list(_cfg("t-list"))
    before = await ops.list(_cfg("t-list"), before=_cfg("t-list", checkpoint_id=ids[3]))
    limited = await ops.list(_cfg("t-list"), limit=2)
    filtered = await ops.list(_cfg("t-list"), filter={"step": 1})
    combined = await ops.list(
        _cfg("t-list"),
        before=_cfg("t-list", checkpoint_id=ids[4]),
        limit=2,
        filter={"source": "loop"},
    )

    # THEN results are newest first and each option narrows them
    def _ids(tuples: list[CheckpointTuple]) -> list[str]:
        return [t.config["configurable"]["checkpoint_id"] for t in tuples]

    assert _ids(everything) == list(reversed(ids))
    assert _ids(before) == [ids[2], ids[1], ids[0]]
    assert _ids(limited) == [ids[4], ids[3]]
    assert _ids(filtered) == [ids[1]]
    assert _ids(combined) == [ids[3], ids[2]]
    assert await ops.list(_cfg("t-list"), limit=0) == []


async def test_list_scopes_namespace_and_checkpoint_id(ops: Ops) -> None:
    # GIVEN checkpoints in the root namespace and a subgraph namespace
    root_ids = await _put_chain(ops, "t-ns", 2, ns="")
    sub_ids = await _put_chain(ops, "t-ns", 1, ns="child:1")

    # WHEN listing one namespace, all namespaces, and one checkpoint id
    root_only = await ops.list(_cfg("t-ns", ns=""))
    all_ns = await ops.list({"configurable": {"thread_id": "t-ns"}})
    one = await ops.list(_cfg("t-ns", checkpoint_id=root_ids[0]))

    # THEN namespaces are kept apart unless omitted, and the id selects one checkpoint
    assert {t.config["configurable"]["checkpoint_id"] for t in root_only} == set(root_ids)
    assert {t.config["configurable"]["checkpoint_id"] for t in all_ns} == {*root_ids, *sub_ids}
    assert {t.config["configurable"]["checkpoint_ns"] for t in all_ns} == {"", "child:1"}
    assert [t.config["configurable"]["checkpoint_id"] for t in one] == [root_ids[0]]


async def test_delete_thread_removes_only_that_thread(ops: Ops) -> None:
    # GIVEN two threads with checkpoints and writes
    (cid,) = await _put_chain(ops, "t-del", 1)
    await ops.put_writes(_cfg("t-del", checkpoint_id=cid), [("a", 1)], "task")
    await _put_chain(ops, "t-keep", 1)

    # WHEN one thread is deleted
    await ops.delete("t-del")

    # THEN it is gone and the other thread is untouched
    assert await ops.get(_cfg("t-del")) is None
    assert await ops.list(_cfg("t-del")) == []
    assert await ops.get(_cfg("t-keep")) is not None


class _State(TypedDict):
    log: Annotated[list[str], operator.add]


def _review_graph(saver: BaseCheckpointSaver) -> Any:
    def plan(state: _State) -> dict[str, list[str]]:
        return {"log": ["planned"]}

    def review(state: _State) -> dict[str, list[str]]:
        answer = interrupt("approve?")
        return {"log": [f"review:{answer}"]}

    def write(state: _State) -> dict[str, list[str]]:
        return {"log": ["written"]}

    graph = StateGraph(_State)
    graph.add_node("plan", plan)
    graph.add_node("review", review)
    graph.add_node("write", write)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "review")
    graph.add_edge("review", "write")
    return graph.compile(checkpointer=saver)


async def test_graph_interrupt_resumes_from_stored_checkpoint(ops: Ops) -> None:
    # GIVEN a graph that pauses for review, compiled with the saver
    graph = _review_graph(ops.saver)
    config: RunnableConfig = {"configurable": {"thread_id": "t-graph"}}

    # WHEN it runs to the interrupt and is resumed by a fresh graph on the same saver
    if ops.is_async:
        first = await graph.ainvoke({"log": []}, config)
        final = await _review_graph(ops.saver).ainvoke(Command(resume="yes"), config)
    else:
        first = graph.invoke({"log": []}, config)
        final = _review_graph(ops.saver).invoke(Command(resume="yes"), config)

    # THEN the first run stops at the interrupt and the resume finishes from saved state
    assert first["__interrupt__"][0].value == "approve?"
    assert final["log"] == ["planned", "review:yes", "written"]


async def test_new_saver_reads_what_another_wrote(ops: Ops) -> None:
    # GIVEN checkpoints and writes stored by one saver
    ids = await _put_chain(ops, "t-reopen", 2)
    await ops.put_writes(_cfg("t-reopen", checkpoint_id=ids[-1]), [("a", 1)], "task")

    # WHEN a new saver over the same storage reads them, like a restarted replica
    ops.reopen()
    latest = await ops.get(_cfg("t-reopen"))
    listed = await ops.list(_cfg("t-reopen"))

    # THEN it sees the same checkpoints, values and pending writes
    assert latest is not None
    assert latest.checkpoint["channel_values"] == {"n": 1}
    assert latest.pending_writes == [("task", "a", 1)]
    assert [t.config["configurable"]["checkpoint_id"] for t in listed] == ids[::-1]


async def test_graph_resumes_on_a_new_saver(ops: Ops) -> None:
    # GIVEN a graph that paused for review on one saver
    config: RunnableConfig = {"configurable": {"thread_id": "t-graph-reopen"}}
    if ops.is_async:
        await _review_graph(ops.saver).ainvoke({"log": []}, config)
    else:
        _review_graph(ops.saver).invoke({"log": []}, config)

    # WHEN a new saver over the same storage resumes it
    ops.reopen()
    if ops.is_async:
        final = await _review_graph(ops.saver).ainvoke(Command(resume="ok"), config)
    else:
        final = _review_graph(ops.saver).invoke(Command(resume="ok"), config)

    # THEN the run finishes from the stored state
    assert final["log"] == ["planned", "review:ok", "written"]


async def test_delta_channel_history_walks_ancestors(ops: Ops) -> None:
    # GIVEN a seed value on the root, writes on two ancestors and a pending write on the target
    root = await ops.put(_cfg("t-hist"), _checkpoint({"msgs": ["a"]}), {"step": 0})
    await ops.put_writes(root, [("msgs", "b"), ("other", 1)], "task")
    middle = await ops.put(root, _checkpoint(), {"step": 1})
    await ops.put_writes(middle, [("msgs", "c")], "task")
    target = await ops.put(middle, _checkpoint(), {"step": 2})
    await ops.put_writes(target, [("msgs", "pending")], "task")

    # WHEN the history is read, then read again by a restarted replica
    before = await ops.history(target, ["msgs", "unknown"])
    ops.reopen()
    after = await ops.history(target, ["msgs", "unknown"])

    # THEN both reads give the seed and the ancestors' writes oldest first, not the target's
    for result in (before, after):
        assert result["msgs"]["seed"] == ["a"]
        assert [(w[1], w[2]) for w in result["msgs"]["writes"]] == [("msgs", "b"), ("msgs", "c")]
        assert result["unknown"] == {"writes": []}
