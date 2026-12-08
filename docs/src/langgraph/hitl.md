<!--
  ~ Copyright 2026 DataRobot, Inc. and its affiliates.
  ~
  ~ Licensed under the Apache License, Version 2.0 (the "License");
  ~ you may not use this file except in compliance with the License.
  ~ You may obtain a copy of the License at
  ~
  ~     http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing, software
  ~ distributed under the License is distributed on an "AS IS" BASIS,
  ~ WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  ~ See the License for the specific language governing permissions and
  ~ limitations under the License.
-->

# Human in the loop (LangGraph + DRAgent)

This page describes how **interrupt / resume** works with LangGraph inside `datarobot_genai` and the e2e DRAgent sample.

## Why a checkpointer is required

LangGraph only **remembers** a paused run if the compiled graph was built with a [`Checkpointer`](https://langchain-ai.github.io/langgraph/reference/checkpoints/). The `LangGraphAgent` constructor accepts **`checkpointer=...`** and passes it to `StateGraph.compile(...)`.

### Passing a checkpointer

`LangGraphAgent` forwards the `checkpointer=` argument to `StateGraph.compile(...)` (see [`langgraph/agent.py`](https://github.com/datarobot-oss/datarobot-genai/blob/main/src/datarobot_genai/langgraph/agent.py)). If omitted, the graph compiles **without** persistence and `interrupt()` / resume will not restore prior state.

```mermaid
flowchart TD
    A["LangGraphAgent(...)"] --> B{"checkpointer set?"}
    B -->|yes| C["StateGraph.compile(checkpointer=...)"]
    B -->|no| D["No persistence"]
```

| Option | Constructor | Resume across requests? | Typical use |
|--------|-------------|-------------------------|-------------|
| **None** (default) | omit `checkpointer` | No | Graphs without `interrupt()` / HITL |
| **Memory sessions** | `checkpointer=MemorySessionsCheckpointSaver.from_env()` | Yes, across restarts and replicas | Deployed agents on DataRobot |
| **Any saver** | `checkpointer=...` | Depends on saver | E2E (`InMemorySaver`), DR FS, Postgres, etc. |

**1. No checkpointer** (default):

```python
agent = MyLangGraphAgent(llm=llm, tools=tools)
```

**2. In-memory (e2e / single process)** — use one shared instance per process (see [`myagent.py`](../../e2e-tests/dragent/langgraph/myagent.py)):

```python
from langgraph.checkpoint.memory import InMemorySaver

HITL_CHECKPOINTER = InMemorySaver()

agent = MyLangGraphAgent(llm=llm, tools=tools, checkpointer=HITL_CHECKPOINTER)
```

**3. DataRobot memory sessions (durable)**: checkpoints live in a memory space as memory sessions, so a paused run resumes after a restart or on another replica. It uses the memory sessions API that agent memory already uses. Switching from `InMemorySaver` is one line:

```python
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver

HITL_CHECKPOINTER = MemorySessionsCheckpointSaver.from_env()  # was: InMemorySaver()

agent = MyLangGraphAgent(llm=llm, tools=tools, checkpointer=HITL_CHECKPOINTER)
```

`from_env()` reads these variables; pass `endpoint=`, `api_token=` or `memory_space_id=` to override any of them:

| Variable | Meaning |
|----------|---------|
| `DATAROBOT_ENDPOINT` | DataRobot API endpoint, for example `https://app.datarobot.com/api/v2`. Sessions are reached at `{DATAROBOT_ENDPOINT}/memory`. |
| `DATAROBOT_API_TOKEN` | API token. The memory space's access checks apply to it; the agent never holds database credentials. |
| `AGENT_MEMORY_SPACE_ID` | ID of an existing memory space, the same one agent memory uses. The saver does not create memory spaces. |

How it stores state:

- Each LangGraph thread gets one memory session, found by a deduplication key made from a hash of the `thread_id`. All checkpoint namespaces of the thread share it, and replicas that start the same thread at once end up with the same session. Only a session whose key matches exactly is read or deleted.
- Each `put()` or `put_writes()` call appends one unit of records to the session as `status` events. Channel values are stored once per channel version, as in LangGraph's in-memory saver, so unchanged state is not written again with every checkpoint.
- A unit is split into events whose serialized form is at most `max_event_chars` characters (500,000 by default, at most 900,000; the service allows 1,000,000) and sent in as few batch calls as possible. A batch call is atomic and holds at most 200 events and `max_batch_chars` serialized characters (2,000,000 by default, at most 18,000,000; the service allows 20,000,000). A larger unit needs several batch calls.
- Readers apply a unit in log order, only when all of its events are present, and all or nothing. If a call fails partway, it raises and its partial events are ignored by every reader, so a half-stored `put_writes()` is never mistaken for a complete one. When the client retries a batch whose response was lost, the log may hold a unit twice; readers apply it once. A unit that cannot be read raises on every read instead of being skipped.
- Reads replay new events of the thread, by sequence id, into a per-thread in-process cache and answer from it, so a read costs one request when nothing changed. If events were deleted or ids reused, the reader notices and replays the thread from the start. `cached_threads` (256 by default) bounds the cache; an evicted thread is replayed from its log on the next read.
- Checkpoints are ordinary `status` events in the memory space, so anyone who can read that memory space's sessions and events can read the agent's state, including tool results and user messages held in it. Use a memory space dedicated to the agent (or to one tenant) for checkpoints, rather than one shared with other agents or users.
- The log is never compacted. A thread's session keeps every unit until the thread is deleted or the session expires, and a replica that has not cached the thread replays its whole log on the first read.
- Parts of a unit still incomplete `replay_window_events` (10,000 by default) events after its first part are dropped with a warning, and applied unit ids are remembered for the same window.

Retention:

- Without options, the service applies its default session strategy, which soft-deletes a session a fixed time after it was created, however active the thread is.
- `session_ttl_seconds=` sets that age explicitly; a thread that must live longer needs a longer TTL.
- `session_idle_seconds=` instead deletes a session that had no new events for that long, which suits long-lived threads. Pass one or the other.
- When a thread's session is gone, a `put()` that continues from an earlier checkpoint raises `MemorySessionsThreadStateLostError` instead of storing a checkpoint whose parent and channel values are missing, and so does any write to a session the saver was using. A new run on the thread starts a new session.

Notes:

- The saver's own HTTP clients retry timeouts, connection errors, HTTP 429 and HTTP 5xx with exponential backoff, honouring `Retry-After`. A client you pass with `client=` or `async_client=` is used as it is and retries only if its transport does. Other errors raise `MemorySessionsCheckpointError`; the saver never falls back to in-memory state.
- `get_tuple()` returns `None` only when the thread has no such checkpoint. A missing memory space or a bad token raises.
- `thread_id`, `checkpoint_ns` and `checkpoint_id` can be strings, ints or UUIDs; they are converted with `str()`.
- `list()` needs a `thread_id` in the config, because the log is per thread. Filters compare metadata values by equality, as in LangGraph's in-memory saver.
- `delete_thread()` soft-deletes the thread's session and succeeds for a thread that was never stored. It raises when the memory space is missing.

## What clients see in the event stream

When the graph reports an `__interrupt__` update, streaming emits a **`CUSTOM`** event named **`on_interrupt`**, then a **`RUN_FINISHED`** with `result["langgraph"]["interrupted"]` so UIs can show approval UI before the next call.

## Compile-time breakpoints (optional)

Pass **`interrupt_before`** / **`interrupt_after`** when constructing the agent; they are forwarded to `StateGraph.compile(...)`, for example to pause *before* a node without custom `interrupt()` code in that node.

## DRAgent / NAT: passing the checkpointer (example from e2e-tests)

The minimal [`register.py`](../../e2e-tests/dragent/langgraph/register.py) builds `MyAgent(..., checkpointer=HITL_E2E_CHECKPOINTER)`.

A **new** `InMemorySaver()` on every request **drops** checkpoint state, so the interrupt response and the resume request would not see the same graph state. The sample uses a **module-level shared** `InMemorySaver` for e2e only. Production deployments need a **durable** checkpointer appropriate to the environment.

## Further reading and tests

| Location | What it shows |
|----------|----------------|
| [`e2e-tests/dragent_tests/test_interrupt_resume.py`](../../e2e-tests/dragent_tests/test_interrupt_resume.py) | HTTP/SSE: interrupt stream, then resume with a plain user message. |
| [`datarobot_genai.langgraph.agent`](../../src/datarobot_genai/langgraph/agent.py) | `LANGGRAPH_RESUME_STATE_KEY`, input resolution, and AG-UI events. |

Env reference for the LLM: [LLM configuration (shared)](../llm.md).

## Sequence diagram
```mermaid
sequenceDiagram
    participant UI as AG-UI
    participant LGA as LangGraph Agent

    UI->>LGA: invoke(RunAgentInput)
    LGA-->>UI: RunStartedEvent

    Note over LGA: Working Agent Progression<br/>until user defined conditional edge

    LGA-->>UI: Interrupt: ToolCall (name = ui-confirmation)
    LGA-->>UI: RunFinishedEvent (interrupted = true, kind = on_interrupt)

    Note over UI: Display prompt approval to User<br/>(Implementation Required for AG-UI tool: ui-confirmation)

    alt Resume with explicit payload
        UI->>LGA: invoke(state = langgraph_resume)
        LGA->>LGA: _build_input_command → Command(resume=…, goto=START)
    else Resume with next user message (default)
        UI->>LGA: invoke(user message)
        LGA->>LGA: map user text → Command(resume=…, goto=START)
    end

    LGA-->>UI: RunStartedEvent

    Note over LGA: Conditional logic to<br/>continue, halt, etc.

    LGA-->>UI: RunFinishedEvent
```
