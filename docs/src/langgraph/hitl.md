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
| **Memory Service** | `checkpointer=MemoryServiceSaver.from_env()` | Yes, across restarts and replicas | Deployed agents on DataRobot |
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

**3. DataRobot Memory Service (durable)**: checkpoints live in a memory space, so a paused run resumes after a restart or on another replica. Switching from `InMemorySaver` is one line:

```python
from datarobot_genai.langgraph.memory_service_checkpointer import MemoryServiceSaver

HITL_CHECKPOINTER = MemoryServiceSaver.from_env()  # was: InMemorySaver()

agent = MyLangGraphAgent(llm=llm, tools=tools, checkpointer=HITL_CHECKPOINTER)
```

`from_env()` reads these variables; pass `endpoint=`, `api_token=` or `memory_space_id=` to override any of them:

| Variable | Meaning |
|----------|---------|
| `DATAROBOT_ENDPOINT` | DataRobot API endpoint, for example `https://app.datarobot.com/api/v2`. The saver calls the Memory Service at `{DATAROBOT_ENDPOINT}/memory`. |
| `DATAROBOT_API_TOKEN` | API token. The memory space's access checks apply to it; the agent never holds database credentials. |
| `AGENT_MEMORY_SPACE_ID` | ID of an existing memory space, the same one agent memory uses. The saver does not create memory spaces. |

Notes:

- The Memory Service must expose the checkpoint API (`/{memory_space_id}/checkpoints/...`).
- The saver's own HTTP clients retry timeouts, connection errors, HTTP 429 and HTTP 5xx with exponential backoff, honouring `Retry-After`. A client you pass with `client=` or `async_client=` is used as it is and retries only if its transport does. Other errors raise `MemoryServiceCheckpointError`; the saver never falls back to in-memory state.
- `get_tuple()` returns `None` only when the service says the checkpoint does not exist. Any other 404, such as a wrong endpoint or a missing memory space, raises.
- `thread_id`, `checkpoint_ns` and `checkpoint_id` can be strings, ints or UUIDs; they are sent as `str()`. `thread_id` and `checkpoint_id` cannot contain `/`, `checkpoint_id` cannot be `latest`, and IDs have length limits (thread 512, checkpoint 256, namespace 1024, task ID 256, task path 1024, channel 512 characters). The saver raises `ValueError` before sending a request that breaks these rules.
- `list()` needs a `thread_id` in the config, because the API lists one thread at a time. It follows the service's paging cursor until there are no more pages or `limit` is reached; a page can be shorter than `limit` when its checkpoints are large. With a `checkpoint_id` in the config it reads only that checkpoint.
- `list(filter=...)`: top-level values that are JSON scalars (strings, numbers, booleans, null) are matched by the service. Objects, lists and values that are not JSON are compared by equality on the client against the loaded metadata, as in LangGraph's in-memory saver.
- Each `put()` stores the whole checkpoint, including channel values that did not change. A long thread whose state keeps growing, such as a message list, can reach the service's size limit. Keep large data such as documents and files out of graph state. Storing each channel value once per version is possible future work.
- When a checkpoint, a write, the metadata or a whole request is larger than the service allows (its `CHECKPOINT_MAX_BYTES` and `CHECKPOINT_MAX_REQUEST_BYTES` settings), the saver raises `MemoryServiceCheckpointTooLargeError` with the service's reason.
- Each `put_writes()` call is sent as one request, so it is stored completely or not at all. A call with more than 1000 writes, or larger than `max_writes_request_bytes` (8 MiB by default, keep it below the service's `CHECKPOINT_MAX_REQUEST_BYTES`), raises `MemoryServiceCheckpointTooLargeError` before anything is sent.
- Writes to a checkpoint the service does not have raise `MemoryServiceCheckpointNotFoundError`. LangGraph always stores a checkpoint before its writes, so this means the checkpoint was deleted or pruned.
- The service may keep only the newest checkpoints of each thread (its `CHECKPOINT_KEEP_LAST` setting, 20 by default). `list()` history is bounded by that number, and you cannot resume from or time travel to a checkpoint older than the newest N.
- `delete_thread()` succeeds for a thread with no checkpoints. It raises when the memory space is missing.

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
