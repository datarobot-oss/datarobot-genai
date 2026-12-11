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
| **Memory sessions** | `checkpointer=MemorySessionsCheckpointSaver()` | Yes, across restarts and replicas | Deployed agents on DataRobot |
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

**3. DataRobot memory sessions (durable, async only)**: a paused run resumes after a restart or on another replica.

```python
from datarobot_genai.langgraph.memory_sessions_checkpointer import MemorySessionsCheckpointSaver

HITL_CHECKPOINTER = MemorySessionsCheckpointSaver()  # was: InMemorySaver()
```

It reads `DATAROBOT_ENDPOINT` and `DATAROBOT_API_TOKEN` from the app config, and `AGENT_MEMORY_SPACE_ID` for the memory space that holds the checkpoints. Anyone who can read that memory space can read the agent's state, so use a space dedicated to the agent. When a request identifies its caller, `LangGraphAgent` keys the checkpoint thread by caller and `thread_id`, so one caller cannot resume another's thread.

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
