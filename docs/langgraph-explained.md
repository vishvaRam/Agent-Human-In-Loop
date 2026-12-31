# How This App Works — and How LangGraph Fits In

This document explains the mental model behind the app, the LangGraph pieces it uses, and how the tool-calling, human-in-the-loop quiz flows through the graph.

- [1. The app in one paragraph](#1-the-app-in-one-paragraph)
- [2. The pieces](#2-the-pieces)
- [3. StateGraph basics](#3-stategraph-basics)
- [4. The state](#4-the-state)
- [5. Nodes and tools, one by one](#5-nodes-and-tools-one-by-one)
- [6. Edges and branching](#6-edges-and-branching)
- [7. Human-in-the-loop: interrupt() and Command(resume=...)](#7-human-in-the-loop-interrupt-and-commandresume)
- [8. Checkpointing and threads](#8-checkpointing-and-threads)
- [9. Streaming tokens and tool events](#9-streaming-tokens-and-tool-events)
- [10. Structured output with OpenRouter](#10-structured-output-with-openrouter)
- [11. Full request lifecycle (two HTTP calls)](#11-full-request-lifecycle-two-http-calls)
- [12. From HTTP to graph: the API layer](#12-from-http-to-graph-the-api-layer)
- [13. The frontend popup flow](#13-the-frontend-popup-flow)
- [14. Why this design (and what it is not)](#14-why-this-design-and-what-it-is-not)
- [15. Extending the app](#15-extending-the-app)

---

## 1. The app in one paragraph

A user sends a message to `POST /api/v1/chat/stream`. A LangGraph graph runs an `agent` node whose LLM has one tool bound: `generate_quiz` (written like a RAG tool — a LangChain `@tool` with `InjectedState`):

- normal message → `agent` answers directly → `END`;
- quiz request → `agent` calls the `generate_quiz` tool → `tools` (`ToolNode`) generates an LLM-built MCQ quiz → `human_quiz` node **pauses the graph** and waits for the human → `evaluate_quiz` node grades the submitted answers and teaches what was wrong.

The pause is a real LangGraph `interrupt()`. The frontend shows the questionnaire as a popup (one question at a time) and resumes the graph through `POST /api/v1/chat/quiz/submit/stream`, which streams the evaluation back.

`app/agent/graph.py` wires the graph; `app/agent/tools.py` defines the tool. Those two files are the best companions to this document.

## 2. The pieces

| Piece | Where | Role |
| --- | --- | --- |
| `Settings` | `app/core/config.py` | Reads `.env` via pydantic-settings |
| `get_llm()`, `StructuredLLM` | `app/agent/llm.py` | `ChatOpenAI` pointed at OpenRouter, JSON-schema wrapper |
| `generate_quiz` | `app/agent/tools.py` | LangChain `@tool` with `InjectedState`; builds MCQs |
| Prompts | `app/agent/prompts.py` | System prompts for agent, quiz, evaluation, handoff |
| Graph | `app/agent/graph.py` | State, nodes, edges, checkpointer, interrupt/resume, streaming |
| Schemas | `app/schemas/*.py` | Pydantic request/response models |
| Routes | `app/api/v1/chat.py` | HTTP endpoints that call the graph |

The LLM client is the only external dependency at runtime (besides OpenRouter itself). No database; state lives in the graph's in-memory checkpointer.

## 3. StateGraph basics

LangGraph lets you describe an agent as a **graph of steps**:

- **State** — a shared, typed dictionary that every node reads and updates.
- **Nodes** — functions that take the state and return a partial update to it. `ToolNode` is a built-in node that executes tools requested by the LLM.
- **Edges** — where to go next. Static (`add_edge`) or conditional (`add_conditional_edges`, a function picks the next node).
- **Compile** — turns the definition into an executable. Here it's compiled with a **checkpointer**.
- **Invoke / stream** — run the graph for a `thread_id`.

A minimal graph looks like:

```python
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_edge(START, "agent")
graph.add_edge("agent", END)
app = graph.compile(checkpointer=InMemorySaver())
```

This app extends that with tool calling, branching, a pause, and resume.

## 4. The state

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # chat history + tool call/result messages
    quiz_topic: str                                         # resolved topic
    quiz: list[dict] | None                                 # generated questions
    pending_answers: list[dict] | None                      # human submission
    evaluation: dict | None                                 # graded report
```

Key points:

- `messages` uses the `add_messages` reducer: returning `{"messages": [msg]}` **appends** instead of replacing. That is what builds conversation history across turns and keeps the `AIMessage(tool_calls=...)` / `ToolMessage` pair together.
- The other fields are plain values; a node's returned dict overrides them.
- `quiz` holds the questions **including `correct_index`**, server-side only. The client never receives the answer key, and the submit handler overrides any answer key a client sends.

## 5. Nodes and tools, one by one

### `agent` — `agent_node`

- Calls `get_llm().bind_tools(TOOLS)` with `AGENT_SYSTEM_PROMPT` and the recent `max_history_messages`.
- The prompt tells it to call `generate_quiz` when the user clearly asks for a quiz/test/MCQ practice, resolve follow-up topics from the conversation, and otherwise answer directly.
- Returns `{"messages": [response]}`. A plain `AIMessage` goes to `END`; an `AIMessage` with `tool_calls` goes to `tools`.
- This is a normal (non-generator) node; token streaming comes from LangGraph's `stream_mode="messages"` callbacks — see section 9.

### `tools` — `ToolNode(TOOLS)`

- `TOOLS = [generate_quiz]` in `app/agent/tools.py`.
- Executes the LLM's tool call and appends a `ToolMessage` to `messages`.
- `after_tools` routes to `human_quiz` when the last message is the `generate_quiz` result, otherwise back to `agent` (so more tools can be added without changing the graph).

### `generate_quiz` — `@tool` in `app/agent/tools.py`

```python
@tool
def generate_quiz(
    topic: str,
    state: Annotated[dict[str, Any], InjectedState],
    count: int | None = None,
) -> str:
    """Create a multiple-choice quiz on a topic and hand it to the human."""
    ...
```

- `topic` is chosen by the agent LLM; vague values (`"general"`, `"it"`, …) fall back to `"general science"`.
- `count` is the exact number of questions when the user specifies one (e.g. "one question quiz" → `1`); otherwise it defaults to `QUIZ_QUESTION_COUNT`. The prompt requires exactly that many questions and the result is capped to `count`.
- `InjectedState` gives the tool read access to the graph state (recent conversation for `history_text`) without exposing a `state` parameter in the tool schema sent to the LLM. `ToolNode` injects it automatically.
- Uses `StructuredLLM(QuizGenerate)` to produce `{topic, questions: [{question, choices, correct_index}]}` and returns it as JSON in the `ToolMessage`.
- Like a RAG tool, it is a plain, reusable LangChain tool registered in `TOOLS` — the graph does not hardcode quiz generation as a node.

### `human_quiz` — `human_quiz_node`

```python
def human_quiz_node(state) -> Command[Literal["evaluate_quiz"]]:
    result = _quiz_tool_result(state)          # parse the generate_quiz ToolMessage
    quiz, topic = result["questions"], result["topic"]
    answers = interrupt({"quiz": quiz, "topic": topic})
    return Command(
        update={"quiz_topic": topic, "quiz": quiz, "pending_answers": answers},
        goto="evaluate_quiz",
    )
```

- Reads the questions from the tool result (`_quiz_tool_result` scans `messages` for the `generate_quiz` `ToolMessage`).
- `interrupt(...)` **suspends the graph** and hands its payload to the caller.
- When resumed with `Command(resume=answers)`, execution re-enters this node and `interrupt()` **returns the resume value** (the human's answers). No LLM call is repeated on resume.
- The returned `Command` both updates state (including `quiz` and `quiz_topic`) and routes to `evaluate_quiz`.

### `evaluate_quiz` — `evaluate_quiz_node`

- Rebuilds each item from `quiz` + `pending_answers` (resolving the answer key from state, computing `selected`, `correct`, `is_correct`, `score`, `total`).
- `StructuredLLM(QuizEvaluation)` produces per-item feedback: why the chosen option is wrong, the misconception, the concept, confidence calibration.
- Streams the formatted Markdown report and a handoff message (`llm.stream(...)`) through `get_stream_writer()` as `token` events.
- Returns `{"messages": [summary], "evaluation": ...}` (the same text the client received).

## 6. Edges and branching

```
START ─▶ agent ─┬─(no tool call)────────────────────────▶ END
                └─(tool call)─▶ tools ─┬─▶ human_quiz ─(resume via Command)─▶ evaluate_quiz ─▶ END
                                       └─▶ agent  (if another tool is needed)
```

```python
graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent", after_agent, {"tools": "tools", END: END}
)
graph.add_conditional_edges(
    "tools", after_tools, {"human_quiz": "human_quiz", "agent": "agent"}
)
graph.add_edge("evaluate_quiz", END)
```

```python
def after_agent(state) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

def after_tools(state) -> Literal["human_quiz", "agent"]:
    last = state["messages"][-1]
    return "human_quiz" if isinstance(last, ToolMessage) and last.name == "generate_quiz" else "agent"
```

## 7. Human-in-the-loop: `interrupt()` and `Command(resume=...)`

This is the heart of the app.

1. **Pause inside a node.** `human_quiz_node` calls `interrupt(payload)` with `{"quiz": [...], "topic": "..."}`. LangGraph stops execution, saves the state via the checkpointer, and surfaces the payload to whoever is running the graph.
2. **Inspect the pause.** On the API side, `graph.get_state(config)` returns a snapshot. `_interrupt_payload(state)` walks `state.tasks[*].interrupts` and returns `item.value`. `stream_chat` emits it as `{"type":"quiz","answer":...,"questions":[...]}` (falling back to `_quiz_intro(payload)` when the tool-call message had no text).
3. **Resume.** `POST /api/v1/chat/quiz/submit/stream` calls `graph.astream(Command(resume=answers), config, stream_mode="custom")`. The graph re-runs `human_quiz_node`; this time `interrupt()` returns `answers`. The node updates state and routes to `evaluate_quiz`.
4. **Guard.** `stream_answers` first checks that the thread is actually paused (`_interrupt_payload` is not None); otherwise it emits `{"type":"error","detail":...}`.

### Why `interrupt` and not a manual two-request flow?

A router-style design would run the graph to `END`, store the questions in a state field, and start a *separate* graph run on submit. That works, but the "human in the loop" is really outside the graph.

`interrupt()` is LangGraph's native HITL primitive:

- The human participates **inside** the graph, at a specific node.
- The paused state — including the answer key and conversation — is automatically checkpointed.
- Resuming is a single `Command(resume=...)`, with no hand-managed pending fields to keep in sync.
- It maps cleanly to approval / review / confirmation loops, not just quizzes.

That is why the quiz uses `interrupt()`. The cost is a bit more complexity: you must inspect `state.tasks` for the interrupt payload, and resuming requires the thread to still be paused.

## 8. Checkpointing and threads

```python
_compiled = build_graph().compile(checkpointer=InMemorySaver())
```

- The **checkpointer** stores the graph state **after every node**, keyed by `thread_id` (passed through `config = {"configurable": {"thread_id": thread_id}}`).
- Because state is checkpointed, a paused graph can be resumed by a **later, separate HTTP request** — that is what makes the two-call quiz flow possible.
- `InMemorySaver` lives in process memory: a server restart loses history and any paused quiz.
- `get_graph()` caches the single compiled graph.

**For persistence**, install a durable checkpointer (e.g. `langgraph-checkpoint-sqlite`'s `SqliteSaver`) and swap it in `get_graph()`:

```python
from langgraph.checkpoint.sqlite import SqliteSaver
_compiled = build_graph().compile(checkpointer=SqliteSaver.from_conn_string("checkpoints.db"))
```

## 9. Streaming tokens and tool events

`stream_chat` runs `graph.astream(..., stream_mode="messages")`. Even though `agent_node` uses a synchronous `llm.invoke(...)`, LangGraph's message-streaming mode emits the LLM's message chunks as they are generated. Each event is a `(message_chunk, metadata)` pair:

- `metadata["langgraph_node"] == "agent"` keeps chat chunks; `chunk.content` is forwarded as `{"type":"token"}` SSE events.
- `chunk.tool_call_chunks` announces the tool call once (deduplicated by id/name) as `{"type":"tool","name":"generate_quiz"}`, so the UI can show that the agent invoked a tool.

After the stream ends, it reads the final state:

- interrupt payload present → emit `{"type":"quiz", "answer": ..., "questions": [...]}`
- otherwise → emit `{"type":"done", "answer": ...}`

Quiz generation itself uses a structured-output call, so it is not token-streamed; the questions arrive in the `quiz` event.

Evaluation streaming uses LangGraph's `get_stream_writer()` with `stream_mode="custom"`:

- `evaluate_quiz_node` emits a `{"type":"status"}` event, then runs the structured grading call via `asyncio.to_thread` so the SSE loop stays responsive.
- Once the structured `QuizEvaluation` is ready, the formatted Markdown report is emitted as `token` events; the frontend reveals those chunks at a readable word-by-word pace so the report does not pop in as a single block (JSON structured output cannot be streamed as readable text).
- The handoff message comes from `llm.astream(...)`, and each delta is emitted the same way.
- `stream_answers` finishes by emitting `{"type":"evaluation","evaluation":...}` with the structured result.

The frontend creates one Markdown assistant bubble on submit and appends `token` events to it, just like chat replies.

## 10. Structured output with OpenRouter

Models behind OpenRouter don't always honor a strict JSON schema, and LangChain's parsed-object metadata triggered Pydantic serializer warnings. `StructuredLLM` in `app/agent/llm.py` handles both:

- binds `response_format={"type":"json_object"}` and OpenRouter's `guided_json`;
- appends an instruction with the exact Pydantic schema and "no wrapper keys";
- strips code fences and parses with `model_validate`, retrying with an unwrapped dict if the model wrapped the object (e.g. `{"evaluations": {...}}`).

It is used for `QuizGenerate` (in `generate_quiz`) and `QuizEvaluation` (in `evaluate_quiz_node`).

## 11. Full request lifecycle (two HTTP calls)

**Call 1 — user asks for a quiz**

```
POST /api/v1/chat/stream  {"thread_id":"u1","message":"questions about it?"}
  └─ stream_chat() → graph.astream(state, {"configurable":{"thread_id":"u1"}})
       START → agent (tool_calls: generate_quiz) → tools → human_quiz
                                                          └─ interrupt({"quiz": [...], "topic": ...})   ◀── graph suspends
  SSE emits: {"type":"tool","name":"generate_quiz"}
             {"type":"quiz","answer":"Let's test…","questions":[...]}
```

At this point the graph is **paused at `human_quiz`**, state is saved under `u1`.

**Call 2 — human submits**

```
POST /api/v1/chat/quiz/submit/stream
  {"thread_id":"u1","answers":[{"question":"…","selected_index":1,"confidence":80}]}
  └─ get_state(u1) → interrupt payload found
  └─ answers matched to quiz by question; choices/correct_index filled from state
  └─ graph.astream(Command(resume=answers), config, stream_mode="custom")
       human_quiz → evaluate_quiz → END
  SSE emits: {"type":"status","content":"Grading your answers…"}
             {"type":"token","content":"### Score: …"}
             … (report chunks + handoff deltas) …
             {"type":"evaluation","evaluation":{...}}
```

## 12. From HTTP to graph: the API layer

`app/api/v1/chat.py` has only two streaming endpoints (both emit SSE lines `data: {json}\n\n`):

- `POST /chat/stream` → `stream_chat(thread_id, message)` → `tool`, `token`, `quiz`/`done` events.
- `POST /chat/quiz/submit/stream` → `stream_answers(request)` → `token` events for the evaluation report, then an `evaluation` event.

Errors (missing API key, no paused quiz, LLM/network failures) are sent as `{"type":"error"}` events.

`app/main.py` mounts `static/` at `/static`, serves `static/index.html` at `/`, and includes the API router at `/api/v1`.

## 13. The frontend popup flow

`static/app.js` keeps a `threadId` and drives everything:

1. `sendStream(message)` POSTs to `/chat/stream` and reads the SSE stream via `readSSE(...)`.
2. A `tool` event shows a transient status line (`⚙️ Agent called tool: generate_quiz`) in the chat.
3. `token` events append to a Markdown-rendered assistant bubble (marked + DOMPurify).
4. A `quiz` event clears the tool status and calls `openQuiz(questions)`, showing the modal `#quiz-panel` (labeled with the `generate_quiz tool` badge) with **one question at a time**.
5. Selecting an option and clicking **Next** advances; **Back** goes to the previous question; the last step is **Submit answers**.
6. Submission POSTs `{thread_id, answers:[{question, selected_index, confidence}]}` to `/chat/quiz/submit/stream`; `token` events append to a Markdown assistant bubble as the evaluation report streams in.

The popup and header are pure Tailwind utility classes in `static/index.html` — no separate CSS files.

## 14. Why this design (and what it is not)

**Good fit**

- A small, readable teaching example of LangGraph tool calling + real HITL.
- Adding a capability means adding a tool (like RAG retrieval), not adding another routing branch.
- The human plays a first-class role in the graph, and the quiz answer key never leaves the server.
- Streaming and Markdown make it usable as a demo.

**Not production-ready**

- In-memory checkpointer and chat state (lost on restart).
- No authentication; CORS allows all origins.
- Single process assumed; no worker/queue for long-running evaluations.
- The topic/quiz quality depends on the model; tool selection is LLM-based, not deterministic.

## 15. Extending the app

- **More tools (e.g. RAG):** write another `@tool` in `app/agent/tools.py` and append it to `TOOLS`. `agent` binds the whole list and `ToolNode` runs any of them; `after_tools` only pauses for `generate_quiz`.
- **Persist state:** swap `InMemorySaver` for `SqliteSaver`/`PostgresSaver` in `get_graph()`.
- **More HITL steps:** add another node with `interrupt(...)` (e.g. "review the quiz before starting") and resume it with its own endpoint.
- **Richer UI:** the popup component is self-contained in `openQuiz`/`renderCurrentQuestion`; add timers, hints, or a score history there.
- **Different grading:** `evaluate_quiz_node` is the only place that interprets answers; adjust `EVAL_SYSTEM_PROMPT` or the scoring logic.
- **Store results:** persist `evaluation` to a DB in `evaluate_quiz_node`.

---

**Further reading**

- LangGraph human-in-the-loop docs: https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/
- LangGraph `ToolNode` docs: https://langchain-ai.github.io/langgraph/reference/prebuilt/#langgraph.prebuilt.tool_node.ToolNode
- LangGraph `interrupt` reference: https://langchain-ai.github.io/langgraph/reference/types/#langgraph.types.interrupt
