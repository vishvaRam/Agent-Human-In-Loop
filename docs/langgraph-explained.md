# How This App Works — and How LangGraph Fits In

This document explains the mental model behind the app, the LangGraph pieces it uses, and how the human-in-the-loop quiz flows through the graph.

- [1. The app in one paragraph](#1-the-app-in-one-paragraph)
- [2. The pieces](#2-the-pieces)
- [3. StateGraph basics](#3-stategraph-basics)
- [4. The state](#4-the-state)
- [5. Nodes, one by one](#5-nodes-one-by-one)
- [6. Edges and branching](#6-edges-and-branching)
- [7. Human-in-the-loop: interrupt() and Command(resume=...)](#7-human-in-the-loop-interrupt-and-commandresume)
- [8. Checkpointing and threads](#8-checkpointing-and-threads)
- [9. Streaming tokens](#9-streaming-tokens)
- [10. Structured output with OpenRouter](#10-structured-output-with-openrouter)
- [11. Full request lifecycle (two HTTP calls)](#11-full-request-lifecycle-two-http-calls)
- [12. From HTTP to graph: the API layer](#12-from-http-to-graph-the-api-layer)
- [13. The frontend popup flow](#13-the-frontend-popup-flow)
- [14. Why this design (and what it is not)](#14-why-this-design-and-what-it-is-not)
- [15. Extending the app](#15-extending-the-app)

---

## 1. The app in one paragraph

A user sends a message to `POST /api/v1/chat` (or `/chat/stream`). A LangGraph graph routes it:

- normal message → `chat` node → a streamed LLM answer;
- quiz request → `generate_quiz` node → an LLM-built MCQ quiz → `human_quiz` node that **pauses the graph** and waits for the human → `evaluate_quiz` node that grades the submitted answers and teaches what was wrong.

The pause is a real LangGraph `interrupt()`. The frontend shows the questionnaire as a popup (one question at a time) and resumes the graph through `POST /api/v1/chat/quiz/submit`.

Everything lives in `app/agent/graph.py`; that file is the best companion to this document.

## 2. The pieces

| Piece         | Where                    | Role                                                           |
| ------------- | ------------------------ | -------------------------------------------------------------- |
| `Settings`  | `app/core/config.py`   | Reads `.env` via pydantic-settings                           |
| `get_llm()` | `app/agent/llm.py`     | `ChatOpenAI` pointed at OpenRouter                           |
| Prompts       | `app/agent/prompts.py` | System prompts for each LLM call                               |
| Graph         | `app/agent/graph.py`   | State, nodes, edges, checkpointer, interrupt/resume, streaming |
| Schemas       | `app/schemas/*.py`     | Pydantic request/response models                               |
| Routes        | `app/api/v1/chat.py`   | HTTP endpoints that call the graph                             |

The LLM client is the only external dependency at runtime (besides OpenRouter itself). No database; state lives in the graph's in-memory checkpointer.

## 3. StateGraph basics

LangGraph lets you describe an agent as a **graph of steps**:

- **State** — a shared, typed dictionary that every node reads and updates.
- **Nodes** — functions that take the state and return a partial update to it.
- **Edges** — where to go next. Static (`add_edge`) or conditional (`add_conditional_edges`, a function picks the next node).
- **Compile** — turns the definition into an executable. Here it's compiled with a **checkpointer**.
- **Invoke / stream** — run the graph for a `thread_id`.

A minimal graph looks like:

```python
graph = StateGraph(AgentState)
graph.add_node("chat", chat_node)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)
app = graph.compile(checkpointer=InMemorySaver())
```

This app extends that with branching, a pause, and resume.

## 4. The state

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # chat history
    should_quiz: bool                                       # router verdict
    quiz_topic: str                                         # resolved topic
    quiz: list[dict] | None                                 # generated questions
    pending_answers: list[dict] | None                      # human submission
    evaluation: dict | None                                 # graded report
```

Key points:

- `messages` uses the `add_messages` reducer: returning `{"messages": [msg]}` **appends** instead of replacing. That is what builds conversation history across turns.
- The other fields are plain values; a node's returned dict overrides them.
- `quiz` holds the questions **including `correct_index`**, server-side only. The client never receives the answer key, and the submit handler ignores any answer key a client sends.

## 5. Nodes, one by one

### `router` — `route_message`

- Asks the LLM (`RouterDecision`: `should_quiz`, `topic`) with the **recent conversation** plus the latest user message.
- Filters vague topics (`"general"`, `"it"`, `"that"`, …) back to empty.
- Returns `{"should_quiz": ..., "quiz_topic": ...}`.

### `chat` — `chat_node`

- An **async generator**: streams tokens from `llm.astream(...)`, yielding each chunk as a message, then yields the full `AIMessage`.
- That is why `graph.py` declares its edge as a conditional `chat → END` (generator nodes are treated as routing nodes by LangGraph).

### `generate_quiz` — `generate_quiz_node`

- If the router gave no concrete topic, `_infer_topic()` asks the LLM for one from the conversation.
- Uses `StructuredLLM(QuizGenerate)` to produce `{topic, questions: [{question, choices, correct_index}]}`.
- Returns an intro `AIMessage`, the `quiz` list, and the resolved `quiz_topic`.

### `human_quiz` — `human_quiz_node`

```python
def human_quiz_node(state) -> Command[Literal["evaluate_quiz"]]:
    answers = interrupt({"quiz": state.get("quiz") or []})
    return Command(update={"pending_answers": answers}, goto="evaluate_quiz")
```

- `interrupt(...)` **suspends the graph** and hands its payload to the caller.
- When the graph is resumed with `Command(resume=answers)`, execution re-enters this node and `interrupt()` **returns the resume value**. That value is the human's answers.
- The returned `Command` both updates state and routes to `evaluate_quiz`.

### `evaluate_quiz` — `evaluate_quiz_node`

- Rebuilds each item from `quiz` + `pending_answers` (resolving the answer key from state, computing `selected`, `correct`, `is_correct`, `score`, `total`).
- `StructuredLLM(QuizEvaluation)` produces per-item feedback: why the chosen option is wrong, the misconception, the concept, confidence calibration.
- A final plain LLM call writes an encouraging handoff message.
- Returns `{"messages": [summary], "evaluation": ...}`.

## 6. Edges and branching

```
START ─▶ router ─┬─▶ chat ─▶ END
                 └─▶ generate_quiz ─▶ human_quiz ─(resume via Command)─▶ evaluate_quiz ─▶ END
```

```python
graph.add_edge(START, "router")
graph.add_conditional_edges(
    "router",
    after_router,                                  # returns "chat" or "generate_quiz"
    {"chat": "chat", "generate_quiz": "generate_quiz"},
)
graph.add_conditional_edges("chat", lambda _: END, {END: END})   # async-generator node
graph.add_edge("generate_quiz", "human_quiz")
graph.add_edge("evaluate_quiz", END)
```

`after_router` is a one-line function:

```python
def after_router(state) -> Literal["chat", "generate_quiz"]:
    return "generate_quiz" if state.get("should_quiz") else "chat"
```

## 7. Human-in-the-loop: `interrupt()` and `Command(resume=...)`

This is the heart of the app.

1. **Pause inside a node.** `human_quiz_node` calls `interrupt(payload)`. LangGraph stops execution, saves the state via the checkpointer, and surfaces the payload to whoever is running the graph.
2. **Inspect the pause.** On the API side, `graph.get_state(config)` returns a snapshot. `_interrupt_payload(state)` walks `state.tasks[*].interrupts` and returns the payload — here `{"quiz": [...]}`. `stream_chat` emits it as a `{"type":"quiz","questions":[...]}` SSE event.
3. **Resume.** `POST /api/v1/chat/quiz/submit` calls `graph.invoke(Command(resume=answers), config)`. The graph re-runs `human_quiz_node`; this time `interrupt()` returns `answers`. The node returns `Command(update={"pending_answers": answers}, goto="evaluate_quiz")` and evaluation proceeds.
4. **Guard.** `submit_answers` first checks that the thread is actually paused (`_interrupt_payload` is not None); otherwise the endpoint returns **400**.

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

## 9. Streaming tokens

The chat node is an async generator:

```python
async def chat_node(state) -> AsyncIterator[dict]:
    async for chunk in llm.astream([system, *history]):
        yield {"messages": [chunk]}
    yield {"messages": [AIMessage(content="".join(parts))]}
```

`stream_chat` runs `graph.astream(..., stream_mode="messages")`. That yields `(message_chunk, metadata)` pairs; the app keeps only chunks whose `metadata["langgraph_node"] == "chat"` and forwards their text as `{"type":"token"}` SSE events.

After the stream ends, it reads the final state:

- interrupt payload present → emit `{"type":"quiz", "answer": ..., "questions": [...]}`
- otherwise → emit `{"type":"done", "answer": ...}`

Quiz generation and evaluation use structured-output calls and are therefore not token-streamed.

## 10. Structured output with OpenRouter

Models behind OpenRouter don't always honor a strict JSON schema, and LangChain's parsed-object metadata triggered Pydantic serializer warnings. `StructuredLLM` in `graph.py` handles both:

- binds `response_format={"type":"json_object"}` and OpenRouter's `guided_json`;
- appends an instruction with the exact Pydantic schema and "no wrapper keys";
- strips code fences and parses with `model_validate`, retrying with an unwrapped dict if the model wrapped the object (e.g. `{"evaluations": {...}}`).

It is used for `RouterDecision`, `TopicDecision`, `QuizGenerate` and `QuizEvaluation`.

## 11. Full request lifecycle (two HTTP calls)

**Call 1 — user asks for a quiz**

```
POST /api/v1/chat/stream  {"thread_id":"u1","message":"questions about it?"}
  └─ stream_chat() → graph.astream(state, {"configurable":{"thread_id":"u1"}})
       START → router → generate_quiz → human_quiz
                                                 └─ interrupt({"quiz": [...]})   ◀── graph suspends
  SSE emits: {"type":"quiz","answer":"Let's test…","questions":[...]}
```

At this point the graph is **paused at `human_quiz`**, state is saved under `u1`.

**Call 2 — human submits**

```
POST /api/v1/chat/quiz/submit
  {"thread_id":"u1","answers":[{"question":"…","selected_index":1,"confidence":80}]}
  └─ get_state(u1) → interrupt payload found
  └─ answers matched to quiz by question; choices/correct_index filled from state
  └─ graph.invoke(Command(resume=answers), config)
       human_quiz → evaluate_quiz → END
  returns QuizEvaluation
```

## 12. From HTTP to graph: the API layer

`app/api/v1/chat.py` is deliberately thin:

- `POST /chat` → `run_chat(thread_id, message)` → returns `answered` or `quiz_pending`.
- `POST /chat/stream` → `stream_chat(thread_id, message)` → SSE lines (`data: {json}\n\n`).
- `POST /chat/quiz/submit` → `submit_answers(request)` → `QuizEvaluation` or 400 if not paused.

`RuntimeError` (missing API key) maps to **503**; errors inside the stream are sent as `{"type":"error"}` events.

`app/main.py` mounts `static/` at `/static`, serves `static/index.html` at `/`, and includes the API router at `/api/v1`.

## 13. The frontend popup flow

`static/app.js` keeps a `threadId` and drives everything:

1. `sendStream(message)` POSTs to `/chat/stream` and reads the SSE stream.
2. `token` events append to a Markdown-rendered assistant bubble (marked + DOMPurify).
3. A `quiz` event calls `openQuiz(questions)`, showing the modal `#quiz-panel` with **one question at a time**.
4. Selecting an option and clicking **Next** advances; **Back** goes to the previous question; the last step is **Submit answers**.
5. Submission POSTs `{thread_id, answers:[{question, selected_index, confidence}]}` to `/chat/quiz/submit`, then `renderEvaluation(...)` draws the report.

The popup is pure Tailwind utility classes in `static/index.html` — no separate CSS files.

## 14. Why this design (and what it is not)

**Good fit**

- A small, readable teaching example of real LangGraph HITL.
- The human plays a first-class role in the graph, and the quiz answer key never leaves the server.
- Streaming and Markdown make it usable as a demo.

**Not production-ready**

- In-memory checkpointer and chat state (lost on restart).
- No authentication; CORS allows all origins.
- Single process assumed; no worker/queue for long-running evaluations.
- The topic/quiz quality depends on the model; the router is LLM-based, not deterministic.

## 15. Extending the app

- **Persist state:** swap `InMemorySaver` for `SqliteSaver`/`PostgresSaver` in `get_graph()`.
- **More HITL steps:** add another node with `interrupt(...)` (e.g. "review the quiz before starting") and resume it with its own endpoint.
- **Richer UI:** the popup component is self-contained in `openQuiz`/`renderCurrentQuestion`; add timers, hints, or a score history there.
- **Different grading:** `evaluate_quiz_node` is the only place that interprets answers; adjust `EVAL_SYSTEM_PROMPT` or the scoring logic.
- **Store results:** persist `evaluation` to a DB in `evaluate_quiz_node`.

---

**Further reading**

- LangGraph human-in-the-loop docs: https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/
- LangGraph `interrupt` reference: https://langchain-ai.github.io/langgraph/reference/types/#langgraph.types.interrupt
