# Agent Human-in-the-Loop

A small **FastAPI + LangGraph** chatbot powered by **OpenRouter**. Normal chat works as usual; when you ask it to test you on a topic, the agent calls a **`generate_quiz` tool** (the same tool-calling pattern as a RAG tool), pauses mid-graph with a **human-in-the-loop interrupt**, shows an MCQ quiz popup, and — once you pick answers and rate your confidence — grades your attempt like a tutor.

> How the graph, tool call, and interrupt mechanics work: [docs/langgraph-explained.md](docs/langgraph-explained.md).

## Features

- 💬 **Streaming chat** — plain answers stream token-by-token over SSE and render as Markdown.
- 🛠️ **Tool-calling agent** — the LLM decides when to call `generate_quiz`; tools live in `app/agent/tools.py` and run through LangGraph's `ToolNode`.
- 📝 **LLM-generated quizzes** — "quiz me on X" / "give me questions about it" produces MCQs based on the conversation, not hardcoded questions.
- 🙋 **True LangGraph HITL** — the `human_quiz` node calls `interrupt()`, the graph suspends, and `POST /quiz/submit` resumes it with `Command(resume=...)`.
- 📊 **Tutor-style evaluation** — per-question verdict, why the chosen option is wrong, the misconception, the underlying concept, plus confidence-calibration notes.
- 🖥️ **Built-in UI** — Tailwind (CDN) + plain JS served by FastAPI itself, with a one-question-at-a-time quiz popup and a visible tool-call indicator.

## Tech Stack

| Layer | Tech |
| --- | --- |
| API | FastAPI + Uvicorn |
| Agent | LangGraph (`StateGraph`, `ToolNode`, `InjectedState`, checkpointer, `interrupt`/`Command`) |
| LLM client | LangChain (`langchain-openai`) pointed at OpenRouter |
| Tools | LangChain `@tool` with `InjectedState` |
| Config | pydantic-settings (`.env`) |
| Validation | Pydantic v2 |
| UI | Tailwind CSS (CDN), vanilla JS, marked + DOMPurify |

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- An OpenRouter API key — https://openrouter.ai/keys

## Setup

```bash
uv sync

cp .env.example .env
# then edit .env and set OPENROUTER_API_KEY
```

`.env` is loaded with `pydantic-settings`:

| Variable | Description | Default |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | OpenRouter API key (required) | — |
| `OPENROUTER_MODEL` | Model id | `openai/gpt-4o-mini` |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL | `https://openrouter.ai/api/v1` |
| `QUIZ_QUESTION_COUNT` | Default number of MCQ questions per quiz (overridden when you ask for a specific count) | `5` |
| `MAX_HISTORY_MESSAGES` | Messages kept in chat context | `20` |
| `LLM_TEMPERATURE` | Sampling temperature | `0.7` |

## Run

```bash
uv run uvicorn app.main:app --reload
# or
uv run -m app.main
```

Then open **http://127.0.0.1:8000/** (`uv run -m app.main` serves on port `9632`). The same app serves the UI at `/` and the API under `/api/v1`. Interactive API docs: **/docs**.

> ⚠️ The default checkpointer is **in-memory**, so paused quizzes and chat history live only as long as the server process. Restarting clears them. Swap in a persistent checkpointer (e.g. `SqliteSaver`) for real use — see the docs.

## How to Use

1. Ask anything normally — e.g. "do you know about LangChain?".
2. Ask for a test — e.g. "quiz me on Python decorators", "one question quiz on HTTP", or "can you give me questions about it?". You can specify the number of questions; otherwise `QUIZ_QUESTION_COUNT` is used.
3. The agent calls the `generate_quiz` tool (shown in the chat as `⚙️ Agent called tool: generate_quiz`), then a **quiz popup** appears showing **one question at a time**.
4. Choose an option, set your **confidence (1–100)**, then **Next**; **Submit answers** on the last question.
5. The graph resumes and streams a graded report with per-question explanations into the chat.

## API Endpoints

Both endpoints stream Server-Sent Events (`data: {json}\n\n`). Errors are delivered as `{"type":"error","detail":"..."}` events.

### `POST /api/v1/chat/stream`

Request body:

```json
{ "thread_id": "u1", "message": "quiz me on Python decorators" }
```

| Event | Meaning |
| --- | --- |
| `{"type":"tool","name":"generate_quiz"}` | The agent called the quiz tool |
| `{"type":"token","content":"..."}` | A chat answer delta |
| `{"type":"quiz","answer":"...","questions":[...]}` | Graph paused on a quiz |
| `{"type":"done","answer":"..."}` | Chat answer finished |
| `{"type":"error","detail":"..."}` | Something failed |

Quiz generation itself is a structured-output call, so it is not token-streamed; the questions arrive in the `quiz` event.

### `POST /api/v1/chat/quiz/submit/stream`

Resumes a paused quiz and streams the evaluation report. The answer key stays server-side in graph state, so you only send your selection and confidence:

```json
{
  "thread_id": "u1",
  "answers": [
    { "question": "...", "selected_index": 1, "confidence": 80 }
  ]
}
```

| Event | Meaning |
| --- | --- |
| `{"type":"status","content":"..."}` | Grading in progress before the report streams |
| `{"type":"token","content":"..."}` | Evaluation report delta (rendered as Markdown) |
| `{"type":"evaluation","evaluation":{...}}` | Final structured `QuizEvaluation` |
| `{"type":"error","detail":"..."}` | Something failed (e.g. thread is not paused) |

### Example with curl

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"u1","message":"quiz me on HTTP status codes"}'

curl -N -X POST http://127.0.0.1:8000/api/v1/chat/quiz/submit/stream \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"u1","answers":[{"question":"<copy exact question>","selected_index":1,"confidence":80}]}'
```

## Project Structure

```
.
├── app/
│   ├── main.py              FastAPI app, CORS, static mount, router wiring
│   ├── core/
│   │   └── config.py        pydantic-settings Settings
│   ├── agent/
│   │   ├── llm.py           OpenRouter ChatOpenAI client + StructuredLLM
│   │   ├── prompts.py       agent / quiz / evaluation / handoff prompts
│   │   ├── tools.py         generate_quiz tool (InjectedState)
│   │   └── graph.py         LangGraph state, nodes, interrupt/resume, streaming
│   ├── schemas/
│   │   ├── chat.py          ChatRequest
│   │   └── quiz.py          quiz, submission and evaluation models
│   └── api/
│       ├── deps.py
│       └── v1/
│           ├── router.py    /api/v1 router
│           └── chat.py      /chat/stream, /chat/quiz/submit/stream
├── static/
│   ├── index.html           Tailwind (CDN) chat + quiz popup UI
│   └── app.js               SSE streaming, tool indicator, markdown, quiz popup logic
├── docs/
│   └── langgraph-explained.md
├── .env.example
├── pyproject.toml
└── README.md
```

## LangGraph in One Minute

```
START ─▶ agent ─┬─(no tool call)────────────────────────▶ END
                └─(tool call)─▶ tools [generate_quiz] ─▶ human_quiz ─(interrupt)─▶ evaluate_quiz ─▶ END
```

- **`AgentState`** (`graph.py`) is a `TypedDict`: chat `messages` plus quiz fields.
- **`InMemorySaver`** is the checkpointer; `thread_id` keys each conversation.
- **`agent`** binds `TOOLS` from `tools.py` via `bind_tools`; `ToolNode` executes `generate_quiz`, which reads recent messages through `InjectedState`.
- **`human_quiz`** calls `interrupt({"quiz": ..., "topic": ...})` → the graph suspends and the questions go to the client.
- **`Command(resume=answers)`** wakes the graph and routes to `evaluate_quiz`.

Full walkthrough: [docs/langgraph-explained.md](docs/langgraph-explained.md).

## Notes & Limits

- In-memory checkpointer (state lost on restart), no auth, CORS open to all origins — this is a demo/teaching app.
- `StructuredLLM` in `llm.py` wraps OpenRouter's JSON response format for reliable Pydantic parsing.
- Chat tokens and the evaluation report stream over SSE; tool calls are announced with a `tool` SSE event.

## License

Educational demo — use freely.
