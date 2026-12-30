# Agent Human-in-the-Loop

A small **FastAPI + LangGraph** chatbot powered by **OpenRouter**. Normal chat works as usual; when you ask it to test you on a topic, it pauses mid-graph with a **human-in-the-loop interrupt**, shows an MCQ quiz popup, and — once you pick answers and rate your confidence — grades your attempt like a tutor.

> How the graph and the interrupt mechanics work: [docs/langgraph-explained.md](docs/langgraph-explained.md).

## Features

- 💬 **Streaming chat** — plain answers stream token-by-token over SSE and render as Markdown.
- 📝 **LLM-generated quizzes** — "quiz me on X" / "give me questions about it" produces MCQs based on the conversation, not hardcoded questions.
- 🙋 **True LangGraph HITL** — the `human_quiz` node calls `interrupt()`, the graph suspends, and `POST /quiz/submit` resumes it with `Command(resume=...)`.
- 📊 **Tutor-style evaluation** — per-question verdict, why the chosen option is wrong, the misconception, the underlying concept, plus confidence-calibration notes.
- 🖥️ **Built-in UI** — Tailwind (CDN) + plain JS served by FastAPI itself, with a one-question-at-a-time quiz popup.

## Tech Stack

| Layer | Tech |
| --- | --- |
| API | FastAPI + Uvicorn |
| Agent | LangGraph (`StateGraph`, checkpointer, `interrupt`/`Command`) |
| LLM client | LangChain (`langchain-openai`) pointed at OpenRouter |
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
| `QUIZ_QUESTION_COUNT` | Number of MCQ questions per quiz | `5` |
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
2. Ask for a test — e.g. "quiz me on Python decorators" or "can you give me questions about it?".
3. A **quiz popup** appears showing **one question at a time**. Choose an option, set your **confidence (1–100)**, then **Next**; **Submit answers** on the last question.
4. The graph resumes and returns a graded report with per-question explanations.

## API Endpoints

### `POST /api/v1/chat/stream`

Streams Server-Sent Events. Request body is the same as `/chat`:

| Event | Meaning |
| --- | --- |
| `{"type":"token","content":"..."}` | A chat answer delta |
| `{"type":"quiz","answer":"...","questions":[...]}` | Graph paused on a quiz |
| `{"type":"done","answer":"..."}` | Chat answer finished |
| `{"type":"error","detail":"..."}` | Something failed |

Plain chat answers stream token-by-token. Quiz generation is a structured-output call, so it is not streamed.

### `POST /api/v1/chat`

Non-streaming chat. Body:

```json
{ "thread_id": "u1", "message": "quiz me on Python decorators" }
```

Quiz response:

```json
{
  "thread_id": "u1",
  "status": "quiz_pending",
  "answer": "Let's test your knowledge on Python decorators...",
  "questions": [
    { "question": "...", "choices": ["a", "b", "c", "d"], "correct_index": 2 }
  ]
}
```

Otherwise `status` is `"answered"`.

### `POST /api/v1/chat/quiz/submit`

Resumes a paused quiz. The answer key stays server-side in graph state, so you only send your selection and confidence:

```json
{
  "thread_id": "u1",
  "answers": [
    { "question": "...", "selected_index": 1, "confidence": 80 }
  ]
}
```

Returns a `QuizEvaluation` (score, per-question results, confidence calibration, summary). Submitting a thread that is not currently paused returns **400**.

### Example with curl

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"u1","message":"quiz me on HTTP status codes"}'

curl -X POST http://127.0.0.1:8000/api/v1/chat/quiz/submit \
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
│   │   ├── llm.py           OpenRouter ChatOpenAI client
│   │   ├── prompts.py       router / quiz / evaluation / handoff prompts
│   │   └── graph.py         LangGraph state, nodes, interrupt/resume, streaming
│   ├── schemas/
│   │   ├── chat.py          ChatRequest / ChatResponse
│   │   └── quiz.py          quiz, submission and evaluation models
│   └── api/
│       ├── deps.py
│       └── v1/
│           ├── router.py    /api/v1 router
│           └── chat.py      /chat, /chat/stream, /chat/quiz/submit
├── static/
│   ├── index.html           Tailwind (CDN) chat + quiz popup UI
│   └── app.js               SSE streaming, markdown rendering, quiz popup logic
├── docs/
│   └── langgraph-explained.md
├── .env.example
├── pyproject.toml
└── README.md
```

## LangGraph in One Minute

```
START ─▶ router ─┬─▶ chat ─▶ END
                 └─▶ generate_quiz ─▶ human_quiz ─(interrupt)─▶ evaluate_quiz ─▶ END
```

- **`AgentState`** (`graph.py`) is a `TypedDict`: chat `messages` plus quiz fields.
- **`InMemorySaver`** is the checkpointer; `thread_id` keys each conversation.
- **`human_quiz`** calls `interrupt({"quiz": ...})` → the graph suspends and the questions go to the client.
- **`Command(resume=answers)`** wakes the graph and routes to `evaluate_quiz`.

Full walkthrough: [docs/langgraph-explained.md](docs/langgraph-explained.md).

## Notes & Limits

- In-memory checkpointer (state lost on restart), no auth, CORS open to all origins — this is a demo/teaching app.
- `StructuredLLM` in `graph.py` wraps OpenRouter's JSON response format for reliable Pydantic parsing.
- Streaming applies to the `chat` node only.

## License

Educational demo — use freely.
