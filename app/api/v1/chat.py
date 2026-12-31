import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.agent.graph import stream_answers, stream_chat
from app.schemas.chat import ChatRequest
from app.schemas.quiz import QuizSubmitRequest

router = APIRouter()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@router.post("/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    async def event_source() -> AsyncIterator[str]:
        try:
            async for event in stream_chat(request.thread_id, request.message):
                yield _sse(event)
        except Exception as exc:  # surface LLM/network failures to the client
            yield _sse({"type": "error", "detail": str(exc)})

    return StreamingResponse(event_source(), media_type="text/event-stream")


@router.post("/quiz/submit/stream")
async def submit_quiz_stream(request: QuizSubmitRequest) -> StreamingResponse:
    async def event_source() -> AsyncIterator[str]:
        try:
            async for event in stream_answers(request):
                yield _sse(event)
        except Exception as exc:  # surface LLM/network failures to the client
            yield _sse({"type": "error", "detail": str(exc)})

    return StreamingResponse(event_source(), media_type="text/event-stream")
