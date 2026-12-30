import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.agent.graph import run_chat, stream_chat, submit_answers
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.quiz import QuizAnswer, QuizEvaluation, QuizSubmitRequest

router = APIRouter()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = run_chat(request.thread_id, request.message)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    pending = result.get("pending_quiz")
    if pending:
        questions = [QuizAnswer(**item) for item in pending]
        return ChatResponse(
            thread_id=request.thread_id,
            status="quiz_pending",
            answer=result.get("answer"),
            questions=questions,
        )
    return ChatResponse(
        thread_id=request.thread_id,
        status="answered",
        answer=result.get("answer"),
    )


@router.post("/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    async def event_source() -> AsyncIterator[str]:
        try:
            async for event in stream_chat(request.thread_id, request.message):
                yield _sse(event)
        except RuntimeError as exc:
            yield _sse({"type": "error", "detail": str(exc)})
        except Exception as exc:  # surface LLM/network failures to the client
            yield _sse({"type": "error", "detail": str(exc)})

    return StreamingResponse(event_source(), media_type="text/event-stream")


@router.post("/quiz/submit", response_model=QuizEvaluation)
def submit_quiz(request: QuizSubmitRequest) -> QuizEvaluation:
    try:
        result = submit_answers(request)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    evaluation = result.get("evaluation")
    if not evaluation:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Graph is not waiting for quiz answers on this thread.",
        )
    return QuizEvaluation(**evaluation)
