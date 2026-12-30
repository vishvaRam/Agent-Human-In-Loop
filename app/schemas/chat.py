from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.quiz import QuizAnswer


class ChatRequest(BaseModel):
    thread_id: str = Field(default="default", min_length=1, max_length=100)
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "quiz_pending"]
    answer: str | None = None
    questions: list[QuizAnswer] = Field(default_factory=list)
