from __future__ import annotations

import json
from typing import Annotated, Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import Field

from app.agent.llm import StructuredLLM
from app.agent.prompts import QUIZ_SYSTEM_PROMPT
from app.core.config import get_settings
from app.schemas.quiz import QuizGenerate


def history_text(messages: list[BaseMessage], limit: int = 12) -> str:
    recent = messages[-limit:]
    lines = []
    for message in recent:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        content = (
            message.content
            if isinstance(message.content, str)
            else str(message.content)
        )
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no prior conversation)"


@tool
def generate_quiz(
    topic: str,
    state: Annotated[dict[str, Any], InjectedState],
    count: Annotated[
        int | None,
        Field(
            description="Exact number of questions requested by the user; omit to use the default."
        ),
    ] = None,
) -> str:
    """Create a multiple-choice quiz on a topic and hand it to the human.

    Call this tool when the user asks for a quiz, test, exam, or MCQ practice.
    Pass `count` when the user specifies how many questions they want.
    The generated questions are paused for human answers via the graph's
    human-in-the-loop step; the answer key stays server-side.
    """
    settings = get_settings()
    question_count = settings.quiz_question_count if count is None else max(1, count)
    messages = state.get("messages") or []
    resolved_topic = (topic or "").strip()
    if not resolved_topic or resolved_topic.lower() in {
        "general",
        "general topic",
        "general knowledge",
        "it",
        "that",
        "this",
    }:
        resolved_topic = "general science"

    quiz = StructuredLLM(QuizGenerate).invoke(
        [
            SystemMessage(
                content=QUIZ_SYSTEM_PROMPT.format(
                    topic=resolved_topic, count=question_count
                )
            ),
            HumanMessage(
                content=(
                    f"Conversation context:\n{history_text(messages)}"
                    "\n\nGenerate the quiz now based on the user's request and this conversation."
                )
            ),
        ]
    )
    return json.dumps(
        {
            "topic": quiz.topic or resolved_topic,
            "questions": [q.model_dump() for q in quiz.questions][:question_count],
        }
    )


TOOLS = [generate_quiz]
