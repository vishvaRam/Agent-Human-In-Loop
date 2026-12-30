from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

from app.agent.llm import get_llm
from app.agent.prompts import (
    EVAL_SYSTEM_PROMPT,
    HANDOFF_SYSTEM_PROMPT,
    QUIZ_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
)
from app.core.config import get_settings
from app.schemas.quiz import QuizEvaluation, QuizGenerate, QuizSubmitRequest


class RouterDecision(BaseModel):
    should_quiz: bool = Field(description="True only if the user asks for a quiz/test.")
    topic: str = Field(default="", description="Quiz topic, empty when no quiz.")


class TopicDecision(BaseModel):
    topic: str = Field(default="", description="One concrete subject for the quiz.")


class StructuredLLM:
    """Non-streaming structured output using OpenRouter's JSON response format.

    Mirrors ``llm.with_structured_output`` but avoids the pydantic serializer
    warnings emitted by LangGraph's message metadata for parsed objects.
    """

    def __init__(self, model: type[BaseModel]) -> None:
        self._schema = model
        base = get_llm()
        self._llm = base.bind(
            response_format={"type": "json_object"},
            extra_body={"guided_json": model.model_json_schema()},
        )

    def invoke(self, messages: list[BaseMessage]) -> Any:
        response = self._llm.invoke(
            [
                *messages,
                SystemMessage(
                    content=(
                        "Return valid JSON that matches this schema exactly, "
                        "with these exact field names and no wrapper keys:\n"
                        f"{json.dumps(self._schema.model_json_schema())}"
                    )
                ),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return self._schema.model_validate(json.loads(text))
        except ValidationError:
            # Some models wrap the object in an arbitrary key; try to unwrap it.
            data = json.loads(text)
            if isinstance(data, dict):
                for value in data.values():
                    if isinstance(value, dict):
                        try:
                            return self._schema.model_validate(value)
                        except ValidationError:
                            continue
            raise


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    should_quiz: bool
    quiz_topic: str
    quiz: list[dict[str, Any]] | None
    pending_answers: list[dict[str, Any]] | None
    evaluation: dict[str, Any] | None


def _history_text(messages: list[BaseMessage], limit: int = 12) -> str:
    recent = messages[-limit:]
    lines = []
    for message in recent:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        content = message.content if isinstance(message.content, str) else str(message.content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no prior conversation)"


def route_message(state: AgentState) -> dict[str, Any]:
    llm = StructuredLLM(RouterDecision)
    messages = state.get("messages") or []
    user_message = messages[-1].content if messages else ""
    decision = llm.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Conversation so far:\n{_history_text(messages)}"
                    f"\n\nUser message to route: {user_message}"
                )
            ),
        ]
    )
    topic = (decision.topic or "").strip()
    if topic.lower() in {"", "general", "general topic", "general knowledge", "it", "that", "this"}:
        topic = ""
    return {
        "should_quiz": bool(decision.should_quiz),
        "quiz_topic": topic,
    }


def after_router(state: AgentState) -> Literal["chat", "generate_quiz"]:
    return "generate_quiz" if state.get("should_quiz") else "chat"


async def chat_node(state: AgentState) -> AsyncIterator[dict[str, Any]]:
    llm = get_llm()
    messages = state.get("messages") or []
    system = SystemMessage(
        content="You are a helpful, concise assistant. Answer the user directly."
    )
    parts: list[str] = []
    async for chunk in llm.astream(
        [system, *messages[-get_settings().max_history_messages :]]
    ):
        parts.append(chunk.content if isinstance(chunk.content, str) else str(chunk.content))
        yield {"messages": [chunk]}
    yield {"messages": [AIMessage(content="".join(parts))]}


def _infer_topic(messages: list[BaseMessage]) -> str:
    """Ask the LLM for a concrete quiz subject from the conversation."""
    llm = StructuredLLM(TopicDecision)
    decision = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Give one concrete subject for a quiz based on this "
                    "conversation. Never answer with vague words like 'general' "
                    "or 'it'. If nothing is discussed, use 'general science'."
                )
            ),
            HumanMessage(content=f"Conversation:\n{_history_text(messages)}"),
        ]
    )
    topic = (decision.topic or "").strip()
    return topic or "general science"


def generate_quiz_node(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    messages = state.get("messages") or []
    topic = state.get("quiz_topic") or ""
    if not topic:
        topic = _infer_topic(messages)
    llm = StructuredLLM(QuizGenerate)
    quiz = llm.invoke(
        [
            SystemMessage(
                content=QUIZ_SYSTEM_PROMPT.format(
                    topic=topic, count=settings.quiz_question_count
                )
            ),
            HumanMessage(
                content=(
                    f"Conversation context:\n{_history_text(messages)}"
                    "\n\nGenerate the quiz now based on the user's request and this conversation."
                )
            ),
        ]
    )
    questions = [q.model_dump() for q in quiz.questions]
    quiz_topic = quiz.topic or topic
    intro = (
        f"Let's test your knowledge on {quiz_topic}. "
        f"Answer the {len(questions)} question(s) below, pick the best choice, "
        "and rate your confidence (1-100) for each."
    )
    return {
        "messages": [AIMessage(content=intro)],
        "quiz_topic": quiz_topic,
        "quiz": questions,
    }


def human_quiz_node(state: AgentState) -> Command[Literal["evaluate_quiz"]]:
    """Pause the graph and wait for the human to answer the quiz."""
    quiz = state.get("quiz") or []
    # The graph suspends here; whoever resumes it supplies the answers.
    answers = interrupt({"quiz": quiz})
    return Command(update={"pending_answers": answers}, goto="evaluate_quiz")


def evaluate_quiz_node(state: AgentState) -> dict[str, Any]:
    topic = state.get("quiz_topic") or "general knowledge"
    quiz_by_question = {q["question"]: q for q in (state.get("quiz") or [])}
    submitted = state.get("pending_answers") or []

    items: list[dict[str, Any]] = []
    for entry in submitted:
        source = quiz_by_question.get(entry["question"], {})
        choices = source.get("choices", entry.get("choices", []))
        correct_index = source.get("correct_index", entry.get("correct_index"))
        selected_index = entry["selected_index"]
        items.append(
            {
                "question": entry["question"],
                "choices": choices,
                "selected_index": selected_index,
                "selected": choices[selected_index] if selected_index < len(choices) else "",
                "correct": choices[correct_index] if correct_index is not None else "",
                "correct_index": correct_index,
                "is_correct": selected_index == correct_index,
                "confidence": entry["confidence"],
            }
        )

    score = sum(1 for item in items if item["is_correct"])
    total = len(items)

    llm = get_llm()
    structured = StructuredLLM(QuizEvaluation)
    evaluation = structured.invoke(
        [
            SystemMessage(content=EVAL_SYSTEM_PROMPT.format(topic=topic)),
            HumanMessage(
                content=(
                    "Quiz answers to evaluate:\n"
                    f"{items}\n\n"
                    f"Score is {score}/{total}. Analyze every item."
                )
            ),
        ]
    )
    evaluation_data = evaluation.model_dump()
    evaluation_data["score"] = score
    evaluation_data["total"] = total

    handoff = llm.invoke(
        [
            SystemMessage(
                content=HANDOFF_SYSTEM_PROMPT.format(
                    topic=topic, score=score, total=total
                )
            ),
            HumanMessage(content="Write the handoff message."),
        ]
    )
    handoff_text = handoff.content if isinstance(handoff, AIMessage) else str(handoff)
    summary = f"You scored {score}/{total} on {topic}.\n\n{evaluation.summary}\n\n{handoff_text}"

    return {
        "messages": [AIMessage(content=summary)],
        "evaluation": evaluation_data,
    }


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("router", route_message)
    graph.add_node("chat", chat_node)
    graph.add_node("generate_quiz", generate_quiz_node)
    graph.add_node("human_quiz", human_quiz_node)
    graph.add_node("evaluate_quiz", evaluate_quiz_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        after_router,
        {"chat": "chat", "generate_quiz": "generate_quiz"},
    )
    # chat_node is an async generator (streams tokens), so langgraph treats it
    # as an implicit routing node and edges must be declared conditionally.
    graph.add_conditional_edges("chat", lambda _: END, {END: END})
    graph.add_edge("generate_quiz", "human_quiz")
    graph.add_edge("evaluate_quiz", END)

    return graph


_compiled = None


def get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph().compile(checkpointer=InMemorySaver())
    return _compiled


def _interrupt_payload(state: Any) -> dict[str, Any] | None:
    tasks = getattr(state, "tasks", None) or ()
    for task in tasks:
        for item in getattr(task, "interrupts", ()) or ():
            return item.value
    return None


def _last_ai_message(messages: list[BaseMessage]) -> str:
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    return last_ai.content if last_ai else ""


def run_chat(thread_id: str, message: str) -> dict[str, Any]:
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )
    state = graph.get_state(config)
    payload = _interrupt_payload(state)
    return {
        "answer": _last_ai_message(result["messages"]),
        "pending_quiz": payload.get("quiz") if payload else None,
    }


async def stream_chat(thread_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
    """Stream graph events: token deltas, then a final quiz/answered event."""
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    async for event in graph.astream(
        {"messages": [HumanMessage(content=message)]},
        config=config,
        stream_mode="messages",
    ):
        chunk, _metadata = event
        node = (_metadata or {}).get("langgraph_node")
        if node != "chat":
            continue
        content = chunk.content if isinstance(chunk.content, str) else ""
        if content:
            yield {"type": "token", "content": content}

    state = graph.get_state(config)
    payload = _interrupt_payload(state)
    answer = _last_ai_message(state.values.get("messages", []))
    if payload:
        yield {"type": "quiz", "answer": answer, "questions": payload.get("quiz", [])}
    else:
        yield {"type": "done", "answer": answer}


def submit_answers(request: QuizSubmitRequest) -> dict[str, Any]:
    graph = get_graph()
    config = {"configurable": {"thread_id": request.thread_id}}
    state = graph.get_state(config)
    payload = _interrupt_payload(state)
    if not payload:
        return {"evaluation": None}

    quiz_by_question = {q["question"]: q for q in (payload.get("quiz") or [])}
    answers = [a.model_dump() for a in request.answers]
    for answer in answers:
        stored = quiz_by_question.get(answer["question"])
        if stored:
            # The answer key lives in graph state, not in the request.
            answer["choices"] = stored["choices"]
            answer["correct_index"] = stored["correct_index"]

    result = graph.invoke(Command(resume=answers), config=config)
    return {"evaluation": result.get("evaluation")}
