from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from app.agent.llm import StructuredLLM, get_llm
from app.agent.prompts import (
    AGENT_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT,
    HANDOFF_SYSTEM_PROMPT,
)
from app.agent.tools import TOOLS
from app.core.config import get_settings
from app.schemas.quiz import QuizEvaluation, QuizSubmitRequest


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    quiz_topic: str
    quiz: list[dict[str, Any]] | None
    pending_answers: list[dict[str, Any]] | None
    evaluation: dict[str, Any] | None


def agent_node(state: AgentState) -> dict[str, Any]:
    """LLM turn: answer directly or call the generate_quiz tool."""
    llm = get_llm().bind_tools(TOOLS)
    messages = state.get("messages") or []
    response = llm.invoke(
        [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),
            *messages[-get_settings().max_history_messages :],
        ]
    )
    return {"messages": [response]}


def after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


def after_tools(state: AgentState) -> Literal["human_quiz", "agent"]:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, ToolMessage) and last.name == "generate_quiz":
        return "human_quiz"
    return "agent"


def _quiz_tool_result(state: AgentState) -> dict[str, Any]:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, ToolMessage) and message.name == "generate_quiz":
            content = (
                message.content
                if isinstance(message.content, str)
                else str(message.content)
            )
            return json.loads(content)
    raise RuntimeError("generate_quiz tool did not return a quiz.")


def human_quiz_node(state: AgentState) -> Command[Literal["evaluate_quiz"]]:
    """Pause the graph and wait for the human to answer the generated quiz."""
    result = _quiz_tool_result(state)
    quiz = result.get("questions") or []
    topic = result.get("topic") or "general knowledge"
    # The graph suspends here; whoever resumes it supplies the answers.
    answers = interrupt({"quiz": quiz, "topic": topic})
    return Command(
        update={
            "quiz_topic": topic,
            "quiz": quiz,
            "pending_answers": answers,
        },
        goto="evaluate_quiz",
    )


def _format_evaluation(evaluation: dict[str, Any]) -> str:
    lines = [f"### Score: {evaluation['score']}/{evaluation['total']}", ""]
    for index, item in enumerate(evaluation.get("items") or [], start=1):
        verdict = (
            "✅ Correct"
            if item["is_correct"]
            else f"❌ Incorrect (correct: {item['correct']})"
        )
        lines.append(f"**{index}. {item['question']}**")
        lines.append("")
        lines.append(f"- Your answer: {item['chosen']} — {verdict}")
        lines.append(
            f"- Confidence: {item['confidence']}% — {item['confidence_calibration']}"
        )
        lines.append(f"- {item['explanation']}")
        lines.append("")
    lines.append("### Summary")
    lines.append("")
    lines.append(evaluation["summary"])
    return "\n".join(lines)


async def evaluate_quiz_node(state: AgentState) -> dict[str, Any]:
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
                "selected": choices[selected_index]
                if selected_index < len(choices)
                else "",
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
    messages = [
        SystemMessage(content=EVAL_SYSTEM_PROMPT.format(topic=topic)),
        HumanMessage(
            content=(
                "Quiz answers to evaluate:\n"
                f"{items}\n\n"
                f"Score is {score}/{total}. Analyze every item."
            )
        ),
    ]
    writer = get_stream_writer()
    writer({"type": "status", "content": "Grading your answers…"})

    evaluation = await asyncio.to_thread(structured.invoke, messages)
    evaluation_data = evaluation.model_dump()
    evaluation_data["score"] = score
    evaluation_data["total"] = total

    report = _format_evaluation(evaluation_data)
    for line in report.splitlines(keepends=True):
        writer({"type": "token", "content": line})

    writer({"type": "token", "content": "\n\n"})
    handoff_text = ""
    async for chunk in llm.astream(
        [
            SystemMessage(
                content=HANDOFF_SYSTEM_PROMPT.format(
                    topic=topic, score=score, total=total
                )
            ),
            HumanMessage(content="Write the handoff message."),
        ]
    ):
        delta = chunk.content if isinstance(chunk.content, str) else ""
        if delta:
            handoff_text += delta
            writer({"type": "token", "content": delta})

    summary = f"{report}\n\n{handoff_text}"
    return {
        "messages": [AIMessage(content=summary)],
        "evaluation": evaluation_data,
    }


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("human_quiz", human_quiz_node)
    graph.add_node("evaluate_quiz", evaluate_quiz_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        after_agent,
        {"tools": "tools", END: END},
    )
    graph.add_conditional_edges(
        "tools",
        after_tools,
        {"human_quiz": "human_quiz", "agent": "agent"},
    )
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


def _quiz_intro(payload: dict[str, Any] | None) -> str:
    if not payload:
        return ""
    questions = payload.get("quiz") or []
    topic = payload.get("topic") or "your topic"
    return (
        f"Let's test your knowledge on {topic}. "
        f"Answer the {len(questions)} question(s) below, pick the best choice, "
        "and rate your confidence (1-100) for each."
    )


async def stream_chat(thread_id: str, message: str) -> AsyncIterator[dict[str, Any]]:
    """Stream graph events: token deltas, tool calls, then a final quiz/answered event."""
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    emitted_tools: set[str] = set()
    async for event in graph.astream(
        {"messages": [HumanMessage(content=message)]},
        config=config,
        stream_mode="messages",
    ):
        chunk, metadata = event
        node = (metadata or {}).get("langgraph_node")
        if node != "agent":
            continue

        for tool_call in getattr(chunk, "tool_call_chunks", None) or ():
            call_id = tool_call.get("id") or tool_call.get("name")
            if call_id and call_id not in emitted_tools and tool_call.get("name"):
                emitted_tools.add(call_id)
                yield {"type": "tool", "name": tool_call["name"]}

        content = chunk.content if isinstance(chunk.content, str) else ""
        if content:
            yield {"type": "token", "content": content}

    state = graph.get_state(config)
    payload = _interrupt_payload(state)
    answer = _last_ai_message(state.values.get("messages", [])) or _quiz_intro(payload)
    if payload:
        yield {"type": "quiz", "answer": answer, "questions": payload.get("quiz", [])}
    else:
        yield {"type": "done", "answer": answer}


async def stream_answers(request: QuizSubmitRequest) -> AsyncIterator[dict[str, Any]]:
    """Stream the evaluation report as token events, then a final evaluation event."""
    graph = get_graph()
    config = {"configurable": {"thread_id": request.thread_id}}
    state = graph.get_state(config)
    payload = _interrupt_payload(state)
    if not payload:
        yield {
            "type": "error",
            "detail": "Graph is not waiting for quiz answers on this thread.",
        }
        return

    quiz_by_question = {q["question"]: q for q in (payload.get("quiz") or [])}
    answers = [a.model_dump() for a in request.answers]
    for answer in answers:
        stored = quiz_by_question.get(answer["question"])
        if stored:
            # The answer key lives in graph state, not in the request.
            answer["choices"] = stored["choices"]
            answer["correct_index"] = stored["correct_index"]
    async for event in graph.astream(
        Command(resume=answers), config=config, stream_mode="custom"
    ):
        yield event

    state = graph.get_state(config)
    evaluation = state.values.get("evaluation")
    if evaluation:
        yield {"type": "evaluation", "evaluation": evaluation}
