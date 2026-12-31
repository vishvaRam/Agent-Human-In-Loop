import asyncio
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import app.agent.graph as graph_module
import app.agent.tools as tools_module
from app.schemas.quiz import QuizEvaluation, QuizGenerate, QuizQuestion, QuizSubmitRequest


class FakeAgentLLM(FakeListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        text = " ".join(str(m.content) for m in messages)
        if "quiz" in messages[-1].content.lower() and "wrapping up a quiz" not in text:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "generate_quiz", "args": {"topic": "Python"}, "id": "c1"}
                    ],
                )
            )
        elif "wrapping up a quiz" in text:
            for word in ["Keep ", "practicing ", "Python!"]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=word))
        else:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Hello from fake."))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = messages[-1].content if isinstance(messages[-1].content, str) else ""
        if "quiz" in text.lower():
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "generate_quiz", "args": {"topic": "Python"}, "id": "c2"}
                ],
            )
        else:
            msg = AIMessage(content="Hello from fake.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        if self.schema is QuizGenerate:
            return QuizGenerate(
                topic="Python",
                questions=[
                    QuizQuestion(
                        question="What does len() return?",
                        choices=["length", "type"],
                        correct_index=0,
                    )
                ],
            )
        if self.schema is QuizEvaluation:
            return QuizEvaluation(
                topic="Python",
                score=1,
                total=1,
                items=[
                    {
                        "question": "What does len() return?",
                        "chosen": "length",
                        "correct": "length",
                        "is_correct": True,
                        "confidence": 90,
                        "explanation": "len returns item count.",
                        "confidence_calibration": "Well calibrated.",
                    }
                ],
                summary="Nice work.",
            )
        raise AssertionError(self.schema)


async def main():
    fake = FakeAgentLLM(responses=[])
    graph_module.get_llm = lambda: fake
    graph_module.StructuredLLM = FakeStructured
    tools_module.StructuredLLM = FakeStructured

    cfg = {"configurable": {"thread_id": "s1"}}
    chat_events = [e async for e in graph_module.stream_chat("s1", "quiz me on Python")]
    print("CHAT EVENTS:", [e["type"] for e in chat_events])

    payload = graph_module._interrupt_payload(graph_module.get_graph().get_state(cfg))
    request = QuizSubmitRequest(
        thread_id="s1",
        answers=[
            {
                "question": payload["quiz"][0]["question"],
                "selected_index": 0,
                "confidence": 90,
            }
        ],
    )
    eval_events = [e async for e in graph_module.stream_answers(request)]
    print("EVAL EVENT TYPES:", [e["type"] for e in eval_events])
    tokens = [e["content"] for e in eval_events if e["type"] == "token"]
    print("TOKEN COUNT:", len(tokens))
    print("REPORT START:", "".join(tokens)[:180].replace("\n", " | "))
    print("REPORT END:", "".join(tokens)[-80:].replace("\n", " | "))
    final = next(e for e in eval_events if e["type"] == "evaluation")
    print("EVALUATION:", final["evaluation"]["score"], final["evaluation"]["total"])

    # Verify non-streaming submit still works on another thread.
    graph_module.run_chat("s2", "quiz me on Python")
    payload2 = graph_module._interrupt_payload(
        graph_module.get_graph().get_state({"configurable": {"thread_id": "s2"}})
    )
    res = graph_module.submit_answers(
        QuizSubmitRequest(
            thread_id="s2",
            answers=[
                {
                    "question": payload2["quiz"][0]["question"],
                    "selected_index": 0,
                    "confidence": 80,
                }
            ],
        )
    )
    print("NON-STREAM SUBMIT:", res["evaluation"]["score"])


asyncio.run(main())
