import json
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings


def get_llm() -> ChatOpenAI:
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=settings.llm_temperature,
        default_headers={
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": settings.app_name,
        },
    )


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
