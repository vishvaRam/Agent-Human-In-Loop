from langchain_openai import ChatOpenAI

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
