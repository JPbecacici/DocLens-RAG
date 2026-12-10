from typing import Any
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import Settings


class APIKeyMissingError(RuntimeError):
    """Raised when Gemini models are invoked without a configured API key."""


def ensure_api_key(settings: Settings) -> str:
    """Validate that a Gemini API key is configured, otherwise raise APIKeyMissingError."""
    if not settings.is_api_key_configured:
        raise APIKeyMissingError(
            "Configure GOOGLE_API_KEY no arquivo .env para usar os modelos Gemini."
        )
    return settings.resolved_api_key


def get_chat_model(
    settings: Settings,
    temperature: float = 0.1,
    reasoning_effort: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Instantiate ChatGoogleGenerativeAI lazily with the configured Gemini chat model."""
    api_key = ensure_api_key(settings)
    effort = reasoning_effort or settings.gemini_thinking_level
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=api_key,
        temperature=temperature,
        reasoning_effort=effort,
    )


def get_fast_model(settings: Settings, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Instantiate fast lightweight Gemini model for query rewrite and context grading."""
    api_key = ensure_api_key(settings)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_fast_model,
        google_api_key=api_key,
        temperature=temperature,
        reasoning_effort="minimal",
    )


def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Instantiate GoogleGenerativeAIEmbeddings lazily with gemini-embedding-001."""
    api_key = ensure_api_key(settings)
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=api_key,
    )


def extract_text(message_or_chunk: Any) -> str:
    """Extract plain text from LangChain AIMessage or AIMessageChunk across SDK content formats."""
    text_attr = getattr(message_or_chunk, "text", None)
    if isinstance(text_attr, str) and text_attr:
        return text_attr

    content = getattr(message_or_chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                val = item.get("text", "")
                if isinstance(val, str):
                    parts.append(val)
        return "".join(parts)
    return ""
