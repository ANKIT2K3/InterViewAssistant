import os
from functools import lru_cache
from langchain_openai import ChatOpenAI


class LLMConfigError(RuntimeError):
    """Raised when LLM configuration (API key etc.) is missing."""


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """
    Return a cached ChatOpenAI instance.

    Uses:
    - OPENAI_API_KEY (required)
    - LLM_MODEL (optional, default: gpt-4.1-mini)
    - LLM_TEMPERATURE (optional, default: 0.4)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMConfigError("OPENAI_API_KEY not found in environment variables.")

    model = os.getenv("LLM_MODEL", "gpt-4.1-mini")
    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.4"))
    except ValueError:
        temperature = 0.4

    return ChatOpenAI(
        model=model,
        temperature=temperature,
    )
