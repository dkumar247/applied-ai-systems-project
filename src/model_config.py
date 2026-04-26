"""Shared configuration for the project LLM integration."""

MODEL_PROVIDER = "Google Gemini"
MODEL_NAME = "gemini-2.5-flash"
API_KEY_ENV_VAR = "GEMINI_API_KEY"


def rag_label() -> str:
    """Short label used in CLI/UI copy."""
    return f"RAG + {MODEL_PROVIDER}"
