"""Structura: Pydantic-enforced LLM outputs with validated tools,
retry-on-error re-asking, and validation-failure logging."""

from .agent import AgentResult, StructuraAgent
from .errors import MaxRetriesExceeded, ModelRefusal, RunStopped, StructuraError
from .llm import LLMBackend, LLMResponse, ToolCall
from .logging_utils import ValidationLogger
from .ollama_backend import OllamaBackend
from .parsing import extract_json
from .tools import Tool, tool

__all__ = [
    "AgentResult",
    "LLMBackend",
    "LLMResponse",
    "MaxRetriesExceeded",
    "ModelRefusal",
    "OllamaBackend",
    "RunStopped",
    "StructuraAgent",
    "StructuraError",
    "Tool",
    "ToolCall",
    "ValidationLogger",
    "extract_json",
    "tool",
]
