from __future__ import annotations


class StructuraError(Exception):
    """Base error for the Structura agent."""


class JSONExtractionError(StructuraError):
    """The model's text did not contain a parseable JSON value."""


class MaxRetriesExceeded(StructuraError):
    """The model never produced output that passed validation."""

    def __init__(self, message: str, failures: list[dict], messages: list[dict] | None = None):
        super().__init__(message)
        self.failures = failures
        self.messages = messages or []


class ModelRefusal(StructuraError):
    """The model declined the request (stop_reason == "refusal")."""


class RunStopped(MaxRetriesExceeded):
    """The run hit its time limit or was cancelled before a valid answer."""
