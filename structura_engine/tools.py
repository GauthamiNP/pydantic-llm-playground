"""Tools with Pydantic-validated inputs AND outputs."""
from __future__ import annotations

import inspect
import typing
from typing import Any, Callable, Generic, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

In = TypeVar("In", bound=BaseModel)
Out = TypeVar("Out")


class Tool(Generic[In, Out]):
    """A function the model can call.

    ``input_model`` validates the model's arguments; ``output_model`` validates
    whatever the function returns (e.g. a third-party API response) before it
    is shown to the model. Either failure is reported back as an error result
    and logged.
    """

    def __init__(
        self,
        fn: Callable[[In], Any],
        *,
        input_model: type[In],
        output_model: Any = None,
        name: str | None = None,
        description: str | None = None,
    ):
        self.fn = fn
        self.input_model = input_model
        self.output_model = output_model
        self.output_adapter = TypeAdapter(output_model) if output_model is not None else None
        self.name = name or fn.__name__
        self.description = description or inspect.getdoc(fn) or self.name

    def spec(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        return {"name": self.name, "description": self.description, "input_schema": schema}

    def validate_input(self, raw: Any) -> In:
        if isinstance(raw, str):
            return self.input_model.model_validate_json(raw)
        return self.input_model.model_validate(raw)

    def validate_output(self, raw: Any) -> Any:
        if self.output_adapter is None:
            return raw
        return self.output_adapter.validate_python(raw)

    def dump_output(self, value: Any) -> str:
        if self.output_adapter is None:
            return value if isinstance(value, str) else str(value)
        return self.output_adapter.dump_json(value).decode()

    def __call__(self, args: In) -> Any:
        return self.fn(args)


def tool(
    *,
    output_model: Any = None,
    name: str | None = None,
    description: str | None = None,
):
    """Decorator: infer ``input_model`` from the function's single annotated arg.

    >>> class Args(BaseModel):
    ...     name: str
    >>> @tool(output_model=dict)
    ... def lookup(args: Args) -> dict: ...
    """

    def wrap(fn: Callable) -> Tool:
        params = list(inspect.signature(fn).parameters)
        hints = typing.get_type_hints(fn)  # resolves string annotations
        arg_type = hints.get(params[0]) if len(params) == 1 else None
        if not (inspect.isclass(arg_type) and issubclass(arg_type, BaseModel)):
            raise TypeError(f"{fn.__name__} must take exactly one Pydantic model argument")
        return Tool(
            fn,
            input_model=arg_type,
            output_model=output_model,
            name=name,
            description=description,
        )

    return wrap


__all__ = ["Tool", "tool", "ValidationError"]
