"""Explicit tool schemas and a value-free invocation boundary."""

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from mobilerun.errors.tools import ToolInvocationError
from pydantic import BaseModel, JsonValue, TypeAdapter

from mobilerun_agents.errors import ToolArgumentsError, ToolCompilationError


@dataclass(frozen=True)
class Tool:
    """An async handler with validated keyword arguments and a JSON-safe result."""

    name: str
    arguments: type[BaseModel] = field(repr=False)
    handler: Callable[..., Awaitable[object]] = field(repr=False)
    returns: object = field(kw_only=True, repr=False)
    description: str = field(default="", kw_only=True, repr=False)
    _before_invoke: Callable[[], None] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _return_adapter: TypeAdapter[Any] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.arguments, type) or not issubclass(self.arguments, BaseModel):
            raise ToolCompilationError(f"Expected a Pydantic argument model for '{self.name}'")
        if not inspect.iscoroutinefunction(self.handler):
            raise ToolCompilationError(f"Expected an async handler for '{self.name}'")
        object.__setattr__(self, "_return_adapter", TypeAdapter(cast(Any, self.returns)))

    @property
    def input_schema(self) -> dict[str, Any]:
        """JSON Schema accepted by the tool."""
        return {**self.arguments.model_json_schema(), "title": self.name}

    @property
    def output_schema(self) -> dict[str, Any]:
        """JSON Schema for the serialized result."""
        return self._return_adapter.json_schema(mode="serialization")

    def validate(self, arguments: Mapping[str, object]) -> BaseModel:
        """Validate wire arguments without dispatching the tool."""
        try:
            if not isinstance(arguments, Mapping) or any(
                not isinstance(key, str) for key in arguments
            ):
                raise TypeError("Expected an object with string keys")
            return self.arguments.model_validate_json(
                json.dumps(dict(arguments), allow_nan=False), strict=True
            )
        # Do not chain raw exceptions that may contain argument values.
        except Exception:  # nosec B110
            pass
        raise ToolArgumentsError(f"Invalid arguments for '{self.name}'") from None

    async def invoke(self, arguments: Mapping[str, object]) -> JsonValue:
        """Validate, authorize if in a toolset, and run the tool once."""
        parsed = self.validate(arguments)
        if self._before_invoke is not None:
            self._before_invoke()
        try:
            result = await self.handler(**dict(parsed))
        except Exception as error:
            failure = ToolInvocationError.from_exception(f"Tool '{self.name}' failed", error)
        else:
            try:
                validated = self._return_adapter.validate_python(result, strict=True)
                return cast(
                    JsonValue,
                    json.loads(self._return_adapter.dump_json(validated, warnings="error")),
                )
            except Exception as error:
                failure = ToolInvocationError.from_exception(
                    f"Invalid result from '{self.name}'", error
                )
        raise failure from None
