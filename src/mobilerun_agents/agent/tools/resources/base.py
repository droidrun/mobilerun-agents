"""Base adapter for exposing a borrowed resource to an agent."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from types import MethodType, UnionType
from typing import (
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    TypeVar,
    Union,
    final,
    get_args,
    get_origin,
    get_type_hints,
)

from mobilerun_core import AsyncDevice, Credentials, Mailbox, PhoneNumber, Resource, Secret
from pydantic import SecretBytes, SecretStr

from mobilerun_agents.agent.tools.resources.tool import Tool
from mobilerun_agents.errors import ToolCompilationError
from mobilerun_agents.models.agent.context import ContextItem
from mobilerun_agents.utils.tools.arguments import argument_model

R = TypeVar("R", bound=Resource, covariant=True)


@dataclass(frozen=True, init=False)
class ResourceTools(Generic[R]):
    """Register a prefix and optional public context for a resource interface."""

    family: ClassVar[str]
    _projections: ClassVar[Mapping[str, str]] = {}
    _extras: ClassVar[Mapping[str, str]] = {}
    resource: R = field(repr=False)
    name: str
    _operations: tuple[tuple[Tool, tuple[str, ...]], ...] = field(init=False, repr=False)

    def __init__(self, resource: R, *, name: str | None = None) -> None:
        name = self.family if name is None else name
        object.__setattr__(self, "resource", resource)
        object.__setattr__(self, "name", name)

    def _compile(self, interface: type[Resource], selected: list[MethodType] | None) -> None:
        """Compile only registered interface members, plus trusted projections."""
        methods = dict(inspect.getmembers_static(interface, inspect.iscoroutinefunction))
        # A projection may opt an optional concrete method into the interface.
        for name in self._projections.keys() - methods.keys():
            definition = inspect.getattr_static(type(self.resource), name, None)
            if inspect.iscoroutinefunction(definition):
                methods[name] = definition
        operations = []
        requested = (
            {name: None for name in sorted(methods)}
            if selected is None
            else {method.__name__: method for method in selected}
        )
        is_vault = isinstance(self.resource, Credentials)
        for name, method in requested.items():
            projection = self._projections.get(name)
            if (
                name not in methods
                or name.startswith("_")
                or {"aclose", "close", "release", "delete", "upload"}.intersection(name.split("_"))
                or (name == "send" and isinstance(self.resource, (Mailbox, PhoneNumber)))
                or (
                    name == "messages"
                    and isinstance(self.resource, (Mailbox, PhoneNumber))
                    and projection is None
                )
                or (is_vault and (name != "type_secret" or projection is None))
            ):
                if method is not None:
                    raise ToolCompilationError(
                        f"Method '{name}' is not an allowed resource operation"
                    )
                continue
            definition = methods[name]
            handler = None
            try:
                handler = getattr(self.resource, name, None)
            except Exception:
                pass
            if not inspect.iscoroutinefunction(handler) or (
                method is not None
                and (not inspect.ismethod(handler) or handler.__func__ is not method.__func__)
            ):
                raise ToolCompilationError(f"Invalid implementation of '{self.name}.{name}'")
            if projection is not None:
                handler = getattr(self, projection)
                definition = handler.__func__
            operation = ResourceTools._compile_operation(self, name, definition, handler)
            if operation is not None:
                operations.append(operation)
            elif method is not None:
                raise ToolCompilationError(f"Method '{name}' is not an allowed resource operation")
        if selected is None:
            for name, extra in self._extras.items():
                if is_vault and name != "list":
                    continue
                handler = getattr(self, extra)
                operation = ResourceTools._compile_operation(self, name, handler.__func__, handler)
                if operation is not None:
                    operations.append(operation)
        object.__setattr__(self, "_operations", tuple(operations))

    def _compile_operation(
        self, name: str, definition: Callable[..., Any], handler: Callable[..., Any]
    ) -> tuple[Tool, tuple[str, ...]] | None:
        canonical = f"{self.name}.{name}"
        hints = None
        try:
            hints = get_type_hints(
                definition, localns={"AsyncDevice": AsyncDevice}, include_extras=True
            )
        except Exception:
            pass
        if hints is None:
            raise ToolCompilationError(f"Cannot resolve annotations for '{canonical}'")
        returns = hints.get("return", inspect.Signature.empty)
        if _contains_secret(returns):
            return None
        if returns is inspect.Signature.empty:
            raise ToolCompilationError(f"Expected a return annotation for '{canonical}'")
        fields: dict[str, Any] = {}
        injected = []
        for param in tuple(inspect.signature(definition).parameters.values())[1:]:
            annotation = hints.get(param.name)
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            if param.kind != param.POSITIONAL_ONLY:
                if annotation is AsyncDevice:
                    injected.append(param.name)
                    continue
                if _json_scalar(annotation):
                    default = ... if param.default is param.empty else param.default
                    fields[param.name] = (annotation, default)
                    continue
            if param.default is param.empty:
                raise ToolCompilationError(
                    f"'{canonical}' parameter '{param.name}' must accept a JSON scalar or injected device by keyword"
                )
        try:
            inspect.signature(handler).bind(**dict.fromkeys((*fields, *injected)))
            arguments = argument_model(canonical, fields)
            tool = Tool(
                canonical,
                arguments,
                handler,
                returns=returns,
                description=inspect.getdoc(definition) or "",
            )
            # Force schema validation now, before the tool can reach a model.
            _ = tool.input_schema, tool.output_schema
        except Exception:
            pass
        else:
            return tool, tuple(injected)
        raise ToolCompilationError(f"Invalid tool signature or schema for '{canonical}'")

    @final
    def tools(self, device: AsyncDevice | None) -> list[Tool]:
        """Inject the run's device without executing any operation."""
        return [
            (
                replace(tool, handler=partial(tool.handler, **dict.fromkeys(injected, device)))
                if injected
                else tool
            )
            for tool, injected in self._operations
            if device is not None or not injected
        ]

    async def context(self) -> list[ContextItem]:
        """Return public facts only, never resource or credential values."""
        return []


def _json_scalar(annotation: object) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _json_scalar(get_args(annotation)[0])
    if origin is Literal:
        return all(
            type(value) in (str, int, float, bool, type(None)) for value in get_args(annotation)
        )
    if origin in (Union, UnionType):
        return all(_json_scalar(arm) for arm in get_args(annotation))
    return annotation in (str, int, float, bool, type(None))


def _contains_secret(annotation: object) -> bool:
    if isinstance(annotation, type) and issubclass(annotation, (Secret, SecretStr, SecretBytes)):
        return True
    if get_origin(annotation) is Annotated:
        return _contains_secret(get_args(annotation)[0])
    return any(_contains_secret(arm) for arm in get_args(annotation))
