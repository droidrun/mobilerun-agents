from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, overload

from .tool import Tool


@overload
def tool(fn: Callable[..., Awaitable[Any]], *, alone: bool = False) -> Tool: ...


@overload
def tool(
    fn: None = None, *, alone: bool = False
) -> Callable[[Callable[..., Awaitable[Any]]], Tool]: ...


def tool(
    fn: Callable[..., Awaitable[Any]] | None = None,
    *,
    alone: bool = False,
) -> Tool | Callable[[Callable[..., Awaitable[Any]]], Tool]:
    """Declare an async tool; Context and Device are injected at execution."""

    def declare(function: Callable[..., Awaitable[Any]]) -> Tool:
        return replace(Tool.from_callable(function), alone=alone)

    return declare if fn is None else declare(fn)
