"""Task-local authorization for value-free tool dispatch metadata."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from mobilerun_agents.models.tools.tool_call import ToolCallInfo

_guards: ContextVar[tuple[Callable[[ToolCallInfo], None], ...]] = ContextVar(
    "tool_guards", default=()
)


@contextmanager
def tool_dispatch_guard(predicate: Callable[[ToolCallInfo], None]) -> Iterator[None]:
    """Run a value-free, task-local authorization check before tool dispatch."""
    token = _guards.set((*_guards.get(), predicate))
    try:
        yield
    finally:
        _guards.reset(token)


def authorize_tool(info: ToolCallInfo) -> None:
    """Run the active guards against a tool's value-free metadata."""
    for predicate in _guards.get():
        predicate(info)
