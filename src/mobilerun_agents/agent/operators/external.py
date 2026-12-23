"""Run an operator registered by an installed package."""

from collections.abc import Sequence
from copy import copy
from functools import cached_property
from typing import Self, TypeVar

from mobilerun.core.operator import CloudAgentOperator, Operator, create_operator, load_operator
from mobilerun.core.operator.bindings import Device
from mobilerun.core.operator.helpers.selection import select_tools
from mobilerun.models.results import ExecutionResult
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ExternalOperator(Operator):
    """Borrow tools and delegate to one installed operator instance."""

    def __init__(
        self,
        plugin: str,
        *,
        tools: Sequence[object] | None = None,
        extensions: Sequence[object] | None = None,
    ) -> None:
        super().__init__(tools=select_tools(tools, extensions, stacklevel=3))
        self._plugin = plugin
        # Bind mutable domain handles now, before the caller can retarget them.
        if self.resources:
            _ = self._operator

    def __copy__(self) -> Self:
        clone = super().__copy__()
        if "_operator" in self.__dict__:
            clone._operator = copy(self._operator)
        return clone

    @cached_property
    def _operator(self) -> Operator:
        factory = load_operator(self._plugin)
        selection = self.selection
        if selection is None and not issubclass(factory, CloudAgentOperator):
            selection = ()
        return create_operator(factory, selection)

    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        # The plug-in's public entry point validates the pairing before dispatch.
        return await self._operator.do(
            device, instruction, output=output, max_steps=max_steps, timeout=timeout
        )
