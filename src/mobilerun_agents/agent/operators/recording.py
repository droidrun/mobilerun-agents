"""Select run-local recording without taking ownership of the phone."""

from abc import abstractmethod
from collections.abc import Awaitable, Callable, Collection, Sequence
from copy import copy
from inspect import isfunction
from typing import Any, Self, TypeVar

from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import Device
from mobilerun.core.runs import ActionRecording
from mobilerun.models.results import ExecutionResult
from pydantic import BaseModel

from mobilerun_agents.agent.tools import Tool

T = TypeVar("T", bound=BaseModel)


class RecordingOperator(Operator):
    """Agent operator that can borrow run evidence for a single invocation."""

    _screen_resources: tuple[object, ...]
    _mask_screens: bool
    _mask_recordings: bool

    def __init__(
        self,
        *,
        extensions: Sequence[object] | None = None,
        tools: Sequence[Tool | Callable[..., Awaitable[Any]]] | None = None,
        native_names: Collection[str] | None = None,
    ) -> None:
        super().__init__(extensions=extensions)
        local_tools: list[Tool] = []
        if tools is not None:
            for item in tools:
                if isinstance(item, Tool):
                    local_tools.append(item)
                elif isfunction(item):
                    local_tools.append(Tool.from_callable(item))
                else:
                    raise TypeError(
                        "tools= takes async functions. "
                        "Wrap a method of your own object with tool(...). "
                        "Pass devices, mailboxes and other domain objects in extensions=."
                    )
        self._local_tools = None if tools is None else tuple(local_tools)
        self._native_names = None if native_names is None else tuple(native_names)

    def with_masking(
        self,
        *,
        screen_extensions: Sequence[object] = (),
        mask_screens: bool = False,
        mask_recordings: bool = False,
    ) -> Self:
        """Copy the operator with extra screen-only credentials and masking enabled."""
        cloned = copy(self)
        cloned._screen_resources = (*self._screen_resources, *screen_extensions)
        cloned._mask_screens = self._mask_screens or mask_screens
        cloned._mask_recordings = self._mask_recordings or mask_recordings
        return cloned

    async def do(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        recorder: ActionRecording | None = None,
    ) -> ExecutionResult[T]:
        """Execute using an already-entered recorder."""
        if recorder is None:
            return await super().do(
                device, instruction, output=output, max_steps=max_steps, timeout=timeout
            )
        self.preflight(device)
        return await self._execute(
            device,
            instruction,
            output=output,
            max_steps=max_steps,
            timeout=timeout,
            recorder=recorder,
        )

    @abstractmethod
    async def _execute(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        recorder: ActionRecording | None = None,
    ) -> ExecutionResult[T]: ...
