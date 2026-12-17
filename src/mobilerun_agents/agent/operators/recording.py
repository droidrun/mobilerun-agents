"""Select run-local recording without taking ownership of the phone."""

from abc import abstractmethod
from collections.abc import Collection, Sequence
from copy import copy
from typing import Self, TypeVar

from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import NATIVE_NAMES, Device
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
        extensions: Sequence[Extension] = (),
        resources: Sequence[object] | None = None,
        tools: Sequence[Tool] | None = None,
        native_names: Collection[str] | None = None,
    ) -> None:
        super().__init__(extensions=extensions, resources=resources or ())
        self._local_tools = tuple(tools or ())
        if native_names is None:
            native_names = (
                NATIVE_NAMES if tools is None and resources is None and not extensions else ()
            )
        self._native_names = tuple(native_names)

    def with_masking(
        self,
        *,
        screen_resources: Sequence[object] = (),
        mask_screens: bool = False,
        mask_recordings: bool = False,
    ) -> Self:
        """Copy the operator with extra screen-only credentials and masking enabled."""
        cloned = copy(self)
        cloned._screen_resources = (*self._screen_resources, *screen_resources)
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
