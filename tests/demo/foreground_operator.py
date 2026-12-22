"""A model-free operator whose instruction is the exact app ID to bring to the foreground."""

import asyncio
from typing import TypeVar

from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import Device
from mobilerun.models import ExecutionResult
from pydantic import BaseModel

PLUGIN_API_VERSION = 1
T = TypeVar("T", bound=BaseModel)


class ForegroundOperator(Operator):
    async def do(
        self,
        device: Device,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult[T]:
        self.preflight(device)
        if output is not None:
            raise ValueError("This example accepts only an app ID and returns plain text")

        actions = self.bound_actions(
            device, native_names=None, tools_supplied=False, wait_duration=1
        )
        start = next((action for action in actions if action.name == "start_app"), None)
        limit = 2 if max_steps is None else max_steps
        steps = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (10 if timeout is None else timeout)
        async with asyncio.timeout_at(deadline):
            while True:
                screen = await device.observe(screenshot=False)
                if loop.time() >= deadline:
                    raise TimeoutError
                reached = bool(screen.focused_app) and screen.focused_app == instruction
                if not screen.focused_app:
                    answer = "Foreground app unavailable"
                    break
                if reached:
                    answer = "App is in the foreground"
                    break
                if start is None:
                    answer = "start_app unavailable"
                    break
                if steps >= limit:
                    answer = "Step limit reached"
                    break
                await start.invoke({"app_id": instruction}, None)
                steps += 1

        return ExecutionResult(device=device.id, success=reached, answer=answer, steps=steps)
