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

        actions = self.bound_actions(device, native_names=None, wait_duration=1)
        start = next((action for action in actions if action.name == "start_app"), None)
        limit = 2 if max_steps is None else max_steps
        steps = 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (10 if timeout is None else timeout)
        waiting_for_focus = False
        timer = asyncio.timeout_at(deadline)
        try:
            async with timer:
                while True:
                    screen = await device.observe(screenshot=False)
                    if not screen.focused_app:
                        waiting_for_focus = True
                        await asyncio.sleep(0.1)
                        continue
                    waiting_for_focus = False
                    if loop.time() >= deadline:
                        raise TimeoutError
                    reached = screen.focused_app == instruction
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
        except TimeoutError:
            if not (waiting_for_focus and timer.expired()):
                raise
            reached = False
            answer = "Foreground app unavailable"

        return ExecutionResult(device=device.id, success=reached, answer=answer, steps=steps)
