"""Live resources shared by one agent run."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mobilerun_core import AsyncDevice

from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.models.workflows.step import StepSnapshot

if TYPE_CHECKING:
    from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher


@dataclass(frozen=True)
class RunSession:
    device: AsyncDevice
    screen: StepScreen
    registry: "RunToolDispatcher"

    @property
    def platform(self) -> str:
        return self.device.info().platform

    async def observe(self, *, screenshot: bool | None = None) -> StepSnapshot:
        items = await self.registry.resource_tools.context()
        return await self.screen.observe(screenshot=screenshot, device_context=items)
