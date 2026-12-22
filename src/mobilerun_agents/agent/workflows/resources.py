"""Inject one live run session and workflow-local memory into LlamaIndex."""

from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from llama_index.core.memory import Memory
from mobilerun.core.operator.bindings import RunFacts
from mobilerun.models.context import ContextItem
from workflows.resource import Resource, ResourceManager

from .core.snapshot import StepScreen, StepSnapshot

if TYPE_CHECKING:
    from mobilerun_agents.agent.tools.registry import ToolRegistry


ContextSupplier = Callable[[], Awaitable[Sequence[ContextItem]]]


def screen_location(snapshot: StepSnapshot) -> tuple[str | None, str | None]:
    package = snapshot.ui.phone_state.get("packageName")
    activity = snapshot.ui.phone_state.get("activityName")
    return package if isinstance(package, str) else None, (
        activity if isinstance(activity, str) else None
    )


@dataclass(frozen=True)
class RunSession:
    facts: RunFacts
    screen: StepScreen
    registry: "ToolRegistry"
    collect_steps: Callable[[], AbstractContextManager[list[int]]] | None = None
    context_supplier: ContextSupplier | None = None

    @property
    def platform(self) -> str:
        return self.facts.platform

    async def observe(self, *, screenshot: bool | None = None) -> StepSnapshot:
        items = await self.context_supplier() if self.context_supplier is not None else ()
        return await self.screen.observe(screenshot=screenshot, device_context=items)


def _memory() -> Memory:
    raise RuntimeError("Bind the run's memory with run_resources()")


def _session() -> RunSession:
    raise RuntimeError("Bind the run session with run_resources()")


_memory_resource = Resource(_memory)
_session_resource = Resource(_session)

MemoryResource = Annotated[Memory, _memory_resource]
SessionResource = Annotated[RunSession, _session_resource]


async def run_resources(session: RunSession, memory: Memory) -> ResourceManager:
    manager = ResourceManager()
    await manager.set(_memory_resource.name, memory)
    await manager.set(_session_resource.name, session)
    return manager
