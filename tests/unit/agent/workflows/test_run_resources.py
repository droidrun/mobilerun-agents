import asyncio

from mobilerun.core.operator.bindings import NATIVE_NAMES
from mobilerun.core.screen import ScreenProvider
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.operators.consumers import prepare_tools
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.agent.workflows.resources import (
    MemoryResource,
    RunSession,
    SessionResource,
    run_resources,
)
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import fake_device


class Again(Event):
    pass


class Probe(Workflow):
    @step
    async def start(
        self,
        ev: StartEvent,
        memory: MemoryResource,
        session: SessionResource,
    ) -> Again:
        self.first = (session.facts, memory, session)
        return Again()

    @step
    async def end(self, ev: Again, memory: MemoryResource, session: SessionResource) -> StopEvent:
        assert all(
            actual is expected
            for actual, expected in zip((session.facts, memory, session), self.first, strict=True)
        )
        return StopEvent(result=memory.session_id)


def test_prebuilt_resources_are_injected_per_workflow_and_child():
    async def run():
        device = fake_device()
        first = RunMemory.for_executor(MobileConfig(), "android")
        child = RunMemory.for_executor(MobileConfig(), "android")

        screen = StepScreen(ScreenProvider(device).observe)
        registry = prepare_tools(
            device, (), MobileConfig().tools, screen=screen, native_names=NATIVE_NAMES
        )
        session = RunSession(registry.facts, screen, registry, None)
        parent_flow = Probe(resource_manager=await run_resources(session, first))
        child_flow = Probe(resource_manager=await run_resources(session, child))
        assert await asyncio.gather(parent_flow.run(), child_flow.run()) == [
            first.session_id,
            child.session_id,
        ]
        assert first is not child and first.session_id != child.session_id
        assert parent_flow.first[0] is child_flow.first[0] is registry.facts
        assert parent_flow.first[1] is first and child_flow.first[1] is child
        assert parent_flow.first[2] is child_flow.first[2] is session

    asyncio.run(run())
