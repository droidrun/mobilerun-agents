"""Run the real workflow with a single supplied capability and no device."""

import asyncio
from datetime import UTC, datetime

import pytest
from llama_index.core.memory import Memory
from mobilerun.core.operator.bindings import RunFacts
from mobilerun.core.screen import ScreenSnapshot
from mobilerun.models.screen import ScreenView

from mobilerun_agents import Selection, tool
from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.agent.tools.models.results import Completion
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.agent import AgentWorkflow
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.agent.workflows.resources import RunSession, run_resources
from mobilerun_agents.config.user_config import ToolsConfig


@pytest.mark.parametrize("denied", ["tap", "credential_type_field", "complete"])
def test_only_supplied_tool_can_run(denied):
    events = []
    facts = RunFacts("offline")

    async def observe(*, screenshot):
        events.append("observe")
        return ScreenSnapshot(
            datetime.now(UTC), ScreenView(formatted_text="ready"), None, (), 0, None
        )

    @tool
    async def report() -> Completion:
        """Return the host's decision."""
        events.append("report")
        return Completion(True, "accepted", None)

    class Selector:
        async def select(self, ctx, supplied, memory, registry):
            assert supplied is facts
            assert tuple(registry.by_name) == ("report",)
            state = await ctx.store.get_state()
            assert state.current.ui.formatted_text == "ready"
            name = "report" if state.repair else denied
            events.append(name)
            return Selection(calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs={})])

    async def run():
        registry = ToolRegistry.from_tools([report], ToolsConfig(), facts=facts)
        session = RunSession(facts, StepScreen(observe), registry)
        manager = await run_resources(session, Memory.from_defaults())
        workflow = AgentWorkflow(Selector(), resource_manager=manager)
        handler = workflow.run(goal="report readiness", max_steps=2)
        async for _ in handler.stream_events():
            pass
        result = await handler
        assert result.status.success and result.status.message == "accepted"
        with pytest.raises(ValueError, match="Unavailable tool"):
            await registry.execute(
                SelectedCall(tool_id="bad", tool_name=denied, tool_kwargs={}), handler.ctx
            )

    asyncio.run(run())
    assert events == ["observe", denied, "report", "report"]
