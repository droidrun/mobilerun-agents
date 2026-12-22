from pydantic import Field

from mobilerun_agents.models.config import AgentConfig
from mobilerun_agents.models.workflows.state import AgentState
from mobilerun_agents.utils.progress.rendering import render_progress

from . import StateBlock


class ProgressBlock(StateBlock[AgentState, str]):
    """Keep live progress warnings visible without adding older action history."""

    name: str = "progress"
    priority: int = 0
    config: AgentConfig = Field(default_factory=AgentConfig)

    async def render(self, state: AgentState) -> str:
        return render_progress(state, self.config)
