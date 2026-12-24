from mobilerun_agents.agent.workflows.core.state import PlanningState
from mobilerun_agents.config.prompts import render_prompt

from . import StateBlock


class PlannerSetupBlock(StateBlock[PlanningState, str]):
    name: str = "setup"
    priority: int = 0

    async def render(self, state: PlanningState) -> str:
        return render_prompt(
            "assets/prompts/memory/setup_planner.jinja2",
            executor=state.executor,
            can_request_user_action=state.can_request_user_action,
        )
