from collections.abc import Awaitable, Callable
from typing import Literal

from workflows import Context

from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.errors import StopRun

from ..models.user_action import UserActionRequest
from .decorator import tool
from .tool import Tool


def user_action(ask: Callable[[UserActionRequest], Awaitable[None]]) -> Tool:
    """Wait for the host to arrange help on the phone."""

    @tool(alone=True)
    async def request_user_action(reason: Literal["captcha"], ctx: Context[AgentState]) -> str:
        """When a CAPTCHA, "I'm not a robot" or similar human check blocks the goal,
        never solve, tap or retry it. Do not report it as a blocker first. Call this
        tool alone with reason "captcha". The person solves it on the phone. Then
        read the screen again and continue.
        """
        current = (await ctx.store.get_state()).current
        package = current.location[0] if current is not None else None
        try:
            await ask(UserActionRequest(reason, package))
        except StopRun:
            raise
        except Exception as error:
            raise StopRun("The person could not be asked.") from error
        return "Read the screen again and continue."

    return request_user_action
