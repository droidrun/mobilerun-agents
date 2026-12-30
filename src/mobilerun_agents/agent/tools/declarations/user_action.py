from collections.abc import Awaitable, Callable
from typing import Literal

from workflows import Context

from mobilerun_agents.agent.workflows.core.state import AgentState
from mobilerun_agents.errors import StopRun

from ..models.user_action import UserActionRequest
from .decorator import tool
from .tool import Tool


def request_user_action(ask: Callable[[UserActionRequest], Awaitable[None]]) -> Tool:
    """Wait for the host to arrange help on the phone."""

    @tool(alone=True)
    async def request_user_action(reason: Literal["captcha"], ctx: Context[AgentState]) -> str:
        """Ask a person to solve a CAPTCHA or similar human check.
        If it only shows a spinner or says "checking", use wait and read the
        screen again after each wait. Give it up to five waits and aim for about
        20 seconds total. If wait takes a duration, use four seconds per wait.
        Continue without asking if the check clears. If it needs input or is
        still there after the fifth wait, call this tool alone with reason "captcha".
        Never solve, tap or retry the check. Read the screen again after the
        person responds, then continue.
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
