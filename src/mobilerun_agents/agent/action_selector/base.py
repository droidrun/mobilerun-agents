"""Selectors choose actions; the workflow alone executes them."""

from abc import ABC, abstractmethod

from mobilerun.core.screen import ScreenSnapshot
from mobilerun_core import AsyncDevice

from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.models.agent.selection import Selection
from mobilerun_agents.models.agent.turn import PromptMemory, TurnContext
from mobilerun_agents.models.workflows.state import AgentState
from mobilerun_agents.models.workflows.step import StepSnapshot


class ActionSelector(ABC):
    memory_token_limit: int | None = None

    @abstractmethod
    async def select(
        self,
        ctx: TurnContext[AgentState],
        device: AsyncDevice,
        memory: PromptMemory[AgentState],
        registry: RunToolDispatcher,
    ) -> Selection: ...

    @staticmethod
    async def _selection_screen(
        ctx: TurnContext[AgentState],
        snapshot: StepSnapshot,
        registry: RunToolDispatcher,
        *,
        vision: bool,
    ) -> tuple[StepSnapshot, ScreenSnapshot | None]:
        screen = registry.screen
        if screen is None:
            return snapshot, None
        if not vision:
            return snapshot, screen.current(snapshot)
        projected, live = await screen.with_image(snapshot)
        if projected is not snapshot:
            async with ctx.store.edit_state() as state:
                state.current = projected
        return projected, live

    @staticmethod
    def _previous_action_feedback(state: AgentState) -> str | None:
        changed = state.actions[-1].screen_changed if state.actions else None
        return {
            True: "Previous action changed the screen",
            False: "Previous action did not change the screen",
            None: None,
        }[changed]
