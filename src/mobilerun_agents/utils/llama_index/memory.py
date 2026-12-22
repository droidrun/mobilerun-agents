from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.memory import Memory

from mobilerun_agents.models.agent.turn import TurnContext
from mobilerun_agents.models.workflows.state import AgentState, PlanningState


async def read_memory(
    memory: Memory, ctx: TurnContext[AgentState | PlanningState]
) -> list[ChatMessage]:
    """Render memory from the latest persisted workflow state."""
    state = await ctx.store.get_state()
    return await memory.aget(state=state)
