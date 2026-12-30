"""Public API for composing and running a mobile agent."""

from typing import TYPE_CHECKING

from .agent.action_selector import (
    ActionSelector,
    DecisionSelector,
    DelegatingSelector,
    LlamaIndexLLMSelector,
    Selection,
    Vision,
)
from .agent.events import Acted, Detail, Finished, Observed, Repaired, RunEvent, Selected, Subgoal
from .agent.memory import BlockContext, StateBlock
from .agent.operators import AgentOperator, ExternalOperator, MobilerunAgent, PlanningOperator
from .agent.planner import LlamaIndexPlanner, Planner
from .agent.tools import Tool, ToolRegistry, tool
from .agent.tools.declarations.user_action import request_user_action
from .agent.tools.models.user_action import UserActionRequest
from .agent.workflows.agent import AgentWorkflow
from .agent.workflows.core.state import AgentState, Outcome, PlanningState
from .agent.workflows.planning import PlanningWorkflow
from .config.user_config import MobileConfig
from .errors import StopRun

# Mobilerun's loader checks this plugin API version.
PLUGIN_API_VERSION = 1

if TYPE_CHECKING:
    from .macro_agent.operator import MacroAgentOperator


def __getattr__(name: str) -> object:
    if name == "MacroAgentOperator":
        from .macro_agent.operator import MacroAgentOperator

        return MacroAgentOperator
    raise AttributeError(name)


__all__ = [
    "ActionSelector",
    "Acted",
    "Detail",
    "Finished",
    "Observed",
    "Repaired",
    "RunEvent",
    "Selected",
    "Subgoal",
    "AgentOperator",
    "MobilerunAgent",
    "ExternalOperator",
    "PlanningOperator",
    "Planner",
    "LlamaIndexPlanner",
    "AgentState",
    "BlockContext",
    "Outcome",
    "PlanningState",
    "PlanningWorkflow",
    "StateBlock",
    "StopRun",
    "ToolRegistry",
    "Tool",
    "tool",
    "request_user_action",
    "UserActionRequest",
    "AgentWorkflow",
    "DecisionSelector",
    "DelegatingSelector",
    "Selection",
    "LlamaIndexLLMSelector",
    "MacroAgentOperator",
    "MobileConfig",
    "Vision",
]
