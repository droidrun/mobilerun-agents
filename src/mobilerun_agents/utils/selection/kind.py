"""Classify an executor for planning state and prompts."""

from typing import Literal

from mobilerun_agents.agent.action_selector import (
    ActionSelector,
    DecisionSelector,
    DelegatingSelector,
    LLMSelector,
)


def executor_kind(
    executor: ActionSelector,
) -> Literal["decision", "decision_delegate", "llm", "custom"]:
    match executor:
        case DelegatingSelector():
            return "decision_delegate"
        case DecisionSelector():
            return "decision"
        case LLMSelector():
            return "llm"
        case _:
            return "custom"
