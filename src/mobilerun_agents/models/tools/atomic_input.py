"""Inputs for finite atomic expansion."""

from dataclasses import dataclass

from mobilerun.models.screen import ScreenView
from mobilerun_core import AsyncDevice

from mobilerun_agents.models.config import DecisionConfig, ToolsConfig


@dataclass(frozen=True, repr=False)
class _AtomicInput:
    device: AsyncDevice
    ui: ScreenView | None
    goal: str
    tools: ToolsConfig
    decision: DecisionConfig
