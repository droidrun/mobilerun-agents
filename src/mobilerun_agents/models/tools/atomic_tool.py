"""A finite tool choice."""

from dataclasses import dataclass

from mobilerun_core import Action


@dataclass(frozen=True)
class AtomicTool:
    action: Action
    label: str = ""
    context: str = ""
