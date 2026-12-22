"""Choice-model output and implementation contract."""

from dataclasses import dataclass
from typing import Protocol

from .input import DecisionInput


@dataclass
class Decision:
    option_index: int | None = None
    thought: str = ""
    message: str | None = None
    point: tuple[float, float] | None = None
    confidence: float | None = None
    target_confidence: float | None = None


class DecisionModel(Protocol):
    @property
    def max_options(self) -> int | None: ...

    @property
    def locates_points(self) -> bool: ...

    async def decide(self, request: DecisionInput) -> Decision | None: ...
