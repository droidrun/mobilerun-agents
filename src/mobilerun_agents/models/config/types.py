from typing import Annotated, Literal

from pydantic import Field

Vision = Literal["off", "on", "only"]
Reasoning = Literal["low", "medium", "high"]
ProviderKind = Literal["llm", "decision"]
ScrollDirection = Literal["up", "down", "left", "right"]
Fraction = Annotated[float, Field(ge=0, le=1)]
SwipePath = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
