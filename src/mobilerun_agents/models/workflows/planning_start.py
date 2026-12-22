"""Start payload for the planning workflow."""

from pydantic import PositiveInt
from workflows.events import StartEvent


class Begin(StartEvent):
    goal: str
    max_steps: PositiveInt | None = None
