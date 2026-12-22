"""Start payload for the agent workflow."""

from workflows.events import StartEvent


class Begin(StartEvent):
    goal: str
    max_steps: int | None = None
