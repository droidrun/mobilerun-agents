"""Live workflow events, including safe tool selections."""

from workflows.events import Event

from mobilerun_agents.models.agent.selection import SelectedCall
from mobilerun_agents.models.workflows.state import ActionRecord, SubgoalResult


class Observed(Event):
    step: int
    package: str | None = None
    activity: str | None = None
    planner: bool = False


class Selected(Event):
    step: int
    calls: list[SelectedCall]
    thought: str | None = None
    confidence: float | None = None
    abstained: bool = False


class Acted(Event):
    action: ActionRecord


class Repaired(Event):
    step: int
    attempt: int
    reason: str


class Subgoal(Event):
    text: str
    result: SubgoalResult | None = None
    step: int | None = None
    budget: int | None = None


class Detail(Event):
    section: str
    text: str


class Finished(Event):
    steps: int
    planner_turns: int | None = None
    budget: int | None = None


class MemoryDetail(Detail):
    blocks: dict[str, str]
    last_steps: list[str]
    counts: str
    selector: str = "jev"
