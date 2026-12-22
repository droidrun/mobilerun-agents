"""Planning workflow state and executor helpers."""

from itertools import groupby

from mobilerun_agents.models.workflows.state import (
    ActionRecord,
    AgentState,
    FailureSummary,
)
from mobilerun_agents.models.workflows.step import StepSnapshot


def failure_summary(state: AgentState) -> FailureSummary:
    snapshots = [action.before for action in state.actions]
    if state.current is not None and (not snapshots or state.current.at != snapshots[-1].at):
        snapshots.append(state.current)

    def screen(snapshot: StepSnapshot) -> tuple[str, str]:
        projection = snapshot.ui.model_dump(mode="json")
        location = projection["phone_state"]
        label = f"{location.get('packageName') or 'unknown'}/{location.get('activityName') or 'unknown'}"
        return label, projection["formatted_text"]

    visits: dict[tuple[str, str], int] = {}
    for key, _ in groupby(snapshots, key=screen):
        visits[key] = visits.get(key, 0) + 1

    return FailureSummary(
        blockers=[*state.notes, *(action.summary for action in state.actions if not action.ok)],
        thoughts=list(dict.fromkeys(action.thought for action in state.actions if action.thought)),
        screens=[(label, text, count) for (label, text), count in visits.items()],
        actions=[f"{action.action.name}: {action.summary}" for action in state.actions[-3:]],
    )


def offset_action(action: ActionRecord, offset: int) -> ActionRecord:
    return action.model_copy(update={"step": action.step + offset})
