"""Extract a screen's current location."""

from mobilerun_agents.models.workflows.step import StepSnapshot


def screen_location(snapshot: StepSnapshot) -> tuple[str | None, str | None]:
    package = snapshot.ui.phone_state.get("packageName")
    activity = snapshot.ui.phone_state.get("activityName")
    return package if isinstance(package, str) else None, (
        activity if isinstance(activity, str) else None
    )
