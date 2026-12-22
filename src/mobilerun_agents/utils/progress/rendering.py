from mobilerun_agents.config.settings import SCREEN_CHANGE
from mobilerun_agents.models.config import AgentConfig
from mobilerun_agents.models.workflows.state import AgentState
from mobilerun_agents.utils.progress.counts import (
    cycle_visits,
    repeated_target,
    unchanged_steps,
)
from mobilerun_agents.utils.prompts.rendering import render_prompt
from mobilerun_agents.utils.screen.targets import target


def render_progress(state: AgentState, config: AgentConfig) -> str:
    """Render the current progress hints without including an action window."""
    if not state.actions:
        return ""
    latest = state.actions[-1]
    repeats = repeated_target(state.actions)
    if repeats < config.repeat_warn_after:
        repeats = 0
    fingerprint = state.current.fingerprint if state.current is not None else None
    last = None
    if fingerprint is not None:
        last = next(
            (
                record
                for record in reversed(state.actions)
                if record.before.fingerprint == fingerprint
            ),
            None,
        )
    unchanged = unchanged_steps(state.actions)
    visits = (
        0
        if unchanged >= config.no_progress_note_after
        else cycle_visits(state.actions, fingerprint)
    )
    return render_prompt(
        "assets/prompts/memory/progress.jinja2",
        repeats=repeats,
        action=latest.action.name,
        target=target(latest, limit=None) if repeats else None,
        last=last,
        last_target=target(last, limit=None) if last is not None else None,
        last_change=SCREEN_CHANGE[last.screen_changed] if last is not None else None,
        unchanged=unchanged if unchanged >= config.no_progress_note_after else 0,
        visits=visits if visits >= config.cycle_note_after else 0,
    )
