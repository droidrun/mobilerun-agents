"""Stop conditions derived from the raw action history."""

from mobilerun_agents.models.config import AgentConfig
from mobilerun_agents.models.workflows.state import AgentState, TerminalStatus
from mobilerun_agents.utils.progress.counts import (
    cycle_visits,
    repeated_target,
    unchanged_steps,
)
from mobilerun_agents.utils.prompts.rendering import render_prompt


def check(state: AgentState, config: AgentConfig) -> TerminalStatus | None:
    """Check limits, repeated targets, no progress, and repeated screen visits."""
    actions = state.actions
    if state.step_count >= state.max_steps:
        reason, condition, count = "max_steps", "max_steps", state.max_steps
    elif (count := unchanged_steps(actions)) >= config.no_progress_fail_after:
        reason, condition = "stuck", "unchanged"
    elif (count := repeated_target(actions)) >= config.stuck_fail_after:
        reason, condition = "stuck", "repeated"
    else:
        current = state.current.fingerprint if state.current is not None else None
        count = cycle_visits(actions, current)
        if count < config.cycle_fail_after:
            return None
        reason, condition = "cycle", "cycle"
    message = render_prompt("assets/prompts/progress/stop.jinja2", condition=condition, count=count)
    return TerminalStatus(success=False, message=message, reason=reason)
