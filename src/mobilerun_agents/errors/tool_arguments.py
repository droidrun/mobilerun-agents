from mobilerun.errors import AgentError


class ToolArgumentsError(AgentError):
    """A resource tool was not called because its inputs failed validation."""
