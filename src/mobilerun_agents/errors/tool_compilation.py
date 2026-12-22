from mobilerun.errors import AgentError


class ToolCompilationError(AgentError):
    """An invalid resource binding, tool declaration, expansion, or duplicate name."""
