from mobilerun.errors import AgentError


class UnsupportedResourceError(AgentError):
    """The operator's registry has no tools for a borrowed resource type."""
