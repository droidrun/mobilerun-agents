from mobilerun.errors import AgentError


class StopRun(AgentError):
    """End the run with a message for the host."""
