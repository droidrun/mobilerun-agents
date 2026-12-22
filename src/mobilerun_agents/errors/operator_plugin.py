"""Errors raised when resolving installed operator plugins."""

from mobilerun.errors import AgentError


class OperatorPluginError(AgentError):
    """An operator entry point is missing, broken, or invalid."""
