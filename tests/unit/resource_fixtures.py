"""Register a real resource interface for an offline test."""

from mobilerun_agents import ToolRegistry
from mobilerun_agents.agent.tools.resources import ResourceTools


def register_resource(resource_type, prefix):
    family = type("TestResourceTools", (ResourceTools,), {"family": prefix})
    return ToolRegistry.default().with_tools(resource_type, family)
