"""Workflow contexts accepted by run-local tools."""

from workflows import Context

from mobilerun_agents.models.workflows.state import AgentState, PlanningState

RunContext = Context[AgentState] | Context[PlanningState]
