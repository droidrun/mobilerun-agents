"""Shared resource setup for local and hosted agent operators."""

from typing import Any

from mobilerun_core import AsyncDevice, Operator
from mobilerun_core.models.results import ExpectationResult, ExpectationVerdict

from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.errors import ExpectationFailed, ExpectationInconclusive
from mobilerun_agents.models.tools.bindings import ResourceBindings
from mobilerun_agents.utils.prompts.rendering import render_prompt


class AgentOperator(Operator):
    """Borrow resources and resolve their tool families at construction."""

    def __init__(
        self, *, resources: ResourceBindings = (), registry: ToolRegistry | None = None
    ) -> None:
        super().__init__()
        self._toolset = (ToolRegistry.default() if registry is None else registry).toolset(
            resources
        )

    async def expect(
        self,
        device: str | AsyncDevice,
        condition: str,
        *,
        timeout: float | None = None,
        **options: Any,
    ) -> ExpectationResult:
        execution = await self.do(
            device,
            render_prompt("assets/prompts/operator/expectation.jinja2", condition=condition),
            output=ExpectationVerdict,
            timeout=timeout,
            **options,
        )
        if not execution.success or execution.output is None:
            raise ExpectationInconclusive(condition, execution)
        result = ExpectationResult(
            passed=execution.output.passed,
            condition=condition,
            reason=execution.output.reason,
            execution=execution,
        )
        if not result.passed:
            raise ExpectationFailed(result)
        return result
