"""Run an operator registered by an installed package."""

from functools import cached_property
from inspect import Parameter, signature
from typing import Any

from mobilerun_core import AsyncDevice, AsyncMobilerun, Operator
from mobilerun_core.models.results import ExecutionResult, ExpectationResult, T

from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.errors import OperatorPluginError
from mobilerun_agents.models.tools.bindings import ResourceBindings
from mobilerun_agents.utils.operators.plugins import load_operator


class ExternalOperator(Operator):
    """Delegate to one lazily loaded operator, which owns resource preflight."""

    def __init__(
        self,
        plugin: str,
        *,
        resources: ResourceBindings = (),
        registry: ToolRegistry | None = None,
        run: AsyncMobilerun | None = None,
    ) -> None:
        self._plugin = plugin
        self._bindings = resources
        self._registry = registry
        self._run = run

    @cached_property
    def _operator(self) -> Operator:
        factory = load_operator(self._plugin)
        parameter = signature(factory).parameters.get("run")
        if parameter is not None and self._run is None:
            raise OperatorPluginError("This operator plugin requires a cloud run.")
        kwargs: dict[str, Any] = {"resources": self._bindings, "registry": self._registry}
        args: tuple[AsyncMobilerun | None, ...] = ()
        if parameter is not None:
            if parameter.kind == Parameter.POSITIONAL_ONLY:
                args = (self._run,)
            else:
                kwargs["run"] = self._run
        try:
            operator = factory(*args, **kwargs)
        except Exception:
            pass
        else:
            if isinstance(operator, Operator):
                return operator
        raise OperatorPluginError(f"Operator plugin {self._plugin!r} could not be constructed.")

    async def do(
        self,
        device: str | AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        **options: Any,
    ) -> ExecutionResult[T]:
        operator = self._operator
        try:
            result = await operator.do(
                device, instruction, output=output, max_steps=max_steps, timeout=timeout, **options
            )
        except Exception:
            pass
        else:
            if isinstance(result, ExecutionResult):
                return result
        raise OperatorPluginError(
            f"Operator plugin {self._plugin!r} do() failed or returned an invalid result"
        )

    async def expect(
        self,
        device: str | AsyncDevice,
        condition: str,
        *,
        timeout: float | None = None,
        **options: Any,
    ) -> ExpectationResult:
        operator = self._operator
        try:
            result = await operator.expect(device, condition, timeout=timeout, **options)
        except Exception:
            pass
        else:
            if isinstance(result, ExpectationResult):
                return result
        raise OperatorPluginError(
            f"Operator plugin {self._plugin!r} expect() failed or returned an invalid result"
        )
