from collections.abc import Mapping, Sequence
from functools import partial

from mobilerun_core import AsyncDevice
from mobilerun_core.models.results import ExecutionResult, T

from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.loader import default_setup
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.agent import AgentWorkflow
from mobilerun_agents.models.memory.blocks import NO_MEMORY_BLOCKS, BlockFactory
from mobilerun_agents.models.tools.bindings import ResourceBindings
from mobilerun_agents.storage.config_file import ConfigLoader

from .helpers.execution import execute_workflow
from .local import LocalOperator


class LocalAgentOperator(LocalOperator):
    """Run a direct agent on the caller's device."""

    def __init__(
        self,
        selector: ActionSelector | None = None,
        tools: Sequence[Tool] = (),
        memory_blocks: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
        *,
        resources: ResourceBindings = (),
        registry: ToolRegistry | None = None,
        mask_screens: bool = False,
    ) -> None:
        super().__init__(resources=resources, registry=registry)
        self._selector = selector
        self._tools = tuple(tools)
        self._memory_blocks = dict(memory_blocks)
        self._mask_screens = mask_screens

    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None,
        max_steps: int | None,
        timeout: float | None,
    ) -> ExecutionResult[T]:
        config = ConfigLoader.load()
        selector = self._selector
        if selector is None:
            setup = await default_setup()
            selector = setup.selector or setup.executor
            if selector is None:
                raise ValueError("The default setup has no action selector.")
        return await execute_workflow(
            partial(AgentWorkflow, selector, config=config.agent, output=output),
            config,
            device,
            instruction,
            self._tools,
            output,
            config.agent.max_steps if max_steps is None else max_steps,
            config.agent.workflow_timeout if timeout is None else timeout,
            memory_factory=lambda: RunMemory.for_executor(
                config, device.info().platform, extra=self._memory_blocks
            ),
            resource_tools=self._toolset,
            mask_screens=self._mask_screens or config.agent.mask_screens,
        )
