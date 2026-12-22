from collections.abc import Mapping, Sequence
from functools import partial

from mobilerun_core import AsyncDevice
from mobilerun_core.models.results import ExecutionResult, T

from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.loader import default_setup
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.planner import Planner
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.planning import PlanningWorkflow
from mobilerun_agents.models.memory.blocks import NO_MEMORY_BLOCKS, BlockFactory
from mobilerun_agents.models.tools.bindings import ResourceBindings
from mobilerun_agents.models.workflows.state import PlanningState
from mobilerun_agents.storage.config_file import ConfigLoader
from mobilerun_agents.utils.selection.kind import executor_kind

from .helpers.execution import execute_workflow
from .local import LocalOperator


class PlanningOperator(LocalOperator):
    """Plan and execute subgoals on the caller's device."""

    def __init__(
        self,
        planner: Planner | None = None,
        executor: ActionSelector | None = None,
        tools: Sequence[Tool] = (),
        memory_blocks: Mapping[str, BlockFactory] = NO_MEMORY_BLOCKS,
        *,
        resources: ResourceBindings = (),
        registry: ToolRegistry | None = None,
        mask_screens: bool = False,
    ) -> None:
        super().__init__(resources=resources, registry=registry)
        self._planner = planner
        self._executor = executor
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
        planner, executor = self._planner, self._executor
        if planner is None or executor is None:
            setup = await default_setup()
            planner = planner or setup.planner
            executor = executor or setup.executor or setup.selector
        if planner is None or executor is None:
            raise ValueError(
                "Pass a planner and executor or configure a planning setup as default."
            )
        state = PlanningState(executor=executor_kind(executor))
        platform = device.info().platform
        child_memory_factory = RunMemory.prepare_children(config, platform, self._memory_blocks)
        return await execute_workflow(
            partial(
                PlanningWorkflow,
                planner,
                executor,
                config=config.agent,
                output=output,
                child_memory_factory=child_memory_factory,
            ),
            config,
            device,
            instruction,
            self._tools,
            output,
            config.agent.planning_max_steps if max_steps is None else max_steps,
            config.agent.workflow_timeout if timeout is None else timeout,
            memory_factory=lambda: RunMemory.for_planner(
                config, state, platform, extra=self._memory_blocks
            ),
            planning=True,
            resource_tools=self._toolset,
            mask_screens=self._mask_screens or config.agent.mask_screens,
        )
