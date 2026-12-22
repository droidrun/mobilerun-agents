"""Start one workflow and consume its only event stream."""

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from typing import TypeVar
from uuid import uuid4

from mobilerun.core.screen import ScreenProvider
from mobilerun_core import AsyncDevice
from mobilerun_core.models.results import ExecutionResult
from pydantic import BaseModel, ValidationError
from workflows import Workflow
from workflows.errors import WorkflowTimeoutError

from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.agent.analytics.consumer import RunAnalytics
from mobilerun_agents.agent.analytics.tracing import trace_run
from mobilerun_agents.agent.logs import ConsoleLog
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.planner.llama_index import LlamaIndexPlanner
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.agent.tools.resources import Toolset
from mobilerun_agents.agent.workflows.agent import AgentWorkflow
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.agent.workflows.planning import PlanningWorkflow
from mobilerun_agents.models.config import MobileConfig
from mobilerun_agents.models.events import Acted, Finished, Observed, Subgoal
from mobilerun_agents.models.operators.workflow_factory import WorkflowFactory
from mobilerun_agents.models.workflows.session import RunSession
from mobilerun_agents.models.workflows.state import (
    AgentState,
    Outcome,
    PlanningState,
    TerminalStatus,
)
from mobilerun_agents.utils.memory.tools import block_tools
from mobilerun_agents.utils.prompts.rendering import render_prompt
from mobilerun_agents.utils.workflows.resources import run_resources

T = TypeVar("T", bound=BaseModel)
_log = logging.getLogger(__name__)


async def execute_workflow(
    factory: WorkflowFactory,
    config: MobileConfig,
    device: AsyncDevice,
    goal: str,
    tools: Sequence[Tool],
    output: type[T] | None,
    max_steps: int,
    timeout: float | None,
    memory_factory: Callable[[], RunMemory],
    planning: bool = False,
    *,
    resource_tools: Toolset,
    mask_screens: bool = False,
) -> ExecutionResult[T]:
    memory = memory_factory()
    try:
        screen = StepScreen(
            ScreenProvider(
                device,
                mask=mask_screens,
                resources=resource_tools.resources,
            )
        )
        registry = RunToolDispatcher.from_tools(
            device,
            tools if planning else [*tools, *block_tools(memory.memory_blocks)],
            config.tools,
            None if planning else output,
            config.agent.decision,
            resource_tools=resource_tools,
            screen=screen,
        )
        session = RunSession(device, screen, registry)
        manager = await run_resources(session, memory)
        workflow = factory(timeout=timeout, resource_manager=manager)
        return await _consume(config, workflow, goal, output, max_steps, session, timeout)
    finally:
        try:
            await memory.aclose()
        except Exception:
            _log.warning("Unable to close run memory")


async def _consume(
    config: MobileConfig,
    workflow: Workflow,
    goal: str,
    output: type[T] | None,
    max_steps: int,
    session: RunSession,
    timeout: float | None = None,
) -> ExecutionResult[T]:
    run_id = uuid4().hex
    console = ConsoleLog()
    planning = isinstance(workflow, PlanningWorkflow)
    selector = (
        workflow.executor
        if isinstance(workflow, PlanningWorkflow)
        else workflow.selector if isinstance(workflow, AgentWorkflow) else None
    )
    primary = selector.primary if isinstance(selector, DelegatingSelector) else selector
    llm_selector = selector.delegate if isinstance(selector, DelegatingSelector) else selector
    planner = workflow.planner if isinstance(workflow, PlanningWorkflow) else None
    selector_llm = (
        llm_selector.llm.class_name() if isinstance(llm_selector, LlamaIndexLLMSelector) else "None"
    )
    planner_llm = planner.llm.class_name() if isinstance(planner, LlamaIndexPlanner) else "None"
    selector_vision = any(
        candidate is not None and getattr(candidate, "vision", "off") != "off"
        for candidate in (primary, llm_selector)
    )
    planner_vision = bool(planner and planner.wants_screenshot)
    analytics = RunAnalytics(
        run_id,
        goal=goal,
        planner_llm=planner_llm,
        selector_llm=selector_llm,
        tools=[tool.metadata.get_name() for tool in session.registry.by_name.values()],
        max_steps=max_steps,
        timeout=timeout,
        planner_vision=planner_vision,
        selector_vision=selector_vision,
        planning=planning,
        config=config,
    )
    finished: Finished | None = None
    steps = 0
    action_steps = 0
    shared_steps = 0

    def display_message(status: TerminalStatus) -> str:
        message = status.message
        if message is None:
            message = render_prompt(config.agent.decision.completion_prompt, success=status.success)
        return message or status.reason

    async with trace_run(config.tracing, run_id) as trace:
        handler = workflow.run(goal=goal, max_steps=max_steps)

        async def consume_events() -> None:
            nonlocal action_steps, finished, shared_steps, steps
            async for event in handler.stream_events():
                if not isinstance(event, Subgoal) or event.result is None:
                    console.event(event)
                match event:
                    case Acted(action=action):
                        if action_steps < action.step:
                            action_steps = steps = action.step
                    case Observed(step=step, package=package, activity=activity):
                        analytics.on_observe(package, activity, step)
                    case Finished():
                        finished = event
                    case Subgoal(result=subgoal, step=step):
                        if step is not None:
                            shared_steps = max(shared_steps, step)
                        if subgoal is not None:
                            console.subgoal_finished(
                                subgoal.status.success, display_message(subgoal.status)
                            )

        events = asyncio.create_task(consume_events())
        try:
            await asyncio.shield(events)
            outcome = Outcome.model_validate(await handler)
            status = outcome.status
            if finished is None:
                raise RuntimeError("Workflow ended without a Finished event")
            steps = finished.steps
            shared_steps = max(shared_steps, finished.steps)
            answer = display_message(status)
            public_output = None
            success = status.success
            if output is not None and success:
                try:
                    public_output = output.model_validate_json(
                        json.dumps(outcome.output), strict=True
                    )
                except ValidationError:
                    success = False
                    answer = "Requested output did not match the schema"
                    _log.warning(answer)
            result: ExecutionResult[T] = ExecutionResult(
                success=success,
                answer=answer,
                output=public_output,
                steps=steps,
                device=session.device.device_id or session.platform,
            )
            console.finish(success, answer, finished)
            trace.finish(success, steps)
            await analytics.finish(success, steps)
            return result
        except BaseException as error:
            if not handler.is_done():
                await handler.cancel_run()
            if not events.done():
                await asyncio.wait({events}, timeout=1)
                if not events.done():
                    events.cancel()
            await asyncio.gather(events, return_exceptions=True)
            cancelled = type(error) in (asyncio.CancelledError, KeyboardInterrupt)
            trace.finish(False, steps)
            console_steps = shared_steps or steps
            try:
                match await handler.ctx.store.get_state():
                    case PlanningState(planner_turns=turns, executor_steps=executed):
                        console_steps = turns + max(executed, action_steps)
                    case AgentState():
                        console_steps = steps
            except BaseException:
                # State is best-effort here; preserve the error that ended the run.
                pass
            console.finish(
                False,
                "cancelled" if cancelled else type(error).__name__,
                console_steps,
            )
            if not cancelled:
                await analytics.finish(False, steps)
            if type(error) is WorkflowTimeoutError:
                raise TimeoutError("Workflow timed out") from error
            raise
