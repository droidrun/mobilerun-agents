"""Start one workflow and consume its only event stream."""

import asyncio
import json
import logging
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from functools import partial, update_wrapper
from pathlib import Path
from typing import Protocol, TypeVar
from uuid import uuid4

from mobilerun.core.extensions import Extension
from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import (
    Device,
    RunFacts,
    observation_callback,
)
from mobilerun.core.operator.recording import recording_session
from mobilerun.core.runs import ActionRecording, ScreenRecording
from mobilerun.macro import MacroError, build_macro
from mobilerun.models.recording import RunStatus, RunStep
from mobilerun.models.results import ExecutionResult
from pydantic import BaseModel, ValidationError
from workflows import Workflow
from workflows.errors import WorkflowTimeoutError
from workflows.events import Event
from workflows.resource import ResourceManager

from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.agent.analytics.consumer import RunAnalytics
from mobilerun_agents.agent.analytics.tracing import trace_run
from mobilerun_agents.agent.events import Acted, Finished, Observed, RunEvent, Selected, Subgoal
from mobilerun_agents.agent.logs import ConsoleLog
from mobilerun_agents.agent.logs.memory import MemoryDetail, memory_evidence_scope
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.memory.utils.blocks.tools import block_tools
from mobilerun_agents.agent.planner.llama_index import LlamaIndexPlanner
from mobilerun_agents.agent.tools import Tool
from mobilerun_agents.agent.tools.declarations.completion import complete
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.agent import AgentWorkflow
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.agent.workflows.core.state import (
    AgentState,
    Outcome,
    PlanningState,
    TerminalStatus,
)
from mobilerun_agents.agent.workflows.planning import PlanningWorkflow
from mobilerun_agents.agent.workflows.resources import ContextSupplier, RunSession, run_resources
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import DecisionConfig, MobileConfig, ToolsConfig
from mobilerun_agents.errors import StopRun

from .evidence import AgentEntry, AgentEntryKind, AgentEvidence

T = TypeVar("T", bound=BaseModel)
_log = logging.getLogger(__name__)


class WorkflowFactory(Protocol):
    def __call__(self, timeout: float | None, resource_manager: ResourceManager) -> Workflow: ...


def prepare_tools(
    device: Device,
    tools: Sequence[Tool] | None,
    tool_config: ToolsConfig,
    output_model: type[BaseModel] | None = None,
    decision_config: DecisionConfig | None = None,
    *,
    extensions: Sequence[Extension] | None = None,
    operator: Operator | None = None,
    screen: StepScreen | None = None,
    native_names: Collection[str] | None,
    memory_tools: Sequence[Tool] = (),
) -> ToolRegistry:
    """Assemble a catalog after the public operator has checked the device pairing."""
    if operator is None:
        operator = Operator(tools=extensions)
        operator.preflight(device)
    extensions = operator.extensions
    if len({extension.name for extension in extensions}) != len(extensions):
        raise ValueError("Duplicate registry extension namespace")
    actions = tuple(
        operator.bound_actions(
            device,
            native_names=native_names,
            wait_duration=tool_config.wait_duration,
        )
    )
    local = []
    for member in (*(tools or ()), *memory_tools):
        params = {name: device for name, kind in member.injected.items() if kind == "device"}
        if params:
            bound = update_wrapper(partial(member.function, **params), member.function)
            member = replace(
                member,
                function=bound,
                injected={k: v for k, v in member.injected.items() if k not in params},
            )
        local.append(member)
    if not any(member.function.__name__ == "complete" for member in local):
        local.append(complete)
    return ToolRegistry.from_tools(
        local,
        tool_config,
        output_model,
        decision_config,
        facts=RunFacts.from_device(device),
        actions=actions,
        compiled=operator.tools(),
        blocked_sends=operator.blocked_sends(),
        screen=screen,
    )


async def execute_workflow(
    factory: WorkflowFactory,
    config: MobileConfig,
    device: Device,
    goal: str,
    tools: Sequence[Tool] | None,
    output: type[T] | None,
    max_steps: int,
    timeout: float | None,
    memory_factory: Callable[[], RunMemory],
    planning: bool = False,
    record: bool | None = None,
    *,
    extensions: Sequence[Extension] = (),
    resources: Sequence[object] = (),
    operator: Operator | None = None,
    native_names: Collection[str] | None = None,
    context_supplier: ContextSupplier | None = None,
    recorder: ActionRecording | None = None,
    full_evidence: bool = False,
    mask_screens: bool = False,
    mask_recordings: bool = False,
    on_event: Callable[[RunEvent], None] | None = None,
) -> ExecutionResult[T]:
    status: RunStatus = "failed"
    folder = None
    async with (
        RunAnalytics.report_setup_failure() as run_started,
        recording_session(
            device,
            record,
            config,
            recorder=recorder,
            full_evidence=full_evidence,
            extensions=extensions,
            resources=resources,
            mask_recordings=mask_recordings,
        ) as (active, owned),
    ):
        try:
            folder = active.start_run() if active is not None else None
            memory = memory_factory()
            try:
                screen = StepScreen(
                    observation_callback(
                        device,
                        mask=mask_screens,
                        resources=(
                            active.resources if isinstance(active, ScreenRecording) else resources
                        ),
                    )
                )
                registry = prepare_tools(
                    device,
                    tools,
                    config.tools,
                    None if planning else output,
                    config.agent.decision,
                    extensions=extensions,
                    operator=operator,
                    native_names=native_names,
                    memory_tools=() if planning else block_tools(memory.memory_blocks),
                    screen=screen,
                )
                session = RunSession(
                    registry.facts,
                    screen,
                    registry,
                    active.collect_steps if active else None,
                    context_supplier,
                )
                manager = await run_resources(session, memory)
                workflow = factory(timeout=timeout, resource_manager=manager)
                run_started.set()
                result = await _consume(
                    config,
                    workflow,
                    folder,
                    goal,
                    output,
                    max_steps,
                    session,
                    timeout,
                    mask_recordings=(
                        mask_recordings or (isinstance(active, ScreenRecording) and active.mask)
                    ),
                    on_event=on_event,
                )
            finally:
                try:
                    await memory.aclose()
                except Exception:
                    _log.warning("Unable to close run memory")
            if result.success:
                status = "succeeded"
        except (asyncio.CancelledError, KeyboardInterrupt):
            status = "cancelled"
            raise
        finally:
            if owned and active is not None:
                active.finish(status)
    if owned and status == "succeeded" and folder is not None:
        _export(folder)
    return result


def _export(folder: Path) -> None:
    path = folder / "steps.jsonl"
    try:
        with path.open(encoding="utf-8") as file:
            has_success = any(RunStep.model_validate_json(line).ok for line in file)
        if has_success:
            build_macro(path, folder.name)
    except (OSError, ValidationError, MacroError):
        # A completed agent can have no replayable steps (e.g. only non-replayable actions).
        _log.debug("No macro published from the recorded agent run")


async def _consume(
    config: MobileConfig,
    workflow: Workflow,
    folder: Path | None,
    goal: str,
    output: type[T] | None,
    max_steps: int,
    session: RunSession,
    timeout: float | None = None,
    *,
    mask_recordings: bool = False,
    on_event: Callable[[RunEvent], None] | None = None,
) -> ExecutionResult[T]:
    run_id = folder.name if folder is not None else uuid4().hex
    evidence = AgentEvidence(folder) if folder is not None else None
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
    info = session.facts.info()
    analytics = RunAnalytics(
        run_id,
        goal=goal,
        planner_llm=planner_llm,
        selector_llm=selector_llm,
        tools=session.registry.by_name.keys(),
        max_steps=max_steps,
        timeout=timeout,
        planner_vision=planner_vision,
        selector_vision=selector_vision,
        planning=planning,
        config=config,
        platform=info.platform,
        backend=info.backend,
    )
    finished: Finished | None = None
    pending: list[Event] = []
    batch: list[Acted] = []
    steps = 0
    action_steps = 0
    shared_steps = 0

    def display_message(status: TerminalStatus) -> str:
        message = status.message
        if message is None:
            message = render_prompt(config.agent.decision.completion_prompt, success=status.success)
        return message or status.reason

    def append(kind: AgentEntryKind, text: str, step_ids: list[int]) -> None:
        # Free-form model and memory text can repeat raw screens verbatim.
        if evidence is not None and (not mask_recordings or kind == "tool"):
            evidence.append(AgentEntry(kind=kind, text=text, step_ids=step_ids))

    def flush(step_ids: list[int]) -> None:
        for detail in pending:
            console.event(detail)
            match detail:
                case Observed(step=step, package=package, activity=activity):
                    analytics.on_observe(package, activity, step)
                case Selected(thought=thought) if thought:
                    append("thought", thought, step_ids)
                case Subgoal(text=text):
                    append("plan", text, step_ids)
                case MemoryDetail(text=text):
                    append("memory", text, step_ids)
        pending.clear()

    def flush_actions() -> None:
        if not batch:
            return
        flush(list(dict.fromkeys(i for event in batch for i in event.step_ids)))
        for acted in batch:
            console.event(acted)
            append("tool", acted.action.action.name, acted.step_ids)
        batch.clear()

    async with (
        memory_evidence_scope(evidence is not None and not mask_recordings),
        trace_run(config.tracing, run_id) as trace,
    ):
        handler = workflow.run(goal=goal, max_steps=max_steps)

        async def consume_events() -> None:
            nonlocal action_steps, finished, shared_steps, steps
            async for event in handler.stream_events():
                if on_event is not None and isinstance(event, RunEvent):
                    try:
                        on_event(event.model_copy(deep=True))
                    except Exception as error:
                        _log.warning("Run event callback raised %s", type(error).__name__)
                match event:
                    case Acted(action=action):
                        batch.append(event)
                        if action_steps < action.step:
                            action_steps = steps = action.step
                        continue
                flush_actions()
                match event:
                    case Finished():
                        finished = event
                    case Subgoal(result=subgoal, step=step) if subgoal is not None:
                        if step is not None:
                            shared_steps = max(shared_steps, step)
                        flush([])
                        console.subgoal_finished(
                            subgoal.status.success,
                            display_message(subgoal.status),
                        )
                    case Subgoal(step=step) if step is not None:
                        shared_steps = max(shared_steps, step)
                        pending.append(event)
                    case _:
                        pending.append(event)
            flush_actions()

        events = asyncio.create_task(consume_events())
        try:
            await asyncio.shield(events)
            outcome = Outcome.model_validate(await handler)
            status = outcome.status
            if finished is None:
                raise RuntimeError("Workflow ended without a Finished event")
            steps = finished.steps
            shared_steps = max(shared_steps, finished.steps)
            flush([])
            answer = display_message(status)
            public_output = None
            success = status.success
            reason = status.reason
            if output is not None and success:
                try:
                    public_output = output.model_validate_json(
                        json.dumps(outcome.output), strict=True
                    )
                except ValidationError:
                    success = False
                    reason = "output_validation"
                    answer = "Requested output did not match the schema"
                    _log.warning(answer)
            result: ExecutionResult[T] = ExecutionResult(
                success=success,
                answer=answer,
                output=public_output,
                steps=steps,
                device=session.facts.device_id or session.platform,
                trajectory_path=str(folder) if folder else None,
            )
            console.finish("completed" if success else "failed", finished, folder)
            trace.finish(success, steps)
            await analytics.finish(success, steps, reason)
            return result
        except BaseException as error:
            if not handler.is_done():
                await handler.cancel_run()
            if not events.done():
                await asyncio.wait({events}, timeout=1)
                if not events.done():
                    events.cancel()
            await asyncio.gather(events, return_exceptions=True)
            flush_actions()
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
            reason = "cancelled" if cancelled else type(error).__name__
            if isinstance(error, StopRun):
                reason = str(error)
            console.finish(reason, console_steps, folder, aborted=True)
            if not cancelled:
                await analytics.finish(False, steps, "error", type(error).__name__)
            if type(error) is WorkflowTimeoutError:
                raise TimeoutError("Workflow timed out") from error
            raise
