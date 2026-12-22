"""Plan one subgoal, execute it, and return its evidence to the planner."""

import logging
from collections.abc import Callable
from typing import Any, cast

from pydantic import BaseModel, PositiveInt, ValidationError
from workflows import Context, Workflow, step
from workflows.events import Event, StopEvent

from mobilerun_agents.agent.action_selector import (
    ActionSelector,
)
from mobilerun_agents.agent.action_selector.llm.memory import LlamaIndexPromptMemory
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.planner import Planner
from mobilerun_agents.agent.planner.base import remaining_child_steps, remaining_steps
from mobilerun_agents.agent.tools.helpers.errors import tool_error_summary
from mobilerun_agents.errors.invalid_response import InvalidResponse
from mobilerun_agents.models.agent.plan import Finish, Plan
from mobilerun_agents.models.agent.selection import SelectedCall
from mobilerun_agents.models.config import AgentConfig, MemoryConfig, MobileConfig
from mobilerun_agents.models.events import (
    Acted,
    Detail,
    Finished,
    Observed,
    Repaired,
    Selected,
    Subgoal,
)
from mobilerun_agents.models.workflows.planning_start import Begin
from mobilerun_agents.models.workflows.resources import MemoryResource, SessionResource
from mobilerun_agents.models.workflows.state import (
    AgentState,
    Outcome,
    PlanningState,
    SubgoalResult,
    TerminalStatus,
)
from mobilerun_agents.utils.memory.tools import block_tools
from mobilerun_agents.utils.screen.location import screen_location
from mobilerun_agents.utils.selection.kind import executor_kind
from mobilerun_agents.utils.workflows.resources import run_resources

from .agent import AgentWorkflow
from .helpers.planning import failure_summary, offset_action

_log = logging.getLogger(__name__)


class RunSubgoal(Event):
    goal: str
    max_steps: PositiveInt


class SubgoalDone(Event):
    pass


class PlanTurn(Event):
    pass


class PlanningWorkflow(Workflow):
    def __init__(
        self,
        planner: Planner,
        executor: ActionSelector,
        config: AgentConfig | None = None,
        output: type[BaseModel] | None = None,
        memory_config: MemoryConfig | None = None,
        child_memory_factory: Callable[[], RunMemory] | None = None,
        **kwargs: Any,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.config = config or AgentConfig()
        self.output = output
        self.output_schema = output.model_json_schema() if output else None
        self.memory_config = memory_config or MemoryConfig()
        self._child_memory_factory = child_memory_factory
        kwargs.setdefault("timeout", self.config.workflow_timeout)
        super().__init__(**kwargs)

    def _prepare_child_memory(self, platform: str) -> Callable[[], RunMemory]:
        if self._child_memory_factory is None:
            self._child_memory_factory = RunMemory.prepare_children(
                MobileConfig(agent=self.config, memory=self.memory_config), platform
            )
        return self._child_memory_factory

    def _stop(
        self,
        ctx: Context[PlanningState],
        state: PlanningState,
        outcome: Outcome,
    ) -> StopEvent:
        ctx.write_event_to_stream(
            Finished(
                steps=state.executor_steps + state.planner_turns,
                budget=state.max_steps,
                planner_turns=state.planner_turns,
            )
        )
        return StopEvent(result=outcome)

    @step
    async def observe(
        self,
        ctx: Context[PlanningState],
        ev: Begin | SubgoalDone,
        session: SessionResource,
    ) -> PlanTurn:
        self._prepare_child_memory(session.platform)
        state = await ctx.store.get_state()
        match ev:
            case Begin(goal=goal, max_steps=max_steps):
                state = PlanningState(
                    goal=goal,
                    max_steps=max_steps or self.config.planning_max_steps,
                    executor=executor_kind(self.executor),
                )
            case SubgoalDone():
                pass
        snapshot = await session.observe(screenshot=self.planner.wants_screenshot)
        # Unlike action snapshots, only the current planner observation is retained.
        if state.current is not None:
            if state.results:
                # Copy it instead of updating the result already sent on the event stream.
                result = state.results[-1].model_copy()
                result.before_screen = screen_location(state.current)
                result.after_screen = screen_location(snapshot)
                result.screen_changed = state.current.compare(snapshot)
                state.results[-1] = result
        state.current = snapshot
        await ctx.store.set_state(state)
        package, activity = screen_location(snapshot)
        ctx.write_event_to_stream(
            Observed(
                step=state.executor_steps + state.planner_turns,
                package=package,
                activity=activity,
                planner=True,
            )
        )
        return PlanTurn()

    @step
    async def plan(
        self,
        ctx: Context[PlanningState],
        ev: PlanTurn,
        memory: MemoryResource,
        session: SessionResource,
    ) -> RunSubgoal | StopEvent:
        state = await ctx.store.get_state()
        repair = None
        feedback = None
        output_attempts = 0
        registry = session.registry.with_local_tools(block_tools(memory.memory_blocks))
        base_names = session.registry.by_name.keys()
        tool_names = registry.by_name.keys() - base_names
        prompt = LlamaIndexPromptMemory(memory)
        while remaining_steps(state) > 0:
            state.planner_turns += 1
            child_budget = min(self.config.planning.subgoal_steps, remaining_child_steps(state))
            complete_only = child_budget <= 0
            await ctx.store.set_state(state)
            try:
                planner = self.planner.bind(self.output_schema, repair).with_tools(
                    registry, exclude=base_names, feedback=feedback
                )
                screen = session.screen.current(state.current) if state.current else None
                decision = await planner.with_screen(screen).plan(ctx, prompt)
            except InvalidResponse:
                repair = "Invalid planner tool call"
                continue
            match decision:
                case SelectedCall() as call:
                    if remaining_steps(state) <= 0 or call.tool_name not in tool_names:
                        repair = "Call complete on the final turn; otherwise use an available tool."
                        continue
                    repair = registry.validate(call)
                    if repair is not None:
                        continue
                    try:
                        feedback = str(await registry.execute(call, ctx))
                    except Exception as exc:
                        feedback = tool_error_summary(exc)
                    state = await ctx.store.get_state()
                case Plan(subgoals=subgoals, findings=findings):
                    if complete_only:
                        repair = "Call complete when there is no budget for another subgoal."
                        continue
                    if not subgoals or any(not goal.strip() for goal in subgoals):
                        repair = "set_plan requires a non-empty list of subgoals"
                        ctx.write_event_to_stream(Detail(section="planning", text=repair))
                        continue
                    first, *state.plan = subgoals
                    for finding in findings:
                        finding = finding.strip()
                        if finding and finding not in state.notes:
                            state.notes.append(finding)
                    await ctx.store.set_state(state)
                    return RunSubgoal(goal=first, max_steps=child_budget)
                case Finish(success=False, message=message) if (
                    complete_only and not message.strip()
                ):
                    repair = "Explain what blocked the goal in the complete message."
                    continue
                case Finish(success=success, message=message, output=raw):
                    try:
                        outcome = Outcome.completed(success, message, raw, self.output)
                    except ValidationError:
                        output_attempts += 1
                        repair = (
                            "Planner output is invalid. Correct it to match the complete schema."
                        )
                        ctx.write_event_to_stream(Detail(section="planning", text=repair))
                        if (
                            not complete_only
                            and output_attempts >= self.config.max_output_validation_attempts
                        ):
                            await ctx.store.set_state(state)
                            return self._stop(
                                ctx,
                                state,
                                Outcome(
                                    status=TerminalStatus(
                                        success=False, message=repair, reason="output_attempts"
                                    )
                                ),
                            )
                        continue
                    return self._stop(ctx, state, outcome)
        await ctx.store.set_state(state)
        return self._stop(
            ctx,
            state,
            Outcome(
                status=TerminalStatus(
                    success=False, message="Step limit reached", reason="max_steps"
                )
            ),
        )

    @step
    async def execute(
        self,
        ctx: Context[PlanningState],
        ev: RunSubgoal,
        session: SessionResource,
    ) -> SubgoalDone:
        state = await ctx.store.get_state()
        subgoal = Subgoal(
            text=ev.goal,
            step=state.executor_steps + state.planner_turns,
            budget=state.max_steps,
        )
        ctx.write_event_to_stream(subgoal)
        memory = self._prepare_child_memory(session.platform)()
        offset = state.executor_steps
        start = len(state.actions)
        child = None
        try:
            registry = session.registry.with_local_tools(block_tools(memory.memory_blocks))
            child = AgentWorkflow(
                self.executor,
                config=self.config,
                registry=registry,
                resource_manager=await run_resources(session, memory),
                timeout=None,
            ).run(goal=ev.goal, max_steps=ev.max_steps)
            child_ctx = cast(Context[AgentState], child.ctx)
            async for event in child.stream_events():
                match event:
                    case Finished() | StopEvent():
                        continue
                    case Observed(step=number) | Selected(step=number) | Repaired(step=number):
                        event = event.model_copy(update={"step": number + offset})
                    case Acted(action=action):
                        child_state = await child_ctx.store.get_state()
                        state.actions = [
                            *state.actions[:start],
                            *(
                                offset_action(record, offset)
                                for record in child_state.actions
                                if record.step <= action.step
                            ),
                        ]
                        await ctx.store.set_state(state)
                        event = event.model_copy(update={"action": offset_action(action, offset)})
                ctx.write_event_to_stream(event)
            await child
            final = await child_ctx.store.get_state()
        finally:
            try:
                if child is not None and not child.is_done():
                    await child.cancel_run()
            finally:
                try:
                    await memory.aclose()
                except Exception:
                    _log.warning("Unable to close child run memory")

        status = final.outcome
        assert status is not None
        state.actions = [
            *state.actions[:start],
            *(offset_action(record, offset) for record in final.actions),
        ]
        state.executor_steps += final.actions[-1].step if final.actions else 0
        state.notes = list(dict.fromkeys([*state.notes, *final.notes]))
        result = SubgoalResult(
            subgoal=ev.goal,
            status=status,
            summary=None if status.success else failure_summary(final),
        )
        state.results.append(result)
        ctx.write_event_to_stream(subgoal.model_copy(update={"result": result}))
        await ctx.store.set_state(state)
        return SubgoalDone()
