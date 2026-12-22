"""Choice-model selection, independent of transport and workflows."""

import asyncio
import math
from collections.abc import Collection, Mapping
from dataclasses import replace
from uuid import uuid4

from mobilerun_core import Action, AsyncDevice

from mobilerun_agents.agent.action_selector.base import ActionSelector
from mobilerun_agents.agent.tools.atomic import has_device_atomic_exception, is_native_tool
from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.agent.tools.helpers.usage import visual_tool_names
from mobilerun_agents.errors import SelectorCannotServe
from mobilerun_agents.errors.invalid_response import InvalidResponse
from mobilerun_agents.models.agent.selection import SelectedCall, Selection
from mobilerun_agents.models.agent.turn import PromptMemory, TurnContext
from mobilerun_agents.models.config import DecisionConfig, Vision
from mobilerun_agents.models.events import Detail
from mobilerun_agents.models.selection.decision import Decision, DecisionModel
from mobilerun_agents.models.selection.input import ActionCandidate, DecisionInput
from mobilerun_agents.models.tools.atomic_tool import AtomicTool
from mobilerun_agents.models.workflows.state import AgentState, JevAbstention
from mobilerun_agents.storage.config_file import ConfigLoader
from mobilerun_agents.utils.prompts.rendering import render_prompt


class DecisionSelector(ActionSelector):

    def __init__(
        self,
        model: DecisionModel,
        vision: Vision = "on",
        timeout: float | None = None,
        config: DecisionConfig | None = None,
        exclude: Collection[str] = (),
        min_confidence: float | None = None,
    ) -> None:
        if timeout is not None and timeout <= 0:
            raise ValueError("Decision timeout must be positive")
        if min_confidence is not None and not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")
        self._config = config
        self._overrides = {
            name: value
            for name, value in (("timeout", timeout), ("min_confidence", min_confidence))
            if value is not None
        }
        self.model = model
        self.vision = vision
        self.exclude = frozenset(exclude)

    @property
    def config(self) -> DecisionConfig:
        config = self._config if self._config is not None else ConfigLoader.load().agent.decision
        return config.model_copy(update=self._overrides) if self._overrides else config

    @property
    def timeout(self) -> float:
        return self.config.timeout

    @property
    def min_confidence(self) -> float:
        return self.config.min_confidence

    async def select(
        self,
        ctx: TurnContext[AgentState],
        device: AsyncDevice,
        memory: PromptMemory[AgentState],
        registry: RunToolDispatcher,
        extra: tuple[AtomicTool, ...] = (),
        intent: str = "",
    ) -> Selection:
        # The wrapper advertises that it can handle typed output via its handoff option.
        if registry.requires_typed_completion and not any(
            tool.action.name == "delegate" for tool in extra
        ):
            raise SelectorCannotServe(
                "Jev cannot produce typed output. Use an LLM selector or a delegate."
            )
        config = self.config
        state = await ctx.store.get_state()
        snapshot = state.current
        if snapshot is None:
            raise ValueError("Selection requires a current observation")
        snapshot, live = await self._selection_screen(
            ctx, snapshot, registry, vision=self.vision != "off"
        )
        ui = snapshot.ui
        only = self.vision == "only" or not device.state_provider.tree_supported
        screenshot = (
            await asyncio.to_thread(live.render_screenshot)
            if live is not None and self.vision != "off"
            else None
        )
        tools = registry.tools()
        coordinates, indexed = visual_tool_names(
            member for member in tools if is_native_tool(member)
        )
        fixed = {
            member.metadata.get_name() for member in tools if has_device_atomic_exception(member)
        }
        exclude = self.exclude
        if not screenshot:
            exclude |= coordinates - fixed
        space = ui.geometry.input_size
        if space is None or live is None:
            exclude |= coordinates
        if only or not ui.elements or live is None:
            exclude |= indexed
        offered = {member.metadata.get_name(): member for member in registry.tools(exclude)}
        options = self._candidates(await registry.atomic_tools(exclude, snapshot, state.goal))
        if (
            only
            and screenshot
            and self.model.locates_points
            and "tap" in offered
            and space is not None
            and min(space) >= 4
        ):
            options += (
                ActionCandidate(
                    Action("tap", {}, "device"),
                    render_prompt(config.candidate_prompt, kind="tap"),
                    space,
                ),
            )
        limit = self.model.max_options
        if limit is not None and len(extra) > limit:
            raise ValueError("Extra options exceed the decision model option limit")
        options = self._cap_options(
            options, None if limit is None else limit - len(extra), config.option_ranks
        )
        options += self._candidates(extra)
        if not options:
            names = ", ".join(registry.by_name) or "(none)"
            raise SelectorCannotServe(f"Jev has no usable action among: {names}.")
        context = await memory.read(ctx, vision=False, selector="jev")
        step_context = [self._previous_action_feedback(state), state.repair]
        if snapshot.device_context:
            step_context.append(snapshot.model_dump_json(include={"device_context"}))
        model_request = DecisionInput(
            goal=state.goal,
            previous_action="\n".join(part for part in step_context if part) or None,
            state=None if only else ui,
            screenshot=screenshot,
            memory="\n".join(message.content for message in context),
            registry={
                name: member.metadata.get_parameters_dict() for name, member in offered.items()
            },
            options=options,
            intent=intent,
            detail=lambda section, text: ctx.write_event_to_stream(
                Detail(section=section, text=text)
            ),
        )
        model_request.instructions = render_prompt(
            config.system_prompt,
            **model_request.get_decision_prompt_variables(),
        )
        decision = await asyncio.wait_for(self.model.decide(model_request), config.timeout)
        return self._to_selection(model_request, decision, config)

    @staticmethod
    def _candidates(atomic: tuple[AtomicTool, ...]) -> tuple[ActionCandidate, ...]:
        return tuple(
            ActionCandidate(tool.action, tool.label, context=tool.context) for tool in atomic
        )

    @staticmethod
    def _cap_options(
        options: tuple[ActionCandidate, ...], limit: int | None, ranks: Mapping[str, int]
    ) -> tuple[ActionCandidate, ...]:
        completion = tuple(option for option in options if option.action.name == "complete")
        options = tuple(option for option in options if option.action.name != "complete")
        if limit is None or len(options) <= limit:
            return options + completion
        kept = sorted(
            sorted(range(len(options)), key=lambda i: (ranks.get(options[i].action.name, 0), i))[
                :limit
            ]
        )
        return tuple(options[i] for i in kept) + completion

    def _place(
        self, point: tuple[float, float] | None, space: tuple[float, float], invalid_prompt: str
    ) -> tuple[int, int]:
        if point is None or not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
            raise InvalidResponse(render_prompt(invalid_prompt))
        return (
            min(math.floor(point[0] * space[0]), math.ceil(space[0]) - 1),
            min(math.floor(point[1] * space[1]), math.ceil(space[1]) - 1),
        )

    def _to_selection(
        self, request: DecisionInput, decision: Decision | None, config: DecisionConfig
    ) -> Selection:
        if decision is None:
            return Selection(abstained=True)
        min_confidence = config.min_confidence
        index = decision.option_index
        if index is not None:
            if not 0 <= index < len(request.options):
                raise InvalidResponse(render_prompt(config.invalid_arguments_prompt))
            option = request.options[index]
            action = option.action
            if option.point_space is not None:
                x, y = self._place(
                    decision.point, option.point_space, config.invalid_arguments_prompt
                )
                action = replace(action, arguments={**action.arguments, "x": x, "y": y})
        if index is None or any(
            score is not None and score < min_confidence
            for score in (decision.confidence, decision.target_confidence)
        ):
            if request.detail is not None:
                request.detail(
                    "jev abstain",
                    ("model chose abstain" if index is None else f"score below {min_confidence:g}"),
                )
            return Selection(
                abstained=True,
                thought=decision.thought or None,
                confidence=decision.confidence,
                jev_abstention=JevAbstention(
                    choice="abstain" if index is None else request.options[index].description,
                    confidence=decision.confidence,
                    target_confidence=decision.target_confidence,
                    cutoff=min_confidence,
                    thought=decision.thought or None,
                    choices=request.describe_choices(),
                ),
            )
        if action.name == "complete":
            action = replace(
                action, arguments={**action.arguments, "message": decision.message or None}
            )
        return Selection(
            calls=[
                SelectedCall.model_validate(
                    {
                        "tool_id": f"call_{uuid4().hex}",
                        "tool_name": action.name,
                        "tool_kwargs": action.arguments,
                    }
                )
            ],
            thought=decision.thought or None,
            confidence=decision.confidence,
        )
