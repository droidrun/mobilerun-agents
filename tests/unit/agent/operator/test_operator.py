import asyncio
import logging
from datetime import date
from enum import Enum

import pytest
from mobilerun.core.credentials import DictCredentials
from mobilerun_core import Resource
from mobilerun_core.models.results import ExecutionResult
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    SerializationInfo,
    field_serializer,
)
from workflows import Context, Workflow, step
from workflows.events import StartEvent, StopEvent

from mobilerun_agents import (
    LocalAgentOperator,
    PlanningOperator,
    Selection,
    tool,
)
from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.operators.helpers import execution as consumers
from mobilerun_agents.agent.planner import Planner
from mobilerun_agents.agent.tools.resources import ResourceTools
from mobilerun_agents.models.agent.plan import Finish, Plan
from mobilerun_agents.models.agent.selection import SelectedCall
from mobilerun_agents.models.config import MobileConfig
from mobilerun_agents.models.events import Finished
from mobilerun_agents.models.workflows.state import Outcome, TerminalStatus
from mobilerun_agents.storage.config_file import ConfigLoader
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, fake_device


class Answer(BaseModel):
    count: int


class Script(ActionSelector):
    def __init__(self, *calls):
        self.calls = iter(calls)

    async def select(self, ctx, device, memory, registry):
        name, args = next(self.calls)
        return Selection(calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=args)])


class ScriptPlanner(Planner):
    def __init__(self):
        self.turn = 0

    async def plan(self, ctx, memory):
        self.turn += 1
        if self.turn == 1:
            return Plan(("enter text",))
        return Finish(success=True, message="done", output={"count": 1})


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_python_operators_honor_config_mask_settings(monkeypatch, planning):
    from mobilerun_agents.agent.operators import local_agent
    from mobilerun_agents.agent.operators import planning as planning_module

    config = MobileConfig()
    config.agent.mask_screens = True
    captured = []

    async def execute(*args, **kwargs):
        captured.append(kwargs)
        return ExecutionResult(success=True, device="fake")

    module = planning_module if planning else local_agent
    monkeypatch.setattr(module, "execute_workflow", execute)
    with ConfigLoader.override(config):
        instance = (
            PlanningOperator(ScriptPlanner(), Script())
            if planning
            else LocalAgentOperator(Script())
        )
        await instance.do(fake_device(), "goal")
    assert captured[0]["mask_screens"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_configured_notes_are_callable_and_visible_next_turn(planning, enabled):
    from mobilerun_agents.agent.planner import LlamaIndexPlanner
    from tests.unit.agent.planner.test_llama_index import Replies

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            assert ("note" in registry.by_name) is enabled
            messages = await memory.read(ctx)
            if enabled and not (await ctx.store.get_state()).notes:
                return Selection(
                    calls=[
                        SelectedCall(
                            tool_id="save", tool_name="note", tool_kwargs={"text": "Executor fact"}
                        )
                    ]
                )
            if enabled:
                assert any("Executor fact" in message.content for message in messages)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    config = MobileConfig()
    if enabled:
        config.memory.executor.blocks.append("notes")
        config.memory.planner.blocks.append("notes")
    llm = Replies()
    llm._calls = ([("note", {"text": "Planner fact"})] if enabled else []) + [
        ("set_plan", {"subgoals": ["Look"], "findings": ["Screen fact"]}),
        ("complete", {"success": True, "message": "done"}),
    ]
    operator = (
        PlanningOperator(LlamaIndexPlanner(llm), Selector())
        if planning
        else LocalAgentOperator(Selector())
    )
    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Save observations", max_steps=5)
    assert result.success
    if planning:
        assert result.steps == (5 if enabled else 3)
        assert ("note" in [tool.metadata.get_name() for tool in llm._requests[0][1]]) is enabled
        assert any("Screen fact" in msg.content for msg in llm._requests[-1][0])
        if enabled:
            assert any("Planner fact" in msg.content for msg in llm._requests[1][0])
            assert any("Planner fact" in msg.content for msg in llm._requests[-1][0])
            assert any("Executor fact" in msg.content for msg in llm._requests[-1][0])
            assert [tool.metadata.get_name() for tool in llm._requests[-1][1]] == ["complete"]
    else:
        assert result.steps == (2 if enabled else 1)


@pytest.mark.anyio
async def test_planner_can_save_note_without_budget_for_another_subgoal():
    from mobilerun_agents.agent.planner import LlamaIndexPlanner
    from tests.unit.agent.planner.test_llama_index import Replies

    config = MobileConfig(
        memory={"planner": {"blocks": ["notes"]}},
    )
    llm = Replies()
    llm._calls = [
        ("note", {"text": "Battery full"}),
        ("complete", {"success": True, "message": "done"}),
    ]
    with ConfigLoader.override(config):
        result = await PlanningOperator(LlamaIndexPlanner(llm), Script()).do(
            fake_device(), "Check the battery", max_steps=2
        )
    assert result.success and result.steps == 2
    (first, first_tools), (second, second_tools) = llm._requests
    assert [tool.metadata.get_name() for tool in first_tools] == ["note", "complete"]
    assert [tool.metadata.get_name() for tool in second_tools] == ["complete"]
    assert all("Battery full" not in message.content for message in first)
    assert any("Battery full" in message.content for message in second)
    assert "Note saved." in second[-1].content


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    cfg = MobileConfig()
    cfg.tracing.enabled = False
    return cfg


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_stock_operator_keeps_extension_tool_order_and_exclusions(config, planning):
    dispatched = []

    class Service(Resource):
        id = None

        async def ping(self) -> None:
            pass

        async def read_status(self) -> str:
            dispatched.append(self)
            return "ready"

        async def excluded(self) -> None:
            pass

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            assert [name for name in registry.by_name if name.startswith("fixture__")] == [
                "fixture__ping",
                "fixture__read_status",
            ]
            return await super().select(ctx, device, memory, registry)

    config.tools.exclude = ["fixture.excluded"]
    service = Service()

    class ServiceTools(ResourceTools[Service]):
        family = "service"

    from mobilerun_agents import ToolRegistry

    registry = ToolRegistry.default().with_tools(Service, ServiceTools)
    resources = {"fixture": service}
    selector = Selector(
        ("fixture__read_status", {}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = (
        PlanningOperator(ScriptPlanner(), selector, resources=resources, registry=registry)
        if planning
        else LocalAgentOperator(selector, resources=resources, registry=registry)
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            result = await operator.do(phone, "Read the status", max_steps=5)
    assert result.success
    assert dispatched == [service]


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_execute_maps_result(config, planning):
    selector = Script(
        ("type", {"text": "sample text"}),
        (
            "complete",
            {"success": True, "message": "done", **({} if planning else {"output": {"count": 1}})},
        ),
    )
    operator = (
        PlanningOperator(ScriptPlanner(), selector) if planning else LocalAgentOperator(selector)
    )
    driver = FakeDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            result = await operator.do(phone, "type some sample text", output=Answer)
    assert result.success and result.answer == "done"
    assert result.steps == (4 if planning else 2) and result.output == Answer(count=1)
    assert [call[0] for call in driver.calls if call[0] == "input_text"] == ["input_text"]
    assert result.trajectory_path is None


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_operator_memory_blocks_are_available_to_each_agent(config, monkeypatch, planning):
    from mobilerun_agents import StateBlock
    from mobilerun_agents.agent.memory import registry as block_registry
    from mobilerun_agents.models.workflows.state import AgentState, PlanningState

    monkeypatch.setattr(block_registry.plugins, "discover", lambda group: {})

    class LocalBlock(StateBlock[AgentState | PlanningState, str]):
        name: str = "local"
        priority: int = 3
        role: str

        async def render(self, state):
            return f"{self.role}: {state.goal}"

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            (message,) = await memory.read(ctx)
            goal = next(goals)
            assert f"executor: {goal}" in message.content
            child_memories.append(memory._source)
            return await super().select(ctx, device, memory, registry)

    class LocalPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            (message,) = await memory.read(ctx)
            assert "planner: read count" in message.content
            self.turn += 1
            if self.turn <= 2:
                return Plan((f"enter text {self.turn}",))
            return Finish(success=True, message="done")

    config.memory.executor.blocks = config.memory.planner.blocks = ["local"]
    goals = iter(["enter text 1", "enter text 2"] if planning else ["read count"])
    child_memories = []
    contexts = []

    def factory(context):
        contexts.append(context)
        return LocalBlock(role=context.agent)

    calls = [("complete", {"success": True, "message": "done"})] * (2 if planning else 1)
    selector = Selector(*calls)
    factories = {"local": factory}
    operator = (
        PlanningOperator(LocalPlanner(), selector, memory_blocks=factories)
        if planning
        else LocalAgentOperator(selector, memory_blocks=factories)
    )
    with ConfigLoader.override(config):
        assert (await operator.do(fake_device(), "read count")).success
    if planning:
        first, second = child_memories
        assert first.memory_blocks[0] is not second.memory_blocks[0]
        assert [context.agent for context in contexts] == ["executor", "planner", "executor"]
        assert contexts[1].state.executor == "custom"
    else:
        assert [context.agent for context in contexts] == ["executor"]


@pytest.mark.anyio
async def test_planning_rejects_invalid_child_memory_before_device_observation(config):
    provider = ScriptedStateProvider(AssertionError("must not observe with invalid memory"))

    config.memory.executor.blocks = ["local"]
    # Returning a wrong name can only be detected by actually building the block.
    from mobilerun_agents.agent.memory.blocks.goal import GoalBlock

    operator = PlanningOperator(
        ScriptPlanner(), Script(), memory_blocks={"local": lambda _: GoalBlock()}
    )
    with ConfigLoader.override(config), pytest.raises(ValueError, match=r"'local'.*'goal'"):
        await operator.do(fake_device(state_provider=provider), "read count")
    assert provider.calls == []


@pytest.mark.anyio
async def test_typed_planning_uses_untyped_decision_executor_completion(config):
    from mobilerun_agents.agent.action_selector import DecisionSelector
    from mobilerun_agents.models.selection.decision import Decision

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            schema = request.registry["complete"]
            assert "output" not in schema["properties"]
            index = next(
                i
                for i, option in enumerate(request.options)
                if option.action.name == "complete" and option.action.arguments["success"]
            )
            return Decision(option_index=index)

    class TypedPlanner(ScriptPlanner):
        def bind(self, output_schema, repair):
            assert output_schema == Answer.model_json_schema()
            return self

    class TypedAgent(Script):
        async def select(self, ctx, device, memory, registry):
            schema = registry.by_name["complete"].metadata.get_parameters_dict()
            assert "output" in schema["properties"]
            return await super().select(ctx, device, memory, registry)

    planner = PlanningOperator(TypedPlanner(), DecisionSelector(Model(), vision="off"))
    agent = LocalAgentOperator(
        TypedAgent(("complete", {"success": True, "message": "done", "output": {"count": 2}}))
    )
    with ConfigLoader.override(config):
        result = await planner.do(fake_device(), "read count", output=Answer)
        agent_result = await agent.do(fake_device(), "read count", output=Answer)
    assert result.success and result.steps == 3 and result.output == Answer(count=1)
    assert agent_result.success and agent_result.output == Answer(count=2)


@pytest.mark.anyio
async def test_run_telemetry_uses_actual_run_configuration(config, monkeypatch):
    from mobilerun import telemetry

    events = []
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)
    config.tracing.enabled = False
    config.agent.system_prompt = "custom private prompt"
    selector = Script(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        result = await LocalAgentOperator(selector).do(
            fake_device(), "private goal", max_steps=7, timeout=60
        )
    assert result.success
    started = next(props for name, props in events if name == "run_started")
    assert set(started) == {
        "run_id",
        "goal",
        "llms",
        "tools",
        "max_steps",
        "timeout",
        "vision",
        "reasoning",
        "enable_tracing",
        "custom_prompts",
    }
    assert started["max_steps"] == 7
    assert started["timeout"] == 60
    assert started["llms"] == {
        "manager": "None",
        "executor": "None",
        "fast_agent": "None",
        "app_opener": "None",
    }
    assert started["vision"] == {"manager": False, "executor": False, "fast_agent": False}
    assert started["reasoning"] is False
    assert started["enable_tracing"] is False
    assert started["custom_prompts"] == {"system_prompt": "custom"}
    assert "complete" in started["tools"].split(",")
    assert started["goal"] == "private goal"
    assert "custom private prompt" not in str(events)
    finished = next(props for name, props in events if name == "run_finished")
    assert set(finished) == {
        "run_id",
        "success",
        "steps",
        "unique_packages_count",
        "unique_activities_count",
    }


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["mailbox", "sms"])
async def test_framework_code_is_available_as_tool_feedback(config, caplog, monkeypatch, kind):
    from llama_index.core.llms import ChatMessage, ChatResponse
    from mobilerun_core import Mailbox, PhoneNumber

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "314159"

    class Mail(Mailbox):
        id = None
        address = "fixture@example.test"

        async def wait_for_otp(self, **kwargs):
            return code

    class Number(PhoneNumber):
        id = None
        phone_number = None

        async def wait_for_code(self, **kwargs):
            return code

        async def messages(self, **kwargs):
            return []

        async def send(self, to, text):
            pytest.fail("sending is not allowed")

    resource, read = (
        (Mail(), "email__wait_for_otp") if kind == "mailbox" else (Number(), "sms__wait_for_code")
    )

    class Model(LLMSelector):
        requests = []

        async def _achat(self, messages, **kwargs):
            prompt = "\n".join(message.model_dump_json() for message in messages)
            self.requests.append(prompt)
            match len(self.requests):
                case 1:
                    call = f'<invoke name="{read}"></invoke>'
                case 2:
                    if code in prompt:
                        call = f'<invoke name="type"><parameter name="text">{code}</parameter></invoke>'
                    else:
                        call = '<invoke name="wait"></invoke>'
                case _:
                    call = (
                        '<invoke name="complete"><parameter name="success">true</parameter>'
                        '<parameter name="message">Done</parameter></invoke>'
                    )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content=f"<function_calls>{call}</function_calls>"
                )
            )

    class CodeDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            assert text == code
            return await super().input_text(text, **kwargs)

    driver = CodeDriver()
    model = Model(vision="off")
    caplog.set_level("DEBUG", logger="mobilerun_agents.agent.logs.console")
    with ConfigLoader.override(config):
        result = await LocalAgentOperator(model, resources=[resource]).do(
            fake_device(driver=driver), "Type the code from the message"
        )
    first, next_step, later = model.requests
    assert code in next_step
    assert code not in first and code in later
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1
    assert result.success
    assert code in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_screens_remain_live_without_saving_pngs(config, planning):
    driver = FakeDriver()
    finish = ("complete", {"success": True, "message": "done"})
    seen = []

    @tool
    async def protect(value: str) -> None:
        """Accept a private fixture value."""

    class VisionScript(Script):
        async def select(self, ctx, device, memory, registry):
            snapshot = (await ctx.store.get_state()).current
            _, live = await registry.screen.with_image(snapshot)
            seen.append(live.screenshot if live is not None else None)
            return await super().select(ctx, device, memory, registry)

    async with fake_device(driver=driver) as phone:
        with ConfigLoader.override(config):
            first = VisionScript(("protect", {"value": "fixture-sensitive-vision"}), finish)
            sensitive = await LocalAgentOperator(first, tools=[protect]).do(phone, "first run")
            selector = VisionScript(finish)
            later_operator = (
                PlanningOperator(ScriptPlanner(), selector)
                if planning
                else LocalAgentOperator(selector)
            )
            later = await later_operator.do(phone, "later run")
    async with fake_device() as fresh:
        with ConfigLoader.override(config):
            clean = await LocalAgentOperator(VisionScript(finish)).do(fresh, "fresh device")
    assert sensitive.success and later.success and clean.success
    assert len(seen) == 4 and all(
        image and image.startswith(b"\x89PNG\r\n\x1a\n") for image in seen
    )
    assert all(run.trajectory_path is None for run in (sensitive, later, clean))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "success, expected",
    [(True, "Goal achieved."), (False, "Goal cannot be achieved with the available actions.")],
)
async def test_absent_completion_message_only_gets_a_display_default(
    config, caplog, success, expected
):
    selector = Script(("complete", {"success": success, "message": None}))
    caplog.set_level("INFO", logger="mobilerun_agents.agent.logs.console")
    with ConfigLoader.override(config):
        result = await LocalAgentOperator(selector).do(fake_device(), "do the task")
    assert result.answer == expected and result.success is success
    assert any(expected in message for message in caplog.messages)


@pytest.mark.anyio
async def test_subgoal_display_default_does_not_replace_raw_message(config, caplog):
    replanning = asyncio.Event()
    may_finish = asyncio.Event()
    reported = asyncio.Event()

    class PausedPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            if (await ctx.store.get_state()).results:
                assert (await ctx.store.get_state()).results[-1].status.message is None
                replanning.set()
                await may_finish.wait()
            return await super().plan(ctx, memory)

    class ProgressLog(logging.Handler):
        def emit(self, record):
            if record.getMessage() == "✓ subgoal: Goal achieved.":
                reported.set()

    planner = PausedPlanner()
    selector = Script(("complete", {"success": True, "message": None}))
    caplog.set_level("INFO", logger="mobilerun_agents.agent.logs.console")
    logger = logging.getLogger("mobilerun_agents.agent.logs.console")
    progress_log = ProgressLog()
    logger.addHandler(progress_log)
    try:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                PlanningOperator(planner, selector).do(fake_device(), "do the task")
            )
            try:
                await asyncio.wait_for(replanning.wait(), timeout=5)
                await asyncio.wait_for(reported.wait(), timeout=5)
            finally:
                may_finish.set()
                result = await task
    finally:
        logger.removeHandler(progress_log)
    assert result.answer == "done"
    assert "✓ subgoal: Goal achieved." in caplog.messages


@pytest.mark.anyio
async def test_nested_vault_tool_masks_later_screen_content(config):
    marker = "fixture-visible-vault-value"

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class VerifyScreen(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            if selection.calls[0].tool_name == "complete":
                snapshot = (await ctx.store.get_state()).current
                snapshot, live = await registry.screen.with_image(snapshot)
                assert marker not in snapshot.ui.model_dump_json()
                assert "***" in snapshot.ui.formatted_text
                assert live is not None and live.screenshot is not None
            return selection

    driver = EchoDriver()
    async with fake_device(driver=driver) as phone:
        vault = DictCredentials({"sample": marker})
        selector = VerifyScreen(
            ("vault__type_secret", {"name": "sample"}),
            ("complete", {"success": True, "message": "done"}),
        )
        with ConfigLoader.override(config):
            result = await LocalAgentOperator(selector, resources=[vault], mask_screens=True).do(
                phone, "fill it"
            )
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1


@pytest.mark.anyio
async def test_abnormal_planning_finish_reports_shared_step_count(config, monkeypatch):
    finished = []

    class FailingSelector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            raise RuntimeError("fixture executor failure")

    original_finish = consumers.ConsoleLog.finish

    def capture(console, success, message, steps):
        finished.append(steps)
        return original_finish(console, success, message, steps)

    monkeypatch.setattr(consumers.ConsoleLog, "finish", capture)
    with (
        ConfigLoader.override(config),
        pytest.raises(RuntimeError, match="fixture executor failure"),
    ):
        await PlanningOperator(ScriptPlanner(), FailingSelector()).do(fake_device(), "goal")
    assert finished == [1]


@pytest.mark.anyio
async def test_cancellation_during_second_planner_turn_reports_three_steps(config, caplog):
    second_turn = asyncio.Event()

    class BlockingPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            if self.turn == 1:
                second_turn.set()
                await asyncio.Future()
            return await super().plan(ctx, memory)

    caplog.set_level(logging.INFO, logger="mobilerun_agents.agent.logs.console")
    selector = Script(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        run = asyncio.create_task(
            PlanningOperator(BlockingPlanner(), selector).do(fake_device(), "goal")
        )
        try:
            await asyncio.wait_for(second_turn.wait(), 5)
        finally:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run

    assert "cancelled (3 steps)" in caplog.text


class Aliased(BaseModel):
    order_id: str = Field(alias="orderId")


class SplitAliases(BaseModel):
    order_id: str = Field(validation_alias="incomingId", serialization_alias="outgoingId")


class Status(str, Enum):
    READY = "ready"


class StrictOutput(BaseModel):
    model_config = ConfigDict(strict=True)
    day: date
    status: Status


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"orderId": "A1"}, Aliased(orderId="A1")),
        ({"incomingId": "A1"}, SplitAliases(incomingId="A1")),
        (
            {"day": "2026-01-02", "status": "ready"},
            StrictOutput(day=date(2026, 1, 2), status=Status.READY),
        ),
        (None, RootModel[None](None)),
    ],
)
async def test_typed_output_preserves_validated_json(config, planning, raw, expected):
    class Planner(ScriptPlanner):
        async def plan(self, ctx, memory):
            return Finish(success=True, message="done", output=raw)

    selector = Script(("complete", {"success": True, "message": "done", "output": raw}))
    operator = PlanningOperator(Planner(), selector) if planning else LocalAgentOperator(selector)
    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "read order", output=type(expected))

    assert result.success and result.output == expected


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [None, {"count": "fixture-value"}])
async def test_missing_or_invalid_public_output_fails_without_values(config, caplog, payload):
    from mobilerun_agents.agent.tools.resources import Toolset

    class InvalidOutputWorkflow(Workflow):
        @step
        async def finish(self, ctx: Context, ev: StartEvent) -> StopEvent:
            outcome = Outcome(
                status=TerminalStatus(success=True, reason="complete"),
                output=payload,
            )
            ctx.write_event_to_stream(Finished(steps=1))
            return StopEvent(result=outcome)

    async with fake_device() as phone:
        result = await consumers.execute_workflow(
            InvalidOutputWorkflow,
            config,
            phone,
            "read",
            (),
            Answer,
            1,
            5,
            memory_factory=lambda: RunMemory.for_executor(config, "android"),
            resource_tools=Toolset(()),
        )
    assert not result.success and result.output is None
    assert "fixture-value" not in result.answer
    assert [
        record.getMessage() for record in caplog.records if record.name == consumers.__name__
    ] == [result.answer]


@pytest.mark.anyio
async def test_public_output_does_not_require_contextual_serialization(config, caplog):
    marker = "fixture-contextual-output"

    class ContextualOutput(BaseModel):
        text: str = marker

        @field_serializer("text")
        def serialize_text(self, value: str, info: SerializationInfo) -> str:
            return info.context["prefix"] + value

    selector = Script(("complete", {"success": True, "message": "done", "output": {}}))
    with ConfigLoader.override(config):
        result = await LocalAgentOperator(selector).do(
            fake_device(), "read", output=ContextualOutput
        )

    assert result.success and result.output == ContextualOutput(text=marker)
    assert not [r for r in caplog.records if r.name == consumers.__name__]


@pytest.mark.anyio
@pytest.mark.parametrize("exit_kind", ["success", "failure", "cancellation"])
@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("planning", [False, True])
async def test_run_memory_closes_after_workflow(
    config, monkeypatch, caplog, exit_kind, close_fails, planning
):
    started = asyncio.Event()
    operations = []
    used = []
    closed = []
    original_close = RunMemory.aclose

    async def close(memory):
        operations.append("close")
        closed.append(memory)
        await original_close(memory)
        if close_fails:
            raise RuntimeError("fixture close failure")

    async def stop(memory):
        used.append(memory._source)
        started.set()
        try:
            if exit_kind == "failure":
                raise ValueError("fixture workflow failure")
            if exit_kind == "cancellation":
                await asyncio.Future()
        finally:
            operations.append("workflow exited")

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            await stop(memory)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="complete",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    class Planner(ScriptPlanner):
        async def plan(self, ctx, memory):
            await stop(memory)
            return Finish(True, "done")

    monkeypatch.setattr(RunMemory, "aclose", close)
    operator = (
        PlanningOperator(Planner(), Selector()) if planning else LocalAgentOperator(Selector())
    )
    with ConfigLoader.override(config):
        run = asyncio.create_task(operator.do(fake_device(), "goal"))
        await asyncio.wait_for(started.wait(), 5)
        if exit_kind == "cancellation":
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        elif exit_kind == "failure":
            with pytest.raises(ValueError, match="fixture workflow failure"):
                await run
        else:
            assert (await run).success

    assert operations == ["workflow exited", "close"]
    assert len(used) == len(closed) == 1 and used[0] is closed[0]
    if planning:
        assert [block.name for block in used[0].memory_blocks] == config.memory.planner.blocks
    assert ("Unable to close run memory" in caplog.text) == close_fails
    assert "fixture close failure" not in caplog.text
