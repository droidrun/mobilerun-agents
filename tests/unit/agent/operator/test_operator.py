import asyncio
import json
import logging
import re
import warnings
from dataclasses import replace
from datetime import date
from enum import Enum
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from mobilerun.core.extensions import Extension
from mobilerun.core.extensions import tool as extension_tool
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.macro import load_macro
from mobilerun.macro.settings import get_macro_settings
from mobilerun.models.context import ContextItem
from mobilerun.models.results import ExecutionResult
from mobilerun_core import Device
from mobilerun_core.domains import DictCredentials
from mobilerun_core.domains.cloud import WaitFailureError
from mobilerun_core.testing import FakeDevice, FakeMailbox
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
    Acted,
    ExternalOperator,
    Finished,
    MacroAgentOperator,
    MobilerunAgent,
    PlanningOperator,
    RunEvent,
    Selected,
    Selection,
    StopRun,
    UserActionRequest,
    request_user_action,
    tool,
)
from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.action_selector.loader import NoModelConfigured
from mobilerun_agents.agent.analytics import consumer as run_analytics
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.agent.operators import agent as agent_entry
from mobilerun_agents.agent.operators import consumers
from mobilerun_agents.agent.operators import planning as planning_entry
from mobilerun_agents.agent.planner import Finish, Plan, Planner
from mobilerun_agents.agent.workflows.core.state import Outcome, TerminalStatus
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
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
async def test_plain_tool_runs_with_device_and_context_injected(config, planning):
    async def lookup_order(email: str, device: Device, ctx: Context) -> str:
        """Find the newest order for an email address."""
        assert email == "buyer@example.test"
        assert device is phone
        assert (await ctx.store.get_state()).goal
        return "A-17"

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            actions = (await ctx.store.get_state()).actions
            if not actions:
                name, arguments = "lookup_order", {"email": "buyer@example.test"}
            else:
                assert actions[-1].ok
                assert "A-17" in actions[-1].summary
                name, arguments = "complete", {"success": True, "message": actions[-1].summary}
            return Selection(
                calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=arguments)]
            )

    class OrderPlanner(Planner):
        wants_screenshot = False

        async def plan(self, ctx, memory):
            results = (await ctx.store.get_state()).results
            if not results:
                return Plan(("Look up the newest order",))
            return Finish(success=True, message=results[-1].status.message)

    selector = Selector()
    operator = (
        PlanningOperator(OrderPlanner(), selector, tools=[lookup_order], record=False)
        if planning
        else MobilerunAgent(selector, tools=[lookup_order], record=False)
    )
    with ConfigLoader.override(config):
        async with FakeDevice.build() as phone:
            result = await operator.do(phone, "Look up the newest order", max_steps=5)

    assert result.success
    assert result.answer is not None and "A-17" in result.answer


@pytest.mark.parametrize("factory", [MobilerunAgent, PlanningOperator], ids=["direct", "planning"])
def test_operator_rejects_extensions(factory):
    with pytest.raises(TypeError, match="extensions"):
        factory(extensions=[])


@pytest.mark.parametrize("name", ["agent", "planning"])
def test_external_agent_selects_mailbox_without_warning(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        wrapper = ExternalOperator(name, tools=[FakeMailbox()])

    assert {tool.name for tool in wrapper._operator.tools()} == {
        "mailbox_messages",
        "mailbox_wait_for_otp",
    }


def test_agent_operator_is_the_legacy_name():
    from mobilerun_agents import AgentOperator

    assert AgentOperator is MobilerunAgent


@pytest.mark.parametrize(
    "invalid",
    [
        "sync",
        "no-docstring",
        "no-type-hint",
        "class",
        "object",
        "domain-method",
        "extension-method",
        "collection-method",
    ],
)
def test_invalid_tools_fail_at_construction(invalid):
    def sync_tool() -> str:
        """Return a fixture value."""
        return "order"

    async def undocumented_tool() -> str:
        return "order"

    async def untyped_tool(email) -> str:
        """Return a fixture value."""
        return "order"

    class Mail(Extension):
        cloud_native = True

        @extension_tool
        async def send(self, to: str) -> None:
            """Send a fixture message."""
            pytest.fail("A rejected method must not run")

    item = {
        "sync": sync_tool,
        "no-docstring": undocumented_tool,
        "no-type-hint": untyped_tool,
        "class": FakeDevice,
        "object": object(),
        "domain-method": FakeDevice.build().screenshot_bytes,
        "extension-method": Mail(name="mail").send,
        "collection-method": DictCredentials({"login": "fixture"}).get,
    }[invalid]
    message = {
        "no-type-hint": "Tool parameter 'email' needs a type hint",
        "domain-method": "Method is outside the native action set",
        "extension-method": (
            "tools= takes devices, mailboxes and other domain objects, "
            "their methods, or Extension instances. "
            "Use MobilerunAgent from mobilerun-agents to pass your own functions. "
            "Pass the extension itself, not one of its methods."
        ),
        "collection-method": (
            "tools= takes devices, mailboxes and other domain objects, "
            "their methods, or Extension instances. "
            "Use MobilerunAgent from mobilerun-agents to pass your own functions. "
            "Pass the extension itself, not one of its methods."
        ),
    }.get(
        invalid,
        "tools= takes async functions with a docstring, devices, "
        "mailboxes and other domain objects, or their methods.",
    )
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        MobilerunAgent(tools=[item])


@pytest.mark.anyio
@pytest.mark.parametrize("entry", ["run", "tasks"], ids=["function-run", "own-method-tasks"])
async def test_mixed_tools_run_locally(config, entry):
    from mobilerun import Tasks

    calls = []

    async def lookup_order(email: str) -> str:
        """Find the newest order for an email address."""
        calls.append(email)
        return "A-17"

    class Orders:
        async def lookup_order(self, email: str) -> str:
            """Find the newest order for an email address."""
            return await lookup_order(email)

    class Probe(Script):
        async def select(self, ctx, device, memory, registry):
            assert set(registry.by_name) == {
                "lookup_order",
                "tap",
                "mailbox_wait_for_otp",
                "complete",
            }
            actions = (await ctx.store.get_state()).actions
            assert all(action.ok for action in actions)
            if len(actions) == 3:
                assert "A-17" in actions[-1].summary
            return await super().select(ctx, device, memory, registry)

    mailbox = FakeMailbox(codes=["123456"])
    selector = Probe(
        ("tap", {"x": 1, "y": 2}),
        ("mailbox_wait_for_otp", {"id": mailbox.id}),
        ("lookup_order", {"email": "buyer@example.test"}),
        ("complete", {"success": True, "message": "A-17"}),
    )
    with ConfigLoader.override(config):
        async with FakeDevice.build() as phone:
            agent = MobilerunAgent(
                selector,
                tools=[
                    lookup_order if entry == "run" else Orders().lookup_order,
                    phone.tap,
                    mailbox.wait_for_otp,
                ],
                record=False,
            )
            goal = "Sign in and open the newest order"
            if entry == "run":
                task = await agent.run(device=phone, task=goal)
            else:
                tasks = Tasks(device=phone, agent=agent)
                task = await tasks.run(task=goal)
            result = await task.wait()

    assert result.succeeded and result.message == "A-17"
    assert ("tap", 1, 2) in phone.calls
    assert len(mailbox.waits) == 1
    assert calls == ["buyer@example.test"]


@pytest.mark.anyio
async def test_decision_model_picks_mailbox_tool_and_completes(config):
    from mobilerun_agents.agent.action_selector import DecisionSelector
    from mobilerun_agents.agent.action_selector.decision_model.base import Decision

    class Model:
        max_options = None
        locates_points = False

        def __init__(self):
            self.choices = iter(["mailbox_wait_for_otp", "complete"])

        async def decide(self, request):
            name = next(self.choices)
            index = next(
                i for i, option in enumerate(request.options) if option.action.name == name
            )
            return Decision(option_index=index)

    mailbox = FakeMailbox(id="mail-1", codes=["123456"])
    agent = MobilerunAgent(
        DecisionSelector(Model(), vision="off"), tools=[mailbox], native_names=(), record=False
    )
    with ConfigLoader.override(config):
        async with FakeDevice.build() as phone:
            result = await agent.do(phone, "Read the verification code", max_steps=2)
    assert result.success and result.steps == 2
    assert len(mailbox.waits) == 1


@pytest.mark.anyio
async def test_tools_credential_survives_copy_and_masks_screen(config):
    marker = "fixture-visible-value"

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class Probe(Script):
        async def select(self, ctx, device, memory, registry):
            assert set(registry.by_name) == _DEFAULT_DRIVER_ACTIONS | {
                "credential_type_field",
                "complete",
            }
            state = await ctx.store.get_state()
            if state.actions:
                assert state.actions[-1].ok
                assert "***" in state.current.ui.formatted_text
                assert marker not in state.current.ui.model_dump_json()
            return await super().select(ctx, device, memory, registry)

    credential = await DictCredentials({"sample": marker}).get("/sample")
    service = Extension(name="bench")
    selector = Probe(
        ("credential_type_field", {"id": "/sample", "field": "password"}),
        ("complete", {"success": True, "message": "done"}),
    )
    original = MobilerunAgent(selector, tools=[service, credential], record=False)
    agent = original.with_masking(mask_screens=True)
    assert agent.selection == (service, credential)
    assert agent.resources == (credential,)
    driver = EchoDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            result = await agent.do(phone, "Enter the saved value")
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True], ids=["direct", "planning"])
async def test_core_credential_is_masked_in_actions_only_run(config, planning):
    marker = "fixture-visible-vault-value"
    seen = []

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class Probe(Script):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            if state.actions:
                assert state.actions[-1].ok
                ui = state.current.ui
                seen.append(("***" in ui.formatted_text, marker in ui.model_dump_json()))
            return await super().select(ctx, device, memory, registry)

    driver = EchoDriver()
    async with fake_device(driver=driver) as phone:
        vault = await DictCredentials({"login": marker}).get("/login")
        selector = Probe(
            ("credential_type_field", {"id": "/login", "field": "password"}),
            ("complete", {"success": True, "message": "done"}),
        )
        options = dict(tools=[vault], mask_screens=True, record=True)
        agent = (
            PlanningOperator(ScriptPlanner(), selector, **options)
            if planning
            else MobilerunAgent(selector, **options)
        )
        with ConfigLoader.override(config):
            result = await agent.do(phone, "Enter the saved value")
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1
    assert seen == [(True, False)]


@pytest.mark.anyio
async def test_borrowed_screen_recorder_must_cover_core_credential(config, tmp_path):
    async with fake_device() as phone:
        vault = await DictCredentials({"login": "fixture-value"}).get("/login")
        agent = MobilerunAgent(
            Script(("complete", {"success": True, "message": "done"})),
            tools=[vault],
            mask_screens=True,
            record=True,
        )
        with ConfigLoader.override(config):
            async with ScreenRecording(phone, runs_dir=tmp_path) as recorder:
                with pytest.raises(ValueError, match="does not cover credential"):
                    await agent.do(phone, "Finish", recorder=recorder)
            async with ScreenRecording(
                phone, runs_dir=tmp_path, resources=[vault], mask=True
            ) as recorder:
                assert (await agent.do(phone, "Finish", recorder=recorder)).success


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_python_operators_honor_config_mask_settings(monkeypatch, planning):
    from mobilerun_agents.agent.operators import agent
    from mobilerun_agents.agent.operators import planning as planning_module

    config = MobileConfig()
    config.agent.mask_screens = True
    config.recording.mask_recordings = True
    captured = []

    async def execute(*args, **kwargs):
        captured.append(kwargs)
        return ExecutionResult(success=True, device="fake")

    credential = await DictCredentials({"login": "fixture-marker"}).get("/login")
    vault = DictCredentials({"extra": "screen-only"})
    module = planning_module if planning else agent
    monkeypatch.setattr(module, "execute_workflow", execute)
    with ConfigLoader.override(config):
        instance = (
            PlanningOperator(ScriptPlanner(), Script(), tools=[credential])
            if planning
            else MobilerunAgent(Script(), tools=[credential])
        )
        masked = instance.with_masking(screen_resources=[vault])
        await masked.do(fake_device(), "goal")
    granted, screen_only = captured[0]["resources"]
    assert granted is credential
    assert screen_only is vault
    assert masked.resources == instance.resources == (credential,)
    assert captured[0]["mask_screens"] is True
    assert captured[0]["mask_recordings"] is True


@pytest.mark.parametrize("planning", [False, True])
def test_with_masking_returns_independent_handoff_copy(planning):
    vault = DictCredentials({"login": "example"})
    instance = PlanningOperator() if planning else MobilerunAgent()
    masked = instance.with_masking(
        screen_resources=[vault], mask_screens=True, mask_recordings=True
    )
    assert masked is not instance
    assert masked._screen_resources == (vault,)
    assert masked._mask_screens and masked._mask_recordings
    assert (
        not instance._screen_resources
        and not instance._mask_screens
        and not instance._mask_recordings
    )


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

    config = MobileConfig(recording={"enabled": False})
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
        else MobilerunAgent(Selector())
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
        recording={"enabled": False},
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
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("MOBILERUN_MACRO_DIRECTORY", str(tmp_path / "macros"))
    cfg = MobileConfig()
    cfg.tracing.enabled = False
    return cfg


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_operator_supplies_extensions_and_context_per_run(config, monkeypatch, planning):
    context_reads = []
    sessions = []

    class Service(Extension):
        async def context(self):
            context_reads.append(self)
            return [ContextItem(source="fixture", kind="status", data={"state": "ready"})]

    @tool
    async def count() -> int:
        """Return a fixture count."""
        return 1

    async def execute_workflow(
        factory, cfg, device, goal, tools, output, max_steps, timeout, **options
    ):
        assert device is phone and cfg is config
        assert tools == (count,) and output is Answer
        assert options["extensions"] is operator.extensions
        assert options["extensions"] == (service,)
        assert (goal, max_steps, timeout) == ("read it", 4, 2.5)
        assert options["recorder"] is recorder and options["full_evidence"] is False
        assert options.get("planning", False) is planning
        assert not context_reads or len(context_reads) == len(sessions)
        (item,) = await options["context_supplier"]()
        assert item.data == {"state": "ready"}
        sessions.append(item)
        return result

    monkeypatch.setattr(
        planning_entry if planning else agent_entry, "execute_workflow", execute_workflow
    )
    service = Service(name="fixture")
    result = ExecutionResult[Answer](success=True, output=Answer(count=1), device="demo")
    async with fake_device() as phone:
        recorder = ActionRecording(phone)
        options = dict(tools=[count, service], recorder=recorder)
        operator = (
            PlanningOperator(ScriptPlanner(), Script(), **options)
            if planning
            else MobilerunAgent(Script(), **options)
        )
        assert not context_reads
        with ConfigLoader.override(config):
            for _ in range(2):
                returned = await operator.do(
                    phone, "read it", output=Answer, max_steps=4, timeout=2.5
                )
                assert returned is result
    assert context_reads == [service, service]


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_stock_operator_keeps_extension_tool_order_and_exclusions(config, planning):
    compiled = []
    dispatched = []

    def expand(bound):
        compiled.append(bound.__self__)

        async def read_status() -> str:
            return await bound()

        return (read_status,)

    class Service(Extension):
        @extension_tool
        async def ping(self) -> None:
            pass

        @extension_tool(to_atomic=expand)
        async def status(self) -> str:
            dispatched.append(self)
            return "ready"

        @extension_tool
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
    service = Service(name="fixture")
    selector = Selector(
        ("fixture__read_status", {}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = (
        PlanningOperator(ScriptPlanner(), selector, tools=(service,), record=False)
        if planning
        else MobilerunAgent(selector, tools=(service,), record=False)
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            result = await operator.do(phone, "Read the status", max_steps=5)
    assert result.success
    assert compiled == dispatched == [service]


@pytest.mark.anyio
async def test_legacy_selector_can_read_device_platform_and_tree_support(config):
    seen = []

    class LegacySelector(Script):
        async def select(self, ctx, device, memory, registry):
            seen.append((device.info().platform, device.state_provider.tree_supported))
            return await super().select(ctx, device, memory, registry)

    selector = LegacySelector(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        phone = fake_device()
        with patch.object(phone.state_provider, "tree_supported", False):
            async with phone:
                result = await MobilerunAgent(selector, record=False).do(phone, "Finish")
    assert result.success
    assert seen == [("android", False)]


@pytest.mark.anyio
async def test_local_tasks_run_installed_agent_with_only_the_selected_action(config):
    from mobilerun import Tasks
    from mobilerun.core.operator import load_operator

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            assert set(registry.by_name) == {"tap", "complete"}
            return await super().select(ctx, facts, memory, registry)

    selector = Probe(
        ("tap", {"x": 1, "y": 2}),
        ("complete", {"success": True, "message": "Tapped once"}),
    )
    plugin = load_operator("agent")
    assert plugin is MobilerunAgent
    driver = FakeDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            operator = plugin(selector=selector, tools=[phone.tap], record=False)
            tasks = Tasks(device=phone, agent=operator)
            started = await tasks.run(task="Tap once")
            status = await started.wait()

    assert status.status == "completed" and status.succeeded
    assert status.message == "Tapped once" and status.steps == 2
    assert [args for name, args, _ in driver.calls if name == "tap"] == [(1, 2)]


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["cancelled", "execution_timeout", "agent_failed"])
async def test_local_tasks_report_unsuccessful_agent_runs(config, reason):
    from mobilerun import Tasks
    from mobilerun_core.domains import wait_or_stop

    selecting = asyncio.Event()

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            if reason == "cancelled":
                selecting.set()
                await asyncio.Future()
            return await super().select(ctx, facts, memory, registry)

    selector = Probe(("complete", {"success": False, "message": "Blocked"}))
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            operator = MobilerunAgent(selector, tools=[phone.tap], record=False)
            tasks = Tasks(device=phone, agent=operator)
            started = await tasks.run(
                task="Tap once", execution_timeout=0 if reason == "execution_timeout" else None
            )
            if reason == "cancelled":
                await asyncio.wait_for(selecting.wait(), 5)
                assert (await started.stop()).cancelled
            status = await wait_or_stop(started, timeout=5)

    assert status.terminal and not status.succeeded
    if reason == "cancelled":
        assert status.status == "cancelled"
    else:
        assert status.status == "failed" and status.failure_code == reason
    if reason == "agent_failed":
        assert status.message == "Blocked" and status.steps == 1


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_execute_maps_result_and_exports_recorded_actions(config, planning):
    selector = Script(
        ("type", {"text": "sample text"}),
        (
            "complete",
            {"success": True, "message": "done", **({} if planning else {"output": {"count": 1}})},
        ),
    )
    operator = PlanningOperator(ScriptPlanner(), selector) if planning else MobilerunAgent(selector)
    driver = FakeDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            result = await operator.do(phone, "type some sample text", output=Answer)
    assert result.success and result.answer == "done"
    assert result.steps == (4 if planning else 2) and result.output == Answer(count=1)
    assert [call[0] for call in driver.calls if call[0] == "input_text"] == ["input_text"]
    folder = Path(result.trajectory_path)
    manifest = json.loads((folder / "run.json").read_text())
    assert manifest["status"] == "succeeded" and manifest["kind"] == "agent"
    assert {path.name for path in folder.iterdir()} == {"agent.json", "run.json", "steps.jsonl"}
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    assert [(step["i"], step["action"], step["by"]) for step in steps] == [(1, "type", "agent")]
    evidence = json.loads((folder / "agent.json").read_text())
    assert [(row["text"], row["step_ids"]) for row in evidence if row["kind"] == "plan"] == (
        [("enter text", [1])] if planning else []
    )
    assert [(row["text"], row["step_ids"]) for row in evidence if row["kind"] == "tool"] == [
        ("type", [1]),
        ("complete", []),
    ]
    macro_path = Path(get_macro_settings().macro_directory) / folder.name / "v1.jsonl"
    assert [
        (step.i, step.action.name, step.action.arguments["text"]) for step in load_macro(macro_path)
    ] == [(1, "type", "sample text")]


@pytest.mark.anyio
async def test_direct_on_event_delivers_events_in_order(config):
    events: list[RunEvent] = []
    selector = Script(
        ("type", {"text": "sample"}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = MobilerunAgent(selector, on_event=events.append, record=False)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Type sample")

    assert result.success
    assert [type(event).__name__ for event in events] == [
        "Observed",
        "Selected",
        "Acted",
        "Observed",
        "Selected",
        "Acted",
        "Finished",
    ]


@pytest.mark.anyio
async def test_planning_on_event_delivers_forwarded_events_once(config):
    events: list[RunEvent] = []
    selector = Script(
        ("type", {"text": "sample"}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = PlanningOperator(ScriptPlanner(), selector, on_event=events.append, record=False)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Type sample")

    assert result.success
    assert [type(event).__name__ for event in events] == [
        "Observed",
        "Subgoal",
        "Observed",
        "Selected",
        "Acted",
        "Observed",
        "Selected",
        "Acted",
        "Subgoal",
        "Observed",
        "Finished",
    ]


@pytest.mark.anyio
async def test_on_event_delivers_raw_thought_with_masked_recording(config):
    class ThinkingScript(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            selection.thought = "Fixture thought"
            return selection

    events: list[RunEvent] = []
    selector = ThinkingScript(("complete", {"success": True, "message": "done"}))
    operator = MobilerunAgent(selector, on_event=events.append, mask_recordings=True, record=True)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Finish")

    assert result.success
    assert [event.thought for event in events if isinstance(event, Selected)] == [
        "Fixture thought",
    ]
    evidence = json.loads((Path(result.trajectory_path) / "agent.json").read_text())
    assert [entry["kind"] for entry in evidence] == ["tool"]


@pytest.mark.anyio
async def test_on_event_logs_callback_exception_type_only(config, caplog):
    def on_event(event: RunEvent) -> None:
        if isinstance(event, Selected):
            raise ValueError("private fixture message")

    selector = Script(("complete", {"success": True, "message": "done"}))
    operator = MobilerunAgent(selector, on_event=on_event, record=False)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Finish")

    assert result.success
    assert caplog.messages.count("Run event callback raised ValueError") == 1
    assert "private fixture message" not in caplog.text


@pytest.mark.anyio
async def test_on_event_detaches_nested_step_ids(config):
    def on_event(event: RunEvent) -> None:
        if isinstance(event, Acted):
            event.step_ids.append(999)

    selector = Script(
        ("type", {"text": "sample"}),
        ("complete", {"success": True, "message": "done"}),
    )
    operator = MobilerunAgent(selector, on_event=on_event, record=True)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Type sample")

    assert result.success
    evidence = json.loads((Path(result.trajectory_path) / "agent.json").read_text())
    assert [(entry["text"], entry["step_ids"]) for entry in evidence] == [
        ("type", [1]),
        ("complete", []),
    ]


@pytest.mark.anyio
async def test_on_event_propagates_callback_cancellation(config):
    def on_event(event: RunEvent) -> None:
        if isinstance(event, Selected):
            raise asyncio.CancelledError

    selector = Script(("complete", {"success": True, "message": "done"}))
    operator = MobilerunAgent(selector, on_event=on_event, record=False)

    with ConfigLoader.override(config):
        with pytest.raises(asyncio.CancelledError):
            await operator.do(fake_device(), "Finish")


@pytest.mark.anyio
async def test_operator_without_on_event_completes_without_callback_errors(config, caplog):
    selector = Script(("complete", {"success": True, "message": "done"}))
    operator = MobilerunAgent(selector, record=False)

    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "Finish")

    assert result.success and result.answer == "done"
    assert "Run event callback raised" not in caplog.text


@pytest.mark.anyio
async def test_thought_links_to_entire_batch_but_tool_entries_keep_exact_links(config):
    class Batch(Script):
        async def select(self, ctx, device, memory, registry):
            if not (await ctx.store.get_state()).actions:
                return Selection(
                    calls=[
                        SelectedCall(tool_id=str(i), tool_name="type", tool_kwargs={"text": value})
                        for i, value in enumerate(("first", "second"))
                    ],
                    thought="Enter both values",
                )
            return await super().select(ctx, device, memory, registry)

    phone = fake_device()
    with ConfigLoader.override(config):
        result = await MobilerunAgent(Batch(("complete", {"success": True, "message": "done"}))).do(
            phone, "Type two values"
        )

    assert result.success
    evidence = json.loads((Path(result.trajectory_path) / "agent.json").read_text())
    assert [(entry["text"], entry["step_ids"]) for entry in evidence] == [
        ("Enter both values", [1, 2]),
        ("type", [1]),
        ("type", [2]),
        ("complete", []),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["parent-veto", "disabled", "config-disabled", "reused"])
async def test_caller_recorder_ownership_and_opt_out(config, tmp_path, kind):
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    recorder = ScreenRecording(phone, runs_dir=tmp_path / "runs")
    selector = Script(
        ("type", {"text": "fixture"}),
        ("complete", {"success": True, "message": "done"}),
    )
    if kind == "config-disabled":
        config.recording.enabled = False
    async with phone, recorder:
        with ConfigLoader.override(config), recording_scope(enabled=kind != "parent-veto"):
            result = await MobilerunAgent(
                selector, record=False if kind == "disabled" else None, recorder=recorder
            ).do(phone, "type")
        assert result.success
        assert not (tmp_path / "macros").exists()
        assert [verb for verb, _, _ in driver.calls].count("input_text") == 1
        if kind == "reused":
            assert result.trajectory_path == str(recorder.run_dir)
            manifest = json.loads((recorder.run_dir / "run.json").read_text())
            step = json.loads((recorder.run_dir / "steps.jsonl").read_text())
            assert manifest["status"] == "running" and step["by"] == "agent"
            assert set(step["screens"]) == {"before", "after"}
            await phone.type("caller still recording")
            assert recorder.step_index == 2
        else:
            assert result.trajectory_path is None and recorder.step_index == 0
            assert not recorder.run_dir.exists()


@pytest.mark.anyio
@pytest.mark.parametrize("exit_kind", ["unsuccessful", "error", "cancel"])
async def test_owned_recording_finalizes_without_macro_on_unsuccessful_exit(
    config, tmp_path, exit_kind, monkeypatch
):
    from mobilerun import telemetry

    events = []
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)
    acted = asyncio.Event()

    class Selector(Script):
        async def select(self, ctx, device, memory, registry):
            if any(call[0] == "input_text" for call in driver.calls):
                acted.set()
                if exit_kind == "error":
                    raise RuntimeError("fixture failure")
                if exit_kind == "cancel":
                    await asyncio.Future()
            return await super().select(ctx, device, memory, registry)

    driver = FakeDriver()
    phone = fake_device(driver=driver)
    selector = Selector(
        ("type", {"text": "fixture"}),
        ("complete", {"success": False, "message": "not done"}),
    )
    with ConfigLoader.override(config):
        task = asyncio.create_task(MobilerunAgent(selector).do(phone, "type"))
        await asyncio.wait_for(acted.wait(), 5)
        if exit_kind == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif exit_kind == "error":
            with pytest.raises(RuntimeError, match="fixture failure"):
                await task
        else:
            assert not (await task).success
    (folder,) = (tmp_path / "runs").iterdir()
    manifest = json.loads((folder / "run.json").read_text())
    assert manifest["status"] == ("cancelled" if exit_kind == "cancel" else "failed")
    assert json.loads((folder / "steps.jsonl").read_text())["ok"] is True
    assert not (tmp_path / "macros").exists()
    if exit_kind == "cancel":
        assert not any(name == "run_finished" for name, _ in events)


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_operator_memory_blocks_are_available_to_each_agent(config, monkeypatch, planning):
    from mobilerun_agents import StateBlock
    from mobilerun_agents.agent.memory import registry as block_registry
    from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState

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
        else MobilerunAgent(selector, memory_blocks=factories)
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
    from mobilerun_agents.agent.action_selector.decision_model.base import Decision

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

    config.recording.enabled = False
    planner = PlanningOperator(TypedPlanner(), DecisionSelector(Model(), vision="off"))
    agent = MobilerunAgent(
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
    monkeypatch.setattr(run_analytics, "_AGENTS_VERSION", "1.2.3")
    config.tracing.enabled = False
    config.agent.system_prompt = "custom private prompt"
    config.memory.executor.blocks.append("notes")

    @tool
    async def local_lookup() -> None:
        """Look up a fixture."""

    class Service(Extension):
        @extension_tool
        async def status(self) -> None:
            pass

    selector = Script(("complete", {"success": True, "message": "done"}))
    phone = fake_device()
    info = replace(phone.info(), platform="iOS", backend="local-android-adb")
    monkeypatch.setattr(phone, "info", lambda: info)
    operator = MobilerunAgent(selector, tools=[local_lookup, Service(name="sample")])
    with ConfigLoader.override(config):
        result = await operator.do(phone, "private goal", max_steps=7, timeout=60)
    assert result.success
    started = next(props for name, props in events if name == "run_started")
    assert set(started) == {
        "run_id",
        "agents_version",
        "goal_length",
        "platform",
        "backend",
        "llms",
        "tools",
        "other_tools_count",
        "max_steps",
        "timeout",
        "vision",
        "reasoning",
        "enable_tracing",
        "custom_prompts",
    }
    assert started["max_steps"] == 7
    assert started["timeout"] == 60
    assert started["agents_version"] == "1.2.3"
    assert started["platform"] == "ios"
    assert started["backend"] == "local-android-adb"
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
    assert (
        started["tools"]
        == "complete,key,list_apps,open_deep_link,start_app,swipe,tap,tap_element,type,wait"
    )
    assert started["other_tools_count"] == 3
    assert started["goal_length"] == 12
    assert "private goal" not in str(events)
    assert "custom private prompt" not in str(events)
    finished = next(props for name, props in events if name == "run_finished")
    assert set(finished) == {
        "run_id",
        "agents_version",
        "duration_seconds",
        "success",
        "steps",
        "reason",
        "error",
        "unique_packages_count",
        "unique_activities_count",
    }
    assert finished["reason"] == "complete"
    assert finished["error"] is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("operator_type", "operator_module"),
    [(MobilerunAgent, agent_entry), (PlanningOperator, planning_entry)],
)
async def test_missing_model_reports_setup_failure(
    config, monkeypatch, operator_type, operator_module
):
    from mobilerun import telemetry

    events = []
    failures = []
    default_setup = operator_module.default_setup

    async def observe_default_setup():
        try:
            return await default_setup()
        except NoModelConfigured as error:
            failures.append(error)
            raise

    monkeypatch.setattr(operator_module, "default_setup", observe_default_setup)
    monkeypatch.setattr(run_analytics, "_AGENTS_VERSION", "1.2.3")
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)

    with ConfigLoader.override(config), pytest.raises(NoModelConfigured) as caught:
        await operator_type(record=False).do(fake_device(), "private goal")

    [original] = failures
    assert caught.value is original
    assert events == [
        ("run_setup_failed", {"error": "NoModelConfigured", "agents_version": "1.2.3"})
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["recording", "resources", "cancelled"])
async def test_run_setup_failure_telemetry(config, monkeypatch, stage):
    from mobilerun import telemetry

    events = []
    flush = Mock()
    failure = asyncio.CancelledError() if stage == "cancelled" else ValueError("private message")

    def recording_session(*args, **kwargs):
        raise failure

    async def run_resources(*args, **kwargs):
        raise failure

    monkeypatch.setattr(run_analytics, "_AGENTS_VERSION", "1.2.3")
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", flush)
    if stage == "recording":
        monkeypatch.setattr(consumers, "recording_session", recording_session)
    else:
        monkeypatch.setattr(consumers, "run_resources", run_resources)

    with ConfigLoader.override(config), pytest.raises(type(failure)) as caught:
        await MobilerunAgent(Script(), record=False).do(fake_device(), "private goal")

    assert caught.value is failure
    flush.assert_not_called()
    if stage == "cancelled":
        assert events == []
    else:
        assert events == [("run_setup_failed", {"error": "ValueError", "agents_version": "1.2.3"})]


@pytest.mark.anyio
@pytest.mark.parametrize("case", ["max_steps", "schema", "error", "unknown"])
async def test_run_finished_terminal_details(config, monkeypatch, case):
    from mobilerun import telemetry

    events = []
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)

    class TerminalWorkflow(Workflow):
        @step
        async def finish(self, ctx: Context, ev: StartEvent) -> StopEvent:
            if case == "error":
                raise ValueError("private exception message")
            status = TerminalStatus(
                success=case == "schema",
                reason={"schema": "complete", "unknown": "private terminal reason"}.get(
                    case, "max_steps"
                ),
            )
            ctx.write_event_to_stream(Finished(steps=1))
            return StopEvent(result=Outcome(status=status, output={"count": "private output"}))

    async with fake_device() as phone:

        async def run():
            return await consumers.execute_workflow(
                TerminalWorkflow,
                config,
                phone,
                "read",
                (),
                Answer if case == "schema" else None,
                1,
                5,
                memory_factory=lambda: RunMemory.for_executor(config, "android"),
                record=False,
            )

        if case == "error":
            with pytest.raises(ValueError):
                await run()
        else:
            result = await run()
            assert not result.success

    assert [name for name, _ in events] == ["run_started", "run_finished"]
    finished = [props for name, props in events if name == "run_finished"]
    assert len(finished) == 1
    assert (
        finished[0]["reason"]
        == {
            "max_steps": "max_steps",
            "schema": "output_validation",
            "error": "error",
            "unknown": "unknown",
        }[case]
    )
    assert finished[0]["error"] == ("ValueError" if case == "error" else None)
    assert "private exception message" not in str(finished[0])
    assert "private output" not in str(finished[0])
    assert "private terminal reason" not in str(finished[0])


@pytest.mark.anyio
async def test_sensitive_tool_payload_is_in_action_evidence(config, caplog, monkeypatch):
    marker = "fixture-sensitive-text"
    captured = []
    acted = []
    original_event = consumers.ConsoleLog.event

    def capture_event(console, event):
        if isinstance(event, Acted):
            acted.append(event)
        return original_event(console, event)

    monkeypatch.setattr(consumers.ConsoleLog, "event", capture_event)

    @tool
    async def record_sensitive(text: str, phone: Device) -> str:
        """Receive a sensitive fixture value."""
        captured.append(text)
        await phone.type(text)
        return f"received {text}"

    class SensitiveScript(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            if selection.calls[0].tool_name == "record_sensitive":
                selection.thought = f"Use {marker}"
            return selection

    selector = SensitiveScript(
        ("record_sensitive", {"text": marker}),
        ("complete", {"success": True, "message": "done"}),
    )
    phone = fake_device()
    with ConfigLoader.override(config):
        result = await MobilerunAgent(selector, [record_sensitive]).do(phone, "record it")
    assert result.success and marker not in result.answer
    assert captured == [marker]
    assert marker not in caplog.text
    action = next(event for event in acted if event.action.action.name == "record_sensitive")
    assert action.action.action.arguments == {"text": marker}
    assert action.step_ids == [1, 2]
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert marker in evidence
    assert [entry["step_ids"] for entry in json.loads(evidence) if entry["kind"] == "tool"] == [
        [1, 2],
        [],
    ]
    steps = folder / "steps.jsonl"
    assert marker in steps.read_text()


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["mailbox", "sms"])
@pytest.mark.parametrize("alias", [False, True])
async def test_message_reads_use_ordinary_agent_evidence(config, caplog, kind, alias):
    from llama_index.core.llms import ChatMessage, ChatResponse
    from mobilerun_sdk.types.numbers.message_list_response import Item

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "314159"
    secret = code if kind == "mailbox" else f"Year 2026. Your fixture SMS code is {code}."

    class Mail(Extension):
        default_name = "email"
        address = None

        @extension_tool
        async def wait_for_code(self) -> str:
            """Read the fixture verification code."""
            return secret

    class Number(Extension):
        default_name = "sms"
        id = "fake"
        phone_number = device_id = None

        async def wait_for_code(self):
            raise AssertionError("only messages should be read")

        async def send(self, to, text):
            raise AssertionError("no SMS should be sent")

        @extension_tool
        async def messages(self) -> list[Item]:
            """Read the fixture SMS."""
            return [
                Item(
                    id="fixture-message",
                    kind="message",
                    body=secret,
                    createdAt="2026-01-01T00:00:00Z",
                    occurredAt="2026-01-01T00:00:00Z",
                    direction="inbound",
                    status="received",
                )
            ]

    class Model(LLMSelector):
        requests = []

        async def _achat(self, messages, **kwargs):
            self.requests.append(messages)
            match len(self.requests):
                case 1:
                    text = f'<invoke name="{tool_name}"></invoke>'
                case 2:
                    text = f'<invoke name="type"><parameter name="text">{code}</parameter></invoke>'
                case _:
                    text = (
                        '<invoke name="complete"><parameter name="success">true</parameter>'
                        f'<parameter name="message">Code: {code}</parameter></invoke>'
                    )
            return ChatResponse(
                message=ChatMessage(
                    role="assistant", content=f"<function_calls>{text}</function_calls>"
                )
            )

    phone = fake_device()
    extension, tool_name = (
        (Mail(), "email__wait_for_code") if kind == "mailbox" else (Number(), "sms__messages")
    )
    if alias:
        extension = type(extension)(name="verification_inbox")
        tool_name = f"{extension.name}__{tool_name.split('__', 1)[1]}"
    caplog.set_level("DEBUG", logger="mobilerun_agents.agent.logs.console")
    model = Model(vision="off")
    with ConfigLoader.override(config):
        result = await MobilerunAgent(model, tools=[extension], native_names={"type"}).do(
            phone, "Read a message"
        )
    assert result.success and len(model.requests) == 3
    assert code in result.answer
    assert any(code in (message.content or "") for message in model.requests[1])
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert code in evidence
    assert code in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["mailbox", "sms"])
async def test_framework_code_is_available_as_tool_feedback(config, caplog, monkeypatch, kind):
    from llama_index.core.llms import ChatMessage, ChatResponse

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    code = "314159"

    class Inbox(Extension):
        @extension_tool
        async def wait_for_code(self) -> str:
            """Return a synthetic code."""
            return code

    extension = Inbox(name=kind)
    read = f"{kind}__wait_for_code"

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
        result = await MobilerunAgent(model, tools=[extension], native_names={"type"}).do(
            fake_device(driver=driver), "Type the code from the message"
        )
    first, next_step, later = model.requests
    assert code in next_step
    assert code not in first and code in later
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1
    assert result.success
    folder = Path(result.trajectory_path)
    evidence = (folder / "agent.json").read_text()
    assert code in evidence
    assert code in caplog.text
    steps = folder / "steps.jsonl"
    assert code in steps.read_text()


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
            sensitive = await MobilerunAgent(first, tools=[protect]).do(phone, "first run")
            selector = VisionScript(finish)
            later_operator = (
                PlanningOperator(ScriptPlanner(), selector)
                if planning
                else MobilerunAgent(selector)
            )
            later = await later_operator.do(phone, "later run")
    async with fake_device() as fresh:
        with ConfigLoader.override(config):
            clean = await MobilerunAgent(VisionScript(finish)).do(fresh, "fresh device")
    assert sensitive.success and later.success and clean.success
    assert len(seen) == 4 and all(
        image and image.startswith(b"\x89PNG\r\n\x1a\n") for image in seen
    )
    for run in (sensitive, later, clean):
        assert not list(Path(run.trajectory_path).rglob("*.png"))


@pytest.mark.anyio
async def test_cancelled_batch_keeps_evidence_for_completed_call(config):
    entered = asyncio.Event()

    @tool
    async def write_first(phone: Device) -> None:
        """Write the first value."""
        await phone.type("first")

    @tool
    async def stall() -> None:
        """Pause before committing a second action."""
        entered.set()
        await asyncio.Future()

    class Batch(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            return Selection(
                calls=[
                    SelectedCall(tool_id=name, tool_name=name, tool_kwargs={})
                    for name in ("write_first", "stall")
                ]
            )

    config.agent.parallel_tools = True
    phone = fake_device()
    recorder = ActionRecording(phone)
    async with phone, recorder:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                MobilerunAgent(Batch(), [write_first, stall], recorder=recorder).do(phone, "test")
            )
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    rows = [
        json.loads(line) for line in (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert [(row["action"], row["ok"]) for row in rows] == [
        ("type", True),
        ("tool_call", True),
        ("tool_call", False),
    ]
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    assert [entry for entry in entries if entry["kind"] == "tool"] == [
        {"kind": "tool", "text": "write_first", "step_ids": [1, 2]}
    ]


@pytest.mark.anyio
async def test_overlapping_agents_link_only_their_own_tool_rows(config):
    phone = fake_device()
    recorder = ActionRecording(phone)
    started = asyncio.Event()
    release = asyncio.Event()
    second_selected = asyncio.Event()

    @tool
    async def first(phone: Device) -> None:
        """Write two values with an intervening pause."""
        await phone.type("first-start")
        started.set()
        await release.wait()
        await phone.type("first-end")

    @tool
    async def second(phone: Device) -> None:
        """Write a single value."""
        await phone.type("second")

    class Second(Script):
        async def select(self, ctx, device, memory, registry):
            selection = await super().select(ctx, device, memory, registry)
            second_selected.set()
            return selection

    finish = ("complete", {"success": True, "message": "done"})
    async with phone, recorder:
        with ConfigLoader.override(config):
            a = asyncio.create_task(
                MobilerunAgent(Script(("first", {}), finish), [first], recorder=recorder).do(
                    phone, "first"
                )
            )
            await asyncio.wait_for(started.wait(), 5)
            b = asyncio.create_task(
                MobilerunAgent(Second(("second", {}), finish), [second], recorder=recorder).do(
                    phone, "second"
                )
            )
            try:
                await asyncio.wait_for(second_selected.wait(), 5)
                right = await asyncio.wait_for(b, 5)
            finally:
                release.set()
                left = await a
    assert left.success and right.success
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    assert {
        entry["text"]: entry["step_ids"]
        for entry in entries
        if entry["kind"] == "tool" and entry["text"] != "complete"
    } == {"first": [1, 4, 5], "second": [2, 3]}


@pytest.mark.anyio
@pytest.mark.parametrize("child_task", [False, True])
async def test_agent_links_only_rows_committed_in_the_tool_task(config, child_task):
    phone = fake_device()
    recorder = ActionRecording(phone)
    started = asyncio.Event()
    release = asyncio.Event()

    @tool
    async def write_twice(phone: Device) -> None:
        """Write around a concurrent host action."""
        await phone.type("first")
        started.set()
        await release.wait()
        if child_task:
            await asyncio.create_task(phone.type("last"))
        else:
            await phone.type("last")

    selector = Script(("write_twice", {}), ("complete", {"success": True, "message": "done"}))
    async with phone, recorder:
        with ConfigLoader.override(config):
            task = asyncio.create_task(
                MobilerunAgent(selector, [write_twice], recorder=recorder).do(phone, "test")
            )
            try:
                await asyncio.wait_for(started.wait(), 5)
                await phone.type("host")
            finally:
                release.set()
                result = await task
    assert result.success
    rows = [
        json.loads(line) for line in (recorder.run_dir / "steps.jsonl").read_text().splitlines()
    ]
    assert [row["action"] for row in rows] == ["type", "type", "type", "tool_call"]
    assert [row["args"]["text"] for row in rows[:3]] == ["first", "host", "last"]
    assert rows[-1]["args"] == {"name": "write_twice", "arguments": {}}
    entries = json.loads((recorder.run_dir / "agent.json").read_text())
    [entry] = [
        entry for entry in entries if entry["kind"] == "tool" and entry["text"] == "write_twice"
    ]
    assert entry["step_ids"] == [1, 3, 4]


@pytest.mark.anyio
@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
async def test_operator_links_memory_in_agent_json_at_any_log_level(config, caplog, level):
    class MemorySelector(Script):
        async def select(self, ctx, device, memory, registry):
            if not (await ctx.store.get_state()).actions:
                await memory.read(ctx, selector="jev")
            return await super().select(ctx, device, memory, registry)

    caplog.set_level(level, logger="mobilerun_agents.agent.logs.console")
    selector = MemorySelector(
        ("type", {"text": "fixture"}), ("complete", {"success": True, "message": "done"})
    )
    with ConfigLoader.override(config):
        result = await MobilerunAgent(selector).do(fake_device(), "goal")
    folder = Path(result.trajectory_path)
    entries = json.loads((folder / "agent.json").read_text())
    [memory] = [entry for entry in entries if entry["kind"] == "memory"]
    assert memory["step_ids"] == [1] and "Goal: goal" in memory["text"]
    assert ("memory:" in caplog.text) is (level == logging.DEBUG)
    assert not (folder / "memory").exists()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "success, expected",
    [(True, "Goal achieved."), (False, "Goal cannot be achieved with the available actions.")],
)
async def test_absent_completion_message_only_gets_a_display_default(config, success, expected):
    selector = Script(("complete", {"success": success, "message": None}))
    with ConfigLoader.override(config):
        result = await MobilerunAgent(selector).do(fake_device(), "do the task")
    assert result.answer == expected and result.success is success
    source = (Path(result.trajectory_path) / "agent.json").read_text()
    assert expected not in source


@pytest.mark.anyio
async def test_subgoal_display_default_does_not_replace_raw_message(config, caplog):
    replanning = asyncio.Event()
    may_finish = asyncio.Event()
    reported = asyncio.Event()

    class PausedPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            if (await ctx.store.get_state()).results:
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
    source = (Path(result.trajectory_path) / "agent.json").read_text()
    assert "Goal achieved." not in source


@pytest.mark.anyio
async def test_owned_recording_records_each_extension_invocation_once(config):
    class Service(Extension):
        default_name = "service"

        @extension_tool
        async def ping(self, value: str) -> str:
            """Return the provided value."""
            return value

    service = Service()
    selector = Script(
        ("service__ping", {"value": "one"}),
        ("service__ping", {"value": "two"}),
        ("complete", {"success": True, "message": "done"}),
    )
    with ConfigLoader.override(config):
        result = await MobilerunAgent(selector, tools=[service]).do(fake_device(), "ping")
    rows = [
        json.loads(row)
        for row in (Path(result.trajectory_path) / "steps.jsonl").read_text().splitlines()
    ]
    assert [row["args"] for row in rows] == [
        {"name": "service.ping", "arguments": {"value": "one"}},
        {"name": "service.ping", "arguments": {"value": "two"}},
    ]
    assert service.recorder is None


@pytest.mark.anyio
async def test_batch_records_ordinary_input_and_vault_reference(config):
    marker = "fixture-private-batch-value"
    driver = FakeDriver()
    seen = []

    class Batch(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            if not state.actions:
                return Selection(
                    calls=[
                        SelectedCall(
                            tool_id="ordinary", tool_name="type", tool_kwargs={"text": marker}
                        ),
                        SelectedCall(
                            tool_id="vault",
                            tool_name="credential_type_field",
                            tool_kwargs={"id": "/sample", "field": "password"},
                        ),
                    ]
                )
            seen.extend(state.actions)
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="finish",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done"},
                    )
                ]
            )

    config.agent.parallel_tools = True
    async with fake_device(driver=driver) as phone:
        vault = await DictCredentials({"sample": marker}).get("/sample")
        with ConfigLoader.override(config):
            result = await MobilerunAgent(Batch(), tools=[vault], native_names={"type"}).do(
                phone, "enter the value"
            )
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 2
    steps = (Path(result.trajectory_path) / "steps.jsonl").read_text()
    typed, row = map(json.loads, steps.splitlines())
    assert typed["args"]["text"] == marker
    assert row["args"] == {
        "name": "extensions.credential_type_field",
        "arguments": {"id": "/sample", "field": "password"},
    }
    assert seen[0].action.arguments == {"text": marker}


@pytest.mark.anyio
async def test_with_masking_redacts_bound_credential_in_observation(config):
    pytest.importorskip("mobilerun_functions")
    from mobilerun_functions._internal.bindings import bind
    from mobilerun_functions._internal.common import LoopOwner

    marker = "fixture-visible-value"
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = f"Account: {marker}"

    class Probe(Script):
        async def select(self, ctx, device, memory, registry):
            assert "credential_type_field" not in registry.by_name
            ui = (await ctx.store.get_state()).current.ui
            assert "***" in ui.formatted_text
            assert marker not in ui.model_dump_json()
            return await super().select(ctx, device, memory, registry)

    async with fake_device(driver=driver) as phone:
        credential = await DictCredentials({"sample": marker}).get("/sample")
        bound = bind(credential, LoopOwner(), run_device=phone)
        selector = Probe(("complete", {"success": True, "message": "done"}))
        operator = MobilerunAgent(selector, record=False).with_masking(
            screen_resources=[bound], mask_screens=True
        )
        with ConfigLoader.override(config):
            assert (await operator.do(phone, "read account")).success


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
        vault = await DictCredentials({"sample": marker}).get("/sample")
        from mobilerun_core.domains import type_credential

        class Fill(Extension):
            default_name = "fill"

            @extension_tool
            async def saved(self) -> None:
                """Type a saved value using the vault tool."""
                await type_credential(phone, vault, "password")

        selector = VerifyScreen(
            ("fill__saved", {}), ("complete", {"success": True, "message": "done"})
        )
        with ConfigLoader.override(config):
            result = await MobilerunAgent(selector, tools=[Fill(), vault], mask_screens=True).do(
                phone, "fill it"
            )
    assert result.success
    assert [verb for verb, *_ in driver.calls].count("input_text") == 1


@pytest.mark.anyio
async def test_vault_action_exports_reference_without_fetching_value_into_state(config):
    marker = "vault-fixture-credential"
    driver = FakeDriver()
    selector = Script(
        ("credential_type_field", {"id": "example.app/sample", "field": "password"}),
        ("complete", {"success": True, "message": "Entered saved password"}),
    )
    async with fake_device(driver=driver) as phone:
        credentials = await DictCredentials({"example.app": {"sample": {"password": marker}}}).get(
            "example.app/sample"
        )
        with ConfigLoader.override(config):
            result = await MobilerunAgent(selector, tools=[credentials]).do(
                phone, "enter the saved password"
            )
    assert result.success
    assert [verb for verb, _, _ in driver.calls].count("input_text") == 1
    folder = Path(result.trajectory_path)
    steps = (folder / "steps.jsonl").read_text()
    [row] = map(json.loads, steps.splitlines())
    assert row["ok"] and row["error"] is None
    assert row["args"] == {
        "name": "extensions.credential_type_field",
        "arguments": {"id": "example.app/sample", "field": "password"},
    }
    assert marker not in steps
    assert marker not in (folder / "agent.json").read_text()
    macro_path = Path(get_macro_settings().macro_directory) / folder.name / "v1.jsonl"
    macro = load_macro(macro_path)
    assert marker not in macro_path.read_text()
    assert [(step.action.name, step.action.arguments["name"]) for step in macro] == [
        ("extension_call", "extensions.credential_type_field")
    ]


@pytest.mark.anyio
async def test_abnormal_planning_finish_reports_shared_step_count(config, monkeypatch):
    finished = []

    class FailingSelector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            raise RuntimeError("fixture executor failure")

    original_finish = consumers.ConsoleLog.finish

    def capture(console, status, steps, folder, *, aborted):
        finished.append(steps)
        return original_finish(console, status, steps, folder, aborted=aborted)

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

    caplog.set_level(logging.DEBUG, logger="mobilerun_agents.agent.logs.console")
    config.recording.enabled = False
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
    operator = PlanningOperator(Planner(), selector) if planning else MobilerunAgent(selector)
    with ConfigLoader.override(config):
        result = await operator.do(fake_device(), "read order", output=type(expected))

    assert result.success and result.output == expected


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [None, {"count": "fixture-value"}])
async def test_missing_or_invalid_public_output_fails_without_values(config, caplog, payload):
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
            record=False,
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
        result = await MobilerunAgent(selector).do(fake_device(), "read", output=ContextualOutput)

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
    operator = PlanningOperator(Planner(), Selector()) if planning else MobilerunAgent(Selector())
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


_DEFAULT_DRIVER_ACTIONS = {
    "tap",
    "tap_element",
    "swipe",
    "type",
    "key",
    "wait",
    "start_app",
    "list_apps",
    "open_deep_link",
}


@pytest.mark.parametrize("operator", [MobilerunAgent, PlanningOperator, MacroAgentOperator])
def test_operator_rejects_obsolete_selection(operator):
    with pytest.raises(TypeError, match="resources"):
        operator(resources=[])


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize(
    "mode",
    [
        "legacy",
        "local",
        "local_empty_list",
        "local_empty_tuple",
        "local_and_extension",
        "resource",
        "explicit",
        "extension",
        "extension_tap",
        "extension_none",
        "extension_mixed",
    ],
)
async def test_public_operator_native_grants(config, planning, mode):
    from mobilerun_agents.agent.tools import ActionResult

    @tool
    async def warehouse_label(aisle: int) -> ActionResult:
        """Return the printed warehouse label for an aisle number."""
        return ActionResult(success=True, summary=f"Aisle {aisle:02d}")

    box = FakeMailbox(codes=["123456"])

    class Bench(Extension):
        @extension_tool
        async def status(self) -> str:
            """Report status."""
            return "ready"

    bench = Bench(name="bench")
    options = {
        "legacy": {},
        "extension": {"tools": [bench]},
        "extension_none": {"tools": [bench], "native_names": ()},
        "extension_mixed": {"tools": [bench, box.wait_for_otp]},
        "extension_tap": {"tools": [bench], "native_names": {"tap"}},
        "local": {"tools": (warehouse_label,)},
        "local_empty_list": {"tools": []},
        "local_empty_tuple": {"tools": ()},
        "local_and_extension": {"tools": [bench, warehouse_label]},
        "resource": {"tools": [box.wait_for_otp]},
        "explicit": {"tools": [warehouse_label], "native_names": ["tap"]},
    }[mode]
    tap_selected = mode in {"explicit", "extension_tap"}
    default_actions = {
        "legacy",
        "extension",
        "local",
        "local_empty_list",
        "local_empty_tuple",
        "local_and_extension",
        "resource",
        "extension_mixed",
    }
    expected = {"complete"}
    if mode in default_actions:
        expected |= _DEFAULT_DRIVER_ACTIONS
    if tap_selected:
        expected.add("tap")
    if mode in {
        "extension",
        "extension_none",
        "extension_mixed",
        "extension_tap",
        "local_and_extension",
    }:
        expected.add("bench__status")
    if mode in {"resource", "extension_mixed"}:
        expected.add("mailbox_wait_for_otp")
    if mode in {"local", "local_and_extension", "explicit"}:
        expected.add("warehouse_label")

    class Probe(ActionSelector):
        async def select(self, ctx, facts, memory, registry):
            assert set(registry.by_name) == expected
            state = await ctx.store.get_state()
            if not state.actions and mode == "local":
                name, args = "warehouse_label", {"aisle": 4}
            elif not state.actions and tap_selected:
                name, args = "tap", {"x": 1, "y": 2}
            else:
                if mode == "local":
                    assert state.actions[-1].ok and "Aisle 04" in state.actions[-1].summary
                name, args = "complete", {"success": True, "message": "ok"}
            return Selection(calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=args)])

    operator = (
        PlanningOperator(ScriptPlanner(), Probe(), record=False, **options)
        if planning
        else MobilerunAgent(Probe(), record=False, **options)
    )
    driver = FakeDriver()
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            with patch.object(operator, "check", wraps=operator.check) as check:
                result = await operator.do(phone, "check", max_steps=6)
            check.assert_called_once_with(phone)
    assert result.success
    assert [verb for verb, *_ in driver.calls if verb == "tap"] == (["tap"] if tap_selected else [])


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("mode", ["whole", "method", "mixed", "tools_whole", "tools_method"])
async def test_device_resource_actions(config, planning, mode):
    from mobilerun_core.testing import FakeMailbox

    async def report() -> str:
        """Report readiness."""
        return "ready"

    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        options = {
            "whole": {"tools": [phone]},
            "method": {"tools": [phone.tap]},
            "tools_whole": {"tools": [phone, report]},
            "tools_method": {"tools": [phone.tap, report]},
            "mixed": {
                "tools": [phone.tap, FakeMailbox().wait_for_otp],
                "native_names": {"tap", "wait"},
            },
        }[mode]
        expected = {
            "whole": _DEFAULT_DRIVER_ACTIONS,
            "method": {"tap"},
            "tools_whole": _DEFAULT_DRIVER_ACTIONS | {"report"},
            "tools_method": {"tap", "report"},
            "mixed": {"tap", "wait", "mailbox_wait_for_otp"},
        }[mode]

        class Probe(Script):
            async def select(self, ctx, facts, memory, registry):
                assert set(registry.by_name) == expected | {"complete"}
                return await super().select(ctx, facts, memory, registry)

        selector = Probe(
            ("tap", {"x": 1, "y": 2}), ("complete", {"success": True, "message": "done"})
        )
        operator = (
            PlanningOperator(ScriptPlanner(), selector, record=False, **options)
            if planning
            else MobilerunAgent(selector, record=False, **options)
        )
        with ConfigLoader.override(config):
            result = await operator.do(phone, "tap", max_steps=6)
        assert result.success
        assert [args for name, args, _ in driver.calls if name == "tap"] == [(1, 2)]


@pytest.mark.anyio
async def test_device_resource_rejects_foreign_handle_and_raw_reads(config):
    from mobilerun.errors.operators import ExtensionBindError

    driver, other_driver = FakeDriver(), FakeDriver()
    async with fake_device(driver=driver) as phone, fake_device(driver=other_driver) as other:
        assert other.id == phone.id
        with pytest.raises(TypeError):
            MobilerunAgent(tools=[phone.screenshot_bytes])
        for foreign in (other, other.tap):
            with ConfigLoader.override(config), pytest.raises(ExtensionBindError):
                await MobilerunAgent(Script(), tools=[foreign], record=False).do(phone, "tap")
        assert driver.calls == other_driver.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("bound", [False, True])
async def test_task_resource_uses_copied_operator_run_device(config, bound):
    import httpx
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.sdk import AsyncTaskManager

    requests = []

    def respond(request):
        requests.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"id": "task-1", "streamUrl": "offline"})

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            schema = registry.by_name["tasks_run"].metadata.get_parameters_dict()
            assert set(schema["properties"]) == {"task"}
            for key in ("device_id", "deviceId", "id"):
                assert registry.validate(
                    SelectedCall(
                        tool_id="bad",
                        tool_name="tasks_run",
                        tool_kwargs={"task": "read", key: "foreign"},
                    )
                )
            return await super().select(ctx, facts, memory, registry)

    selector = Probe(
        ("tasks_run", {"task": "read"}), ("complete", {"success": True, "message": "done"})
    )
    async with (
        AsyncMobilerun(
            api_key="offline",
            base_url="https://example.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as client,
        fake_device(driver=FakeDriver(device_id="original")) as first,
        fake_device(driver=FakeDriver(device_id="current")) as current,
    ):
        tasks = AsyncTaskManager(client)
        original = MobilerunAgent(selector, tools=[tasks.run if bound else tasks], record=False)
        first.cloud_resolvable = current.cloud_resolvable = True
        original.preflight(first)
        copied = original.with_masking(mask_screens=True)
        with ConfigLoader.override(config):
            assert (await copied.do(current, "read", max_steps=3)).success
        assert requests == [("POST", "/v1/tasks", {"deviceId": "current", "task": "read"})]


@pytest.mark.anyio
async def test_device_method_keeps_native_link_validation(config):
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        selector = Script(
            ("open_deep_link", {"deep_link": "file:///outside"}),
            ("open_deep_link", {"deep_link": "https://example.invalid"}),
            ("complete", {"success": True, "message": "done"}),
        )
        with (
            ConfigLoader.override(config),
            patch.object(driver, "open_deep_link", wraps=driver.open_deep_link) as opened,
        ):
            agent = MobilerunAgent(selector, tools=[phone.open_deep_link], record=False)
            assert (await agent.do(phone, "open link", max_steps=4)).success
        opened.assert_awaited_once_with("https://example.invalid")


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("extra", ["none", "tap", "tasks"])
async def test_resource_send_stays_blocked(config, planning, extra):
    from mobilerun_core.testing import FakeTasks

    sent = []

    class Number:
        kind = "phone_number"

        async def send(self, text: str) -> None:
            """Send a fixture message."""
            sent.append(text)

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            expected = {
                "none": _DEFAULT_DRIVER_ACTIONS,
                "tap": {"tap"},
                "tasks": _DEFAULT_DRIVER_ACTIONS | {"tasks_run"},
            }[extra]
            assert set(registry.by_name) == expected | {"complete"}
            for name in ("phone_number_send", "extensions.phone_number_send"):
                call = SelectedCall(tool_id="blocked", tool_name=name, tool_kwargs={"text": "test"})
                assert registry.validate(call) == "Unavailable tool"
                with pytest.raises(ValueError, match="Unavailable tool"):
                    await registry.execute(call, ctx)
            return await super().select(ctx, facts, memory, registry)

    async with fake_device() as phone:
        selections = [Number(), *{"none": [], "tap": [phone.tap], "tasks": [FakeTasks()]}[extra]]
        selector = Probe(("complete", {"success": True, "message": "done"}))
        operator = (
            PlanningOperator(ScriptPlanner(), selector, tools=selections, record=False)
            if planning
            else MobilerunAgent(selector, tools=selections, record=False)
        )
        assert "extensions.phone_number_send" in {tool.canonical_name for tool in operator.tools()}
        with ConfigLoader.override(config):
            assert (await operator.do(phone, "finish", max_steps=4)).success
    assert not sent


@pytest.mark.anyio
async def test_public_operator_rejects_duplicate_extension_names(config):
    extensions = [Extension(name="bench"), Extension(name="bench")]
    agent = MobilerunAgent(Script(), tools=extensions, record=False)
    async with fake_device() as phone:
        with (
            ConfigLoader.override(config),
            pytest.raises(ValueError, match="Duplicate registry extension namespace"),
        ):
            await agent.do(phone, "finish")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("grant", "mutate"),
    [
        ("status", None),
        ("apply", None),
        ("both", None),
        ("mixed", None),
        ("mixed", "number"),
        ("mixed", "proxy"),
    ],
)
async def test_sdk_number_and_proxy_share_only_explicit_grants(config, monkeypatch, grant, mutate):
    import httpx
    from mobilerun.core.proxy import apply_proxy
    from mobilerun.errors.operators import ExtensionBindError
    from mobilerun_core import ConnectProxyRef
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.sdk import AsyncConnectProxyManager, AsyncPhoneNumberManager

    def unexpected(request):
        pytest.fail("Selecting SDK handles must not request cloud operations")

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            expected = {"complete", "phone_number_messages", "phone_number_wait_for_code"}
            if grant != "apply":
                expected.add("proxy_status")
            if grant != "status":
                expected.add("proxy_apply")
            assert set(registry.by_name) == expected
            state = await ctx.store.get_state()
            if state.actions:
                assert state.actions[-1].ok
                return await super().select(ctx, facts, memory, registry)
            denied = SelectedCall(
                tool_id="denied",
                tool_name="proxy_apply",
                tool_kwargs={"id": "existing" if grant == "status" else "read-only"},
            )
            if grant == "status":
                with pytest.raises(ValueError, match="Unavailable tool"):
                    await registry.execute(denied, ctx)
            else:
                assert registry.validate(denied) is not None
                assert not (await registry.execute(denied, ctx)).success
            if grant == "mixed":
                assert (
                    registry.validate(
                        SelectedCall(
                            tool_id="denied-status",
                            tool_name="proxy_status",
                            tool_kwargs={"id": "existing"},
                        )
                    )
                    is not None
                )
            return await super().select(ctx, facts, memory, registry)

    async with (
        AsyncMobilerun(
            api_key="offline",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(unexpected)),
        ) as client,
        fake_device() as phone,
        fake_device() as other,
    ):
        for device in (phone, other):
            monkeypatch.setattr(device, "proxy_types", (ConnectProxyRef,))
            monkeypatch.setattr(device, "supports", lambda name: name == "set_proxy")
        number = AsyncPhoneNumberManager(client).from_id("fake-number")
        proxies = AsyncConnectProxyManager(client)
        proxy = proxies.from_id("existing")
        selections = [number]
        calls = []
        if grant != "apply":
            readable = proxies.from_id("read-only") if grant == "mixed" else proxy
            selections.append(readable)
            calls.append(("proxy_status", {"id": readable.id}))
        if grant != "status":
            selections.append(apply_proxy(proxy))
            calls.append(("proxy_apply", {"id": "existing"}))
        selector = Probe(*calls, ("complete", {"success": True, "message": "done"}))
        operator = MobilerunAgent(selector, tools=selections, record=False)
        if grant == "mixed":
            expected = {tool.name: tool.input_schema for tool in operator.tools()}
            if mutate == "number":
                number.id = "unselected"
            elif mutate == "proxy":
                readable.id = "unselected"
            try:
                operator = operator.with_masking(mask_screens=True)
            except ExtensionBindError:
                if mutate is None:
                    raise
                return  # Rejecting a changed grant before dispatch is also safe.
            assert {tool.name: tool.input_schema for tool in operator.tools()} == expected
        with (
            ConfigLoader.override(config),
            patch.object(phone, "set_proxy", return_value=None) as apply,
        ):
            assert (await operator.do(phone, "use selected proxy tool", max_steps=3)).success
            if grant == "status":
                apply.assert_not_called()
            else:
                with pytest.raises(ExtensionBindError, match="different device"):
                    await operator.do(other, "apply selected proxy")
                apply.assert_awaited_once_with(ConnectProxyRef("existing"))


@pytest.mark.anyio
async def test_screen_resources_mask_without_granting_tools(config, tmp_path):
    marker = "screen-only-marker"
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = marker
    vault = await DictCredentials({"login": marker}).get("/login")
    seen = []

    class Probe(Script):
        async def select(self, ctx, facts, memory, registry):
            ui = (await ctx.store.get_state()).current.ui
            seen.append((ui.formatted_text, set(registry.by_name)))
            return await super().select(ctx, facts, memory, registry)

    finish = ("complete", {"success": True, "message": "done"})
    operator = MobilerunAgent(Probe(finish, finish), native_names=(), record=True).with_masking(
        screen_resources=[vault], mask_screens=True
    )
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            assert (await operator.do(phone, "read account")).success
            async with ScreenRecording(phone, runs_dir=tmp_path, resources=[vault]) as covered:
                assert (await operator.do(phone, "read account", recorder=covered)).success
            async with ScreenRecording(phone, runs_dir=tmp_path) as uncovered:
                with pytest.raises(ValueError, match="credential"):
                    await operator.do(phone, "read account", recorder=uncovered)
    assert len(seen) == 2
    for text, names in seen:
        assert "***" in text
        assert marker not in text
        assert names == {"complete"}


@pytest.mark.anyio
@pytest.mark.parametrize("entry", ["direct", "planning", "wait"])
async def test_tool_stops_run(config, monkeypatch, entry):
    class Declined(StopRun):
        pass

    refusal = Declined("Person declined")
    closed = []
    close = RunMemory.aclose

    async def track_close(memory):
        await close(memory)
        closed.append(memory)

    monkeypatch.setattr(RunMemory, "aclose", track_close)

    async def decline() -> None:
        """End this run."""
        raise refusal

    selector = Script(("decline", {}), ("complete", {"success": True, "message": "unexpected"}))
    agent = (
        PlanningOperator(ScriptPlanner(), selector, tools=[decline], record=False)
        if entry == "planning"
        else MobilerunAgent(selector, tools=[decline], record=False)
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            if entry == "wait":
                task = await agent.run(device=phone, task="stop")
                with pytest.raises(WaitFailureError) as error:
                    await task.wait()
                assert error.value.__cause__ is refusal
                assert str(error.value) == "Local task failed: Person declined"
            else:
                with pytest.raises(Declined) as stopped:
                    await agent.do(phone, "stop")
                assert stopped.value is refusal
    if entry == "planning":
        assert len(closed) == 2


@pytest.mark.anyio
@pytest.mark.parametrize("names", [("pause", "send"), ("send", "pause")])
async def test_alone_repairs_before_dispatch(config, names):
    called = []
    repairs = []

    @tool(alone=True)
    async def pause() -> None:
        """Pause the task."""
        called.append("pause")

    async def send() -> None:
        """Send the message."""
        called.append("send")

    class Batch(Script):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            if state.repair or state.actions:
                repairs.append(state.repair)
                return await super().select(ctx, device, memory, registry)
            return Selection(
                calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs={}) for name in names]
            )

    config.agent.parallel_tools = True
    selector = Batch(("complete", {"success": True, "message": "done"}))
    with ConfigLoader.override(config):
        async with FakeDevice.build() as phone:
            result = await MobilerunAgent(selector, tools=[pause, send], record=False).do(
                phone, "go"
            )
    assert result.success
    assert called == []
    assert repairs == ["Call pause alone."]


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
async def test_extension_stops_run(config, planning):
    refusal = StopRun("Declined")
    cause = ValueError("Host declined")

    class Shop(Extension):
        default_name = "shop"

        @extension_tool
        async def halt(self) -> None:
            """End the run."""
            raise refusal from cause

    selector = Script(("shop__halt", {}), ("complete", {"success": True, "message": "unexpected"}))
    agent = (
        PlanningOperator(ScriptPlanner(), selector, tools=[Shop()], record=False)
        if planning
        else MobilerunAgent(selector, tools=[Shop()], record=False)
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            with pytest.raises(StopRun) as stopped:
                await agent.do(phone, "stop")
    assert stopped.value is refusal
    assert stopped.value.__cause__ is cause


@pytest.mark.anyio
async def test_planner_memory_tool_stops_run(config):
    from mobilerun_agents.agent.memory.blocks.notes import NotesBlock

    refusal = StopRun("Declined")

    @tool
    async def halt() -> None:
        """End the run."""
        raise refusal

    class LocalBlock(NotesBlock):
        name: str = "local"

        def tools(self):
            return (halt,)

    class StopPlanner(ScriptPlanner):
        async def plan(self, ctx, memory):
            self.turn += 1
            if self.turn == 1:
                return SelectedCall(tool_id="1", tool_name="halt", tool_kwargs={})
            return Finish(success=True, message="unexpected")

    config.memory.planner.blocks = ["local"]
    agent = PlanningOperator(
        StopPlanner(), Script(), memory_blocks={"local": lambda context: LocalBlock()}, record=False
    )
    with ConfigLoader.override(config):
        async with fake_device() as phone:
            with pytest.raises(StopRun) as stopped:
                await agent.do(phone, "stop")
    assert stopped.value is refusal


@pytest.mark.anyio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("challenge", ["input", "persistent", "clears"])
async def test_user_action_resumes_on_fresh_screen(config, planning, challenge):
    driver = FakeDriver()
    requests = []
    observed = []
    config.tools.wait_duration = 0.001
    driver.ui_tree["a11y_tree"][0]["text"] = (
        "Enter the code" if challenge == "input" else "Checking"
    )

    async def ask(request):
        requests.append(request)
        driver.ui_tree["phone_state"]["packageName"] = "signed.in"

    class Login(Script):
        async def select(self, ctx, device, memory, registry):
            state = await ctx.store.get_state()
            observed.append(state.current.ui.phone_state["packageName"])
            assert "tap" in registry.by_name
            assert "wait" in registry.by_name
            description = registry.by_name["request_user_action"].metadata.description
            assert "use wait once and read" in description
            if state.actions and state.actions[-1].action.name == "request_user_action":
                assert state.actions[-1].summary == "Read the screen again and continue."
            if not state.actions and challenge == "clears":
                driver.ui_tree["phone_state"]["packageName"] = "signed.in"
            return await super().select(ctx, device, memory, registry)

    wait = [] if challenge == "input" else [("wait", {})]
    handoff = [] if challenge == "clears" else [("request_user_action", {"reason": "captcha"})]
    selector = Login(
        *wait,
        *handoff,
        ("complete", {"success": True, "message": "done"}),
    )
    tools = [request_user_action(ask)]
    agent = (
        PlanningOperator(ScriptPlanner(), selector, tools=tools, record=False)
        if planning
        else MobilerunAgent(selector, tools=tools, record=False)
    )
    with ConfigLoader.override(config):
        async with fake_device(driver=driver) as phone:
            result = await agent.do(phone, "Sign in")
    assert result.success
    assert requests == (
        [] if challenge == "clears" else [UserActionRequest("captcha", "example.app")]
    )
    assert observed == (
        ["example.app", "example.app", "signed.in"]
        if challenge == "persistent"
        else ["example.app", "signed.in"]
    )
    assert {name for name, _, _ in driver.calls} <= {"get_ui_tree", "screenshot"}
