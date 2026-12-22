import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, create_autospec

import click
import pytest
from click.testing import CliRunner
from llama_index.core.llms import MockLLM
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.devices.base import device as device_cli
from mobilerun.cli.utils.connection import device as connection_cli
from mobilerun.clients.local.login_store import LoginStore
from mobilerun_core import ActionHookError, AsyncDevice, DeviceDescriptor
from mobilerun_core.models.results import ExecutionResult

from mobilerun_agents import LocalAgentOperator, PlanningOperator
from mobilerun_agents.agent.action_selector import loader
from mobilerun_agents.agent.action_selector.decision_model.base import DecisionSelector
from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.agent.operators import external
from mobilerun_agents.cli.agent.helpers import local_run as module
from mobilerun_agents.cli.agent.run import run
from mobilerun_agents.storage.config_file import ConfigLoader
from tests.unit.device_fixtures import FakeDriver, fake_device


def test_local_json_does_not_require_cloud_consent(monkeypatch, connection):
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))
    monkeypatch.setattr(
        LocalAgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=True, answer="done", device="memory")),
    )

    result = CliRunner().invoke(run, ["goal", "serial", "--local", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"success": True, "answer": "done", "device": "memory"}


def test_local_yes_reaches_nested_command_context(monkeypatch, connection):
    async def build(*args):
        assert click.get_current_context().params["yes"] is True
        return Mock(planner=None)

    monkeypatch.setattr(module, "build_setup", build)
    monkeypatch.setattr(
        LocalAgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=True, device="memory")),
    )
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--yes"])
    assert result.exit_code == 0, result.exception


def test_backend_picker_can_choose_local_without_cloud_consent(monkeypatch, connection):
    def pick(label, choices):
        assert label == "Agent"
        assert [choice.value for choice in choices] == ["cloud", "local"]
        return "local"

    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "select_prompt", pick)
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))
    monkeypatch.setattr(
        LocalAgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=True, device="memory")),
    )
    result = CliRunner().invoke(run, ["goal", "serial"])
    assert result.exit_code == 0, result.output
    connection.connect.assert_awaited_once()


@pytest.fixture
def connection(monkeypatch):
    driver = FakeDriver()
    run_client = SimpleNamespace(
        driver=driver, devices=SimpleNamespace(list=AsyncMock()), connect=AsyncMock()
    )

    @asynccontextmanager
    async def opened(**_):
        async with AsyncExitStack() as stack:

            async def connect(identifier, **options):
                run_client.device = await stack.enter_async_context(fake_device(driver=driver))
                return run_client.device

            run_client.connect.side_effect = connect
            yield run_client

    monkeypatch.setattr(device_cli, "open_client", opened)
    return run_client


def test_keyboard_interrupt_exits_with_130_without_traceback(monkeypatch, connection):
    monkeypatch.setattr(module, "build_setup", AsyncMock(side_effect=KeyboardInterrupt))
    result = CliRunner().invoke(run, ["--local", "do something", "serial"])
    assert result.exit_code == 130
    assert "Traceback" not in result.output


def test_failed_operator_result_exits_one(monkeypatch, connection):
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))

    monkeypatch.setattr(
        LocalAgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=False, answer="failed", device="memory")),
    )
    result = CliRunner().invoke(run, ["--local", "goal", "serial"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)


@pytest.mark.parametrize("valid", [True, False])
def test_installed_operator_result_is_checked(monkeypatch, connection, valid):
    plugin = create_autospec(external.Operator, instance=True)
    plugin.do = AsyncMock(
        return_value=ExecutionResult(success=True, device="memory") if valid else Mock(success=True)
    )
    factory = Mock(return_value=plugin)
    loader = Mock(return_value=factory)
    monkeypatch.setattr(external, "load_operator", loader)
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--operator", "custom"])
    assert result.exit_code == (0 if valid else 1), result.output
    if not valid:
        assert "invalid result" in result.output
    loader.assert_called_once_with("custom")
    factory.assert_called_once_with(resources=(), registry=None)
    plugin.do.assert_awaited_once_with(
        connection.device, "goal", output=None, max_steps=None, timeout=None
    )


def test_local_operator_never_receives_authenticated_run(monkeypatch, connection):
    constructed = []

    class CloudPlugin:
        def __init__(self, run, *, resources, registry):
            constructed.append(run)

    monkeypatch.setattr(external, "load_operator", lambda _: CloudPlugin)
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--operator", "cloud"])
    assert result.exit_code == 1
    assert not constructed
    assert "requires a cloud run" in result.output


@pytest.mark.parametrize("goal", ["", "   "])
def test_blank_local_goal_is_rejected_before_connection(monkeypatch, goal):
    client = Mock(side_effect=AssertionError("opened client"))
    monkeypatch.setattr(device_cli, "open_client", client)
    result = CliRunner().invoke(run, ["--local", goal, "serial"])
    assert result.exit_code != 0
    client.assert_not_called()


def test_missing_local_goal_is_rejected_before_connection(monkeypatch):
    client = Mock(side_effect=AssertionError("opened client"))
    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    monkeypatch.setattr(device_cli, "open_client", client)
    result = CliRunner().invoke(run, ["--local"])
    assert result.exit_code == 2
    assert "GOAL" in result.output
    client.assert_not_called()


@pytest.mark.parametrize("error_type", [TypeError, ValueError])
def test_plugin_constructor_failure_is_reported_without_traceback(
    monkeypatch, connection, error_type
):
    monkeypatch.setattr(
        external,
        "load_operator",
        Mock(return_value=Mock(side_effect=error_type("bad constructor"))),
    )
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--operator", "custom"])
    assert result.exit_code == 1
    assert "custom" in result.output
    assert "could not be constructed" in result.output
    assert "bad constructor" not in result.output
    assert "Traceback" not in result.output


def test_plugin_rejects_config_mask_options(monkeypatch, connection):
    from mobilerun_agents.models.config import MobileConfig

    config = MobileConfig()
    config.agent.mask_screens = True
    monkeypatch.setattr(module, "load_config", lambda _: config)
    loader = Mock()
    monkeypatch.setattr(external, "load_operator", loader)
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--operator", "custom"])
    assert result.exit_code == 2
    assert "--operator cannot be combined" in result.output
    loader.assert_not_called()


@pytest.mark.parametrize("flag,value", [("--setup", "named"), ("--vision", "off")])
def test_plugin_options_conflict_before_loading_config_or_connecting(monkeypatch, flag, value):
    config = Mock(side_effect=AssertionError("loaded agent config"))
    device_config = Mock(side_effect=AssertionError("loaded device config"))
    client = Mock(side_effect=AssertionError("opened client"))
    monkeypatch.setattr(module, "load_config", config)
    monkeypatch.setattr(device_cli.ConfigLoader, "load", device_config)
    monkeypatch.setattr(device_cli, "open_client", client)

    result = CliRunner().invoke(
        run, ["--local", "goal", "serial", flag, value, "--operator", "custom"]
    )

    assert result.exit_code == 2, result.exception
    assert "--operator cannot be combined with --setup, --vision, or --mask" in result.output
    config.assert_not_called()
    device_config.assert_not_called()
    client.assert_not_called()


def test_unknown_setup_reports_error_after_device_connects(connection):
    result = CliRunner().invoke(run, ["--local", "goal", "serial", "--setup", "missing"])
    assert result.exit_code == 1 and "Unknown setup 'missing'" in result.output
    connection.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_run_loads_device_and_agent_config_separately(monkeypatch, connection, tmp_path):
    device_config = tmp_path / "config.yaml"
    device_config.write_text("device: {serial: configured-device}\n")
    agent_config = tmp_path / "agents.yaml"
    agent_config.write_text("agent: {max_steps: 23}\n")

    async def build(*args):
        assert ConfigLoader.load().agent.max_steps == 23
        return Mock(planner=None)

    monkeypatch.delenv("ANDROID_SERIAL", raising=False)
    monkeypatch.setattr(module, "build_setup", build)
    monkeypatch.setattr(
        LocalAgentOperator,
        "do",
        AsyncMock(return_value=ExecutionResult(success=True, device="memory")),
    )

    result = CliRunner().invoke(
        run,
        ["--local", "goal", "--config", str(device_config), "--agent-config", str(agent_config)],
    )

    assert result.exit_code == 0, result.exception
    connection.connect.assert_awaited_once_with(
        "configured-device", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_goal_prompt_runs_before_device_picker(monkeypatch, connection):
    events = []

    def entry(serial):
        device = create_autospec(AsyncDevice, instance=True)
        device.info.return_value = DeviceDescriptor(
            serial, "local-android-adb", "android", state="device"
        )
        return device

    async def pick(label, choices):
        events.append((label, asyncio.get_running_loop()))
        return choices[1].value

    def prompt(label):
        connection.connect.assert_not_awaited()
        events.append((label, None))
        return "read settings"

    async def build(*args):
        events.append(("validate", asyncio.get_running_loop()))
        return Mock(planner=None)

    async def do(operator, device, goal, *, max_steps):
        assert device is connection.device
        assert goal == "read settings"
        events.append(("run", asyncio.get_running_loop()))
        return ExecutionResult(success=True, answer="done", device="memory")

    monkeypatch.delenv("ANDROID_SERIAL", raising=False)
    monkeypatch.setattr(device_cli, "is_interactive", lambda: True)
    monkeypatch.setattr(LoginStore, "resolve_api_key", lambda self: None)
    monkeypatch.setattr(connection_cli, "select_prompt_async", pick)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "text_prompt", prompt)

    async def list_devices(*, scope):
        assert scope == "local"
        yield entry("first")
        yield entry("second")

    connection.devices.list = list_devices
    monkeypatch.setattr(module, "build_setup", build)
    monkeypatch.setattr(LocalAgentOperator, "do", do)

    result = CliRunner().invoke(run, ["--local"])

    assert result.exit_code == 0, result.exception
    loop = events[1][1]
    assert events == [("Goal", None), ("Select a device", loop), ("validate", loop), ("run", loop)]
    assert loop.is_closed()


def test_device_hook_can_veto_an_agent_action(monkeypatch, connection):
    monkeypatch.setattr(module, "build_setup", AsyncMock(return_value=Mock(planner=None)))

    async def veto(device, call):
        assert call.action.name == "tap"
        raise ValueError("test approval refused")

    async def do(operator, device, goal, *, max_steps):
        async with device.use_action_hooks(before=veto):
            await device.tap(10, 20)
        pytest.fail("vetoed action completed")

    monkeypatch.setattr(LocalAgentOperator, "do", do)
    result = CliRunner().invoke(run, ["--local", "tap the screen", "serial"])
    assert result.exit_code == 1
    assert isinstance(result.exception, ActionHookError)
    assert not connection.driver.calls


@pytest.mark.parametrize("name", [None, "fast", "deep", "jev-only"])
def test_run_selects_setup_and_overrides_vision_without_writing(monkeypatch, name, connection):
    monkeypatch.setenv("TYPESAFE_API_KEY", "fake-key")
    path = ConfigLoader.get_user_config_path()
    path.parent.mkdir(parents=True)
    path.write_text(
        "profiles:\n"
        "  luna: {provider: ollama, model: local, vision: off}\n"
        "  sol: {provider: ollama, model: planner}\n"
        "  decision: {provider: typesafe, vision: on}\n"
        "setups:\n"
        "  fast: {selector: luna}\n"
        "  deep: {planner: sol, executor: decision, delegate: luna}\n"
        "  jev-only: {selector: decision}\n"
        "default_setup: fast\n"
    )
    saved = path.read_bytes()
    calls = []
    build = AsyncMock(return_value=MockLLM())
    monkeypatch.setattr(loader, "build_llm", build)

    async def do(operator, device, goal, **options):
        calls.append((operator, device, goal, options))
        return ExecutionResult(success=True, answer="finished", device="memory")

    monkeypatch.setattr(LocalAgentOperator, "do", do)
    monkeypatch.setattr(PlanningOperator, "do", do)
    setup_args = [] if name is None else ["--setup", name]
    result = CliRunner().invoke(
        run,
        [
            "--local",
            "count things",
            "emulator-5554",
            *setup_args,
            "--vision",
            "only",
            "--steps",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    [(op, device, goal, options)] = calls
    assert device is connection.device and goal == "count things" and options["max_steps"] == 2
    if name == "deep":
        assert type(op) is PlanningOperator and type(op._executor) is DelegatingSelector
        assert op._planner.llm is build.return_value
        assert op._executor.primary.vision == op._executor.delegate.vision == "only"
        assert [call.args[1] for call in build.await_args_list] == ["planner", "local"]
    else:
        expected = DecisionSelector if name == "jev-only" else LlamaIndexLLMSelector
        assert type(op) is LocalAgentOperator and type(op._selector) is expected
        assert op._selector.vision == "only"
    assert path.read_bytes() == saved
