import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from llama_index.core.llms import MockLLM
from mobilerun.cli.app import cli
from mobilerun.cli.base import menu, prompts
from mobilerun.cli.devices.base import device as device_cli
from mobilerun.cli.devices.utils.connection import device as connection_cli
from mobilerun.clients.local.login_store import LoginStore
from mobilerun.core.runs import recording_policy
from mobilerun.models.results import ExecutionResult
from mobilerun_core import DeviceInfo
from workflows.errors import WorkflowTimeoutError

from mobilerun_agents import MobilerunAgent, PlanningOperator
from mobilerun_agents.agent.action_selector import loader
from mobilerun_agents.agent.action_selector.decision_model.base import DecisionSelector
from mobilerun_agents.agent.action_selector.delegating import DelegatingSelector
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.agent.analytics import consumer as run_analytics
from mobilerun_agents.cli.agent import adapter
from mobilerun_agents.config.loader import ConfigLoader
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.fixture
def connection(monkeypatch):
    driver = FakeDriver()
    run_client = SimpleNamespace(driver=driver, list_devices=AsyncMock(), connect=AsyncMock())

    class Local:
        def __init__(self):
            async def connect(identifier, **options):
                run_client.device = fake_device(driver=driver)
                return run_client.device

            run_client.connect.side_effect = connect
            self.get = run_client.connect

    async def discover(**options):
        return [entry.info() for entry in await run_client.list_devices()]

    monkeypatch.setattr(connection_cli, "LocalDevices", Local)
    monkeypatch.setattr(connection_cli, "discover_devices", discover)
    return run_client


def test_keyboard_interrupt_exits_with_130_without_traceback(monkeypatch, connection):
    monkeypatch.setattr(adapter, "build_setup", AsyncMock(side_effect=KeyboardInterrupt))
    result = CliRunner().invoke(cli, ["agent", "run", "do something", "serial"])
    assert result.exit_code == 130
    assert "Traceback" not in result.output


@pytest.mark.parametrize("planner", [None, object()])
@pytest.mark.parametrize(("flags", "record"), [([], True), (["--no-record"], False)])
@pytest.mark.parametrize(
    ("evidence_flags", "enabled"),
    [([], False), (["--mask", "--mask-recording", "--full-evidence"], True)],
)
def test_recording_override_is_forwarded_to_the_selected_operator(
    monkeypatch, connection, tmp_path, planner, flags, record, evidence_flags, enabled
):
    monkeypatch.setattr(menu, "is_interactive", lambda: False)
    settings = tmp_path / "agents.yaml"
    settings.write_text("agent: {mask_screens: true}\nrecording: {mask_recordings: true}\n")
    spec = Mock(planner=planner)
    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=spec))

    async def execute(*args, **kwargs):
        assert recording_policy()[0] is record
        return ExecutionResult(success=True, device="fake")

    operator = Mock(spec=MobilerunAgent, do=AsyncMock(side_effect=execute))
    agent, planning = Mock(return_value=operator), Mock(return_value=operator)
    monkeypatch.setattr(adapter, "MobilerunAgent", agent)
    monkeypatch.setattr(adapter, "PlanningOperator", planning)

    result = CliRunner().invoke(
        cli,
        [
            "agent",
            "run",
            "goal",
            "serial",
            "--agent-config",
            str(settings),
            *flags,
            *evidence_flags,
        ],
    )

    assert result.exit_code == 0, result.output
    operator.do.assert_awaited_once()
    assert recording_policy()[0] is True
    if planner is None:
        agent.assert_called_once_with(
            selector=spec.selector,
            tools=None,
            full_evidence=enabled,
            mask_screens=enabled,
            mask_recordings=enabled,
        )
        planning.assert_not_called()
    else:
        planning.assert_called_once_with(
            planner=planner,
            executor=spec.executor,
            tools=None,
            full_evidence=enabled,
            mask_screens=enabled,
            mask_recordings=enabled,
        )
        agent.assert_not_called()


@pytest.mark.parametrize(
    ("flags", "screen_mask", "recording_mask"),
    [
        ([], False, False),
        (["--mask"], True, False),
        (["--mask-recording"], False, True),
        (["--mask", "--mask-recording"], True, True),
    ],
)
def test_agent_run_flags_independently_mask_tree_and_image(
    monkeypatch, connection, tmp_path, flags, screen_mask, recording_mask
):
    import asyncio
    from io import BytesIO

    from mobilerun_core.domains import DictCredentials

    vault = asyncio.run(DictCredentials({"login": "vault-value"}).get("/login"))
    from PIL import Image

    from mobilerun_agents.agent.operators import consumers

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = connection.driver
    driver.screenshot_bytes = image.getvalue()
    driver.ui_tree["a11y_tree"][0].update(
        text="private-password",
        contentDescription="password description",
        hint="password hint",
        isPassword=True,
    )
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "vault-value",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    values = ("private-password", "password description", "password hint", "vault-value")

    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=Mock(planner=None)))
    monkeypatch.setattr(
        adapter,
        "MobilerunAgent",
        lambda tools, **kw: MobilerunAgent(tools=[vault, *(tools or ())], **kw),
    )

    async def consume(config, workflow, folder, goal, output, max_steps, session, timeout, **_):
        step = await session.observe(screenshot=True)
        live = session.screen.current(step)
        assert live is not None
        for value in values:
            assert (value in step.ui.model_dump_json()) is not screen_mask
        with Image.open(BytesIO(live.render_screenshot(normalized=True))) as pixels:
            expected = (0, 0, 0) if screen_mask else (255, 255, 255)
            pixels = pixels.convert("RGB")
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected
        await connection.device.tap(50, 50)
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(consumers, "_consume", consume)
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "serial", "--full-evidence", *flags])
    assert result.exit_code == 0, (result.output, result.exception)
    screens = list(tmp_path.glob("*/screens/1.*.json"))
    assert len(screens) == 2
    for screen in screens:
        for value in values:
            assert (value in screen.read_text()) is not recording_mask
        with Image.open(screen.with_suffix(".png")) as pixels:
            expected = (0, 0, 0) if recording_mask else (255, 255, 255)
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected


def test_unknown_setup_reports_error_after_device_connects(connection):
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "serial", "--setup", "missing"])
    assert result.exit_code == 1 and "Unknown setup 'missing'" in result.output
    connection.connect.assert_awaited_once_with(
        "serial", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_missing_model_reports_setup_failure(monkeypatch, connection):
    telemetry = Mock()
    monkeypatch.setattr(run_analytics, "telemetry", telemetry)
    monkeypatch.setattr(run_analytics, "_AGENTS_VERSION", "1.2.3")

    result = CliRunner().invoke(cli, ["agent", "run", "x", "serial"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == (
        "Error: Operator 'agent': No model configured. Run: mobilerun agent profiles add --help\n"
    )
    telemetry.capture.assert_called_once_with(
        "run_setup_failed", {"error": "NoModelConfigured", "agents_version": "1.2.3"}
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
    monkeypatch.setattr(adapter, "build_setup", build)

    async def execute(*args, **kwargs):
        assert ConfigLoader.load().agent.max_steps == 23
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(MobilerunAgent, "do", execute)

    result = CliRunner().invoke(
        cli,
        [
            "agent",
            "run",
            "goal",
            "--config",
            str(device_config),
            "--agent-config",
            str(agent_config),
        ],
    )

    assert result.exit_code == 0, result.exception
    connection.connect.assert_awaited_once_with(
        "configured-device", backend="local-android-adb", portal_mode="auto", use_tcp=False
    )


def test_goal_prompt_runs_after_device_picker_on_command_loop(monkeypatch, connection):
    events = []

    def entry(serial):
        return SimpleNamespace(
            info=lambda: DeviceInfo(serial, "local-android-adb", "android", state="device")
        )

    async def pick(label, choices):
        events.append((label, asyncio.get_running_loop()))
        return choices[1].value

    async def prompt(label):
        connection.connect.assert_awaited_once()
        assert connection.connect.await_args.args == ("second",)
        events.append((label, asyncio.get_running_loop()))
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
    monkeypatch.setattr(prompts, "text_prompt_async", prompt)
    connection.list_devices.return_value = [entry("first"), entry("second")]
    monkeypatch.setattr(adapter, "build_setup", build)
    monkeypatch.setattr(MobilerunAgent, "do", do)

    result = CliRunner().invoke(cli, ["agent", "run"])

    assert result.exit_code == 0, result.exception
    loop = events[0][1]
    assert events == [("Select a device", loop), ("goal", loop), ("validate", loop), ("run", loop)]
    assert loop.is_closed()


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

    monkeypatch.setattr(MobilerunAgent, "do", do)
    monkeypatch.setattr(PlanningOperator, "do", do)
    setup_args = [] if name is None else ["--setup", name]
    result = CliRunner().invoke(
        cli,
        [
            "agent",
            "run",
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
        assert type(op) is MobilerunAgent and type(op._selector) is expected
        assert op._selector.vision == "only"
    assert path.read_bytes() == saved


@pytest.mark.parametrize("root_flags", [[], ["--debug"]])
def test_agent_run_prints_one_answer(monkeypatch, connection, root_flags):
    from pathlib import Path

    from mobilerun_agents.agent.events import Detail
    from mobilerun_agents.agent.logs import ConsoleLog

    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=Mock(planner=None)))

    async def execute(*args, **kwargs):
        console = ConsoleLog()
        console.event(Detail(section="selector", text="model ready"))
        console.finish("completed", 2, Path("runs/example"))
        return ExecutionResult(
            success=True,
            device="fake",
            answer="Android version is 15.",
            steps=2,
            trajectory_path="runs/example",
        )

    monkeypatch.setattr(MobilerunAgent, "do", execute)
    result = CliRunner().invoke(cli, [*root_flags, "agent", "run", "goal", "serial"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "Android version is 15.\nSteps: 2\nRecording: runs/example\n"
    assert result.output.count("Android version is 15.") == 1
    assert ("selector: model ready" in result.stderr) is bool(root_flags)


@pytest.mark.parametrize("root_flags", [[], ["--debug"]])
def test_missing_key_reports_one_line(monkeypatch, connection, root_flags):
    path = ConfigLoader.get_user_config_path()
    path.parent.mkdir(parents=True)
    path.write_text("profiles: {local: {provider: openai, model: gpt-4o}}\n")

    result = CliRunner().invoke(cli, [*root_flags, "agent", "run", "goal", "serial"])

    assert result.exit_code == 1
    assert result.stderr.splitlines() == [
        "Error: No API key for openai: pass api_key or set OPENAI_API_KEY. "
        "You can also save a key with `mobilerun agent providers add`."
    ]


def test_unknown_model_reports_one_line(monkeypatch, connection):
    from mobilerun_agents.errors import UnknownModel

    monkeypatch.setattr(
        adapter, "build_setup", AsyncMock(side_effect=UnknownModel("openai", "missing-model"))
    )
    result = CliRunner().invoke(cli, ["--debug", "agent", "run", "goal", "serial"])

    assert result.exit_code == 1
    [message] = result.stderr.splitlines()
    assert message.startswith("Error: openai adapter")
    assert "doesn't know model 'missing-model'" in message


@pytest.mark.parametrize(("root_flags", "detail_shown"), [([], False), (["--debug"], True)])
def test_planning_run_configures_progress_and_debug(
    monkeypatch, connection, root_flags, detail_shown
):
    from mobilerun_agents.agent.events import Detail, Subgoal
    from mobilerun_agents.agent.logs import ConsoleLog

    async def execute(*args, **kwargs):
        console = ConsoleLog()
        console.event(Subgoal(text="Open settings"))
        console.event(Detail(section="selector", text="model ready"))
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(PlanningOperator, "do", execute)
    result = CliRunner().invoke(
        cli, [*root_flags, "agent", "run", "goal", "serial", "--operator", "planning"]
    )

    assert result.exit_code == 0, result.output
    assert "subgoal: Open settings" in result.stderr
    assert ("selector: model ready" in result.stderr) is detail_shown


def test_planning_run_uses_agent_config(monkeypatch, connection, tmp_path):
    settings = tmp_path / "agents.yaml"
    settings.write_text("agent: {max_steps: 3}\n")

    async def execute(*args, **kwargs):
        assert ConfigLoader.load().agent.max_steps == 3
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(PlanningOperator, "do", execute)
    result = CliRunner().invoke(
        cli,
        [
            "agent",
            "run",
            "goal",
            "serial",
            "--operator",
            "planning",
            "--agent-config",
            str(settings),
        ],
    )

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("error", "exit_code", "status"),
    [
        (KeyboardInterrupt, 130, "cancelled"),
        (WorkflowTimeoutError, 1, "WorkflowTimeoutError"),
        (RuntimeError, 1, "RuntimeError"),
    ],
)
def test_agent_run_reports_aborted_recording(
    monkeypatch, connection, tmp_path, error, exit_code, status
):
    from mobilerun_agents.agent.events import Subgoal
    from mobilerun_agents.agent.operators.consumers import AgentWorkflow

    telemetry = Mock()
    monkeypatch.setattr(run_analytics, "telemetry", telemetry)

    class FailedRun:
        ctx = SimpleNamespace(store=SimpleNamespace(get_state=AsyncMock(return_value=None)))

        async def stream_events(self):
            yield Subgoal(text="Open settings", step=7)

        def is_done(self):
            return True

        async def outcome(self):
            raise error()

        def __await__(self):
            return self.outcome().__await__()

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("COLUMNS", "240")
    monkeypatch.setattr(AgentWorkflow, "run", Mock(return_value=FailedRun()))
    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=Mock(planner=None)))
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "serial"])

    assert result.exit_code == exit_code, result.output
    assert result.stdout == ""
    [recording] = tmp_path.glob("*/run.json")
    assert result.stderr.count(f"{status} (7 steps · {recording.parent})") == 1
    assert "run_setup_failed" not in [call.args[0] for call in telemetry.capture.call_args_list]


@pytest.mark.parametrize(
    ("module", "planner"),
    [
        ("mobilerun_agents.agent.operators.agent", None),
        ("mobilerun_agents.agent.operators.planning", object()),
    ],
)
def test_agent_run_uses_configured_masks_without_flags(
    monkeypatch, connection, tmp_path, module, planner
):
    settings = tmp_path / "agents.yaml"
    settings.write_text("agent: {mask_screens: true}\nrecording: {mask_recordings: true}\n")
    execute = AsyncMock(return_value=ExecutionResult(success=True, device="fake"))
    monkeypatch.setattr(f"{module}.execute_workflow", execute)
    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=Mock(planner=planner)))

    result = CliRunner().invoke(
        cli, ["agent", "run", "goal", "serial", "--agent-config", str(settings)]
    )

    assert result.exit_code == 0, result.output
    assert execute.await_args.kwargs["mask_screens"] is True
    assert execute.await_args.kwargs["mask_recordings"] is True


@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("answer", [True, False])
def test_interactive_captcha(monkeypatch, connection, tmp_path, planning, answer):
    from tests.unit.agent.operator.test_operator import Script, ScriptPlanner

    selector = Script(
        ("request_user_action", {"reason": "captcha"}),
        ("complete", {"success": True, "message": "done"}),
    )
    spec = SimpleNamespace(
        planner=ScriptPlanner() if planning else None, executor=selector, selector=selector
    )
    confirm = AsyncMock(return_value=answer)
    monkeypatch.setattr(adapter, "build_setup", AsyncMock(return_value=spec))
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "confirm_prompt_async", confirm)
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    monkeypatch.setenv("COLUMNS", "300")
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    result = CliRunner().invoke(cli, ["agent", "run", "sign in", "serial"])

    if answer:
        assert result.exit_code == 0, result.exception
    else:
        assert result.exit_code == 1
        [recording] = tmp_path.rglob("run.json")
        steps = "1 step" if planning else "0 steps"
        message = "Run stopped at the CAPTCHA."
        assert result.output.count(message) == 1
        assert f"{message} ({steps} · {recording.parent})" in result.output
        assert "Traceback" not in result.output
    confirm.assert_awaited_once_with("Solve the CAPTCHA on the phone. Continue?", default=True)
