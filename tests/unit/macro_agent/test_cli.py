from contextlib import asynccontextmanager
from importlib import import_module
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, ToolCallBlock
from llama_index.core.llms import MockLLM
from mobilerun.cli.app import cli
from mobilerun.cli.base import menu
from mobilerun.core.extensions import Extension, function, tool
from mobilerun.core.operator.bindings import NATIVE_NAMES
from mobilerun.core.runs import observation_fingerprint
from PIL import Image

from mobilerun_agents.agent.action_selector import loader
from mobilerun_agents.agent.action_selector.llm.llama_index import LlamaIndexLLMSelector
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig as AgentConfig
from mobilerun_agents.config.user_config import ToolsConfig
from mobilerun_agents.macro_agent import MacroAgentOperator
from mobilerun_agents.macro_agent.handoff import replay_handoff
from tests.unit.device_fixtures import FakeDriver, fake_device

base_replay_module = import_module("mobilerun.macro.cli.replay")


@pytest.fixture
def no_replay_client(monkeypatch):
    def fail(**kwargs):
        pytest.fail("device client opened")

    monkeypatch.setattr(base_replay_module, "open_client", fail)


def wait(seconds, *, schema_version=3):
    return {
        "schema_version": schema_version,
        "i": 1,
        "action": "wait",
        "args": {"seconds": seconds},
    }


def test_replay_prompts_for_missing_macro(monkeypatch):
    prompt = Mock(return_value="")
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", prompt)
    result = CliRunner().invoke(cli, ["macro", "replay", "--on-mismatch", "agent"])
    assert result.exit_code == 0, result.output
    prompt.assert_called_once_with("Path")
    assert "Cancelled." in result.output


@pytest.mark.parametrize("folder", [True, False])
def test_replay_dispatches_path_target_and_model_and_masks(write_macro, monkeypatch, folder):
    module = import_module("mobilerun_agents.macro_agent.handoff")
    run = Mock()
    monkeypatch.setattr(module, "run_replay", run)
    pinned = write_macro([wait(0)])
    path = pinned.parent if folder else pinned
    result = CliRunner().invoke(
        cli,
        [
            "macro",
            "replay",
            "--on-mismatch",
            "agent",
            str(path),
            "emulator-5554",
            "--provider",
            "openai",
            "--model",
            "mock",
            "--mask",
            "--mask-recording",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert run.call_args.args == (MacroAgentOperator,)
    options = run.call_args.kwargs
    assert options["path"] == str(pinned)
    assert options["target"] == "emulator-5554"
    assert options["mask_screens"] is True
    assert options["mask_recordings"] is True
    config = options["config"]
    profile = config.profiles["recovery"]
    assert (profile.provider, profile.model) == ("openai", "mock")


def test_missing_model_rejected_before_replay(write_macro):
    path = write_macro([wait(0)])
    result = CliRunner().invoke(
        cli,
        [
            "macro",
            "replay",
            "--on-mismatch",
            "agent",
            str(path),
            "--dry-run",
            "--provider",
            "openai",
        ],
    )
    assert result.exit_code == 2 and "both --provider and --model" in result.output


@pytest.fixture
def repair_macro(write_macro, monkeypatch):
    class ReplayExtension(Extension):
        @tool
        async def change(self) -> None:
            """Change the fake device."""
            pytest.fail("The repair called a replay extension")

    class TreeDriver(FakeDriver):
        async def tap(self, x, y):
            await super().tap(x, y)
            self.ui_tree["phone_state"]["packageName"] = "example.ready"

    async def repair(*calls, vision="on", exclude=()):
        offered = []

        async def respond(messages, *, tools, **kwargs):
            offered.append({tool.metadata.get_name() for tool in tools})
            name, arguments = next(script)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[ToolCallBlock(tool_name=name, tool_kwargs=arguments)],
                )
            )

        script = iter((*calls, ("complete", {"success": True, "message": "done"})))
        selector = LlamaIndexLLMSelector(MockLLM(), vision=vision, supports_native=True)
        monkeypatch.setattr(selector, "_achat", respond)
        setup = AsyncMock(return_value=loader.SetupSpec(selector=selector))
        monkeypatch.setattr(loader, "build_setup", setup)

        ready_driver = TreeDriver()
        ready_driver.ui_tree["phone_state"]["packageName"] = "example.ready"
        async with fake_device(driver=ready_driver) as ready:
            after = observation_fingerprint(await ready.observe()).model_dump(mode="json")
        path = write_macro(
            [
                {
                    "schema_version": 3,
                    "i": 1,
                    "action": "tap",
                    "args": {"x": 5, "y": 5},
                    "before": {"app": "example.mismatch", "activity": None, "elements": []},
                    "after": after,
                }
            ]
        )
        screenshot = BytesIO()
        Image.new("RGB", (100, 200)).save(screenshot, format="PNG")
        driver = TreeDriver(screenshot_bytes=screenshot.getvalue())
        async with fake_device(driver=driver) as device:
            result = await MacroAgentOperator(
                config=AgentConfig(tools=ToolsConfig(exclude=list(exclude))),
                tools=[ReplayExtension(name="repair_fixture")],
                record=True,
                delay_between_actions=0,
                state_timeout=0,
            ).do(device, str(path))

        actions = [
            (name, args, kwargs)
            for name, args, kwargs in driver.calls
            if name not in {"get_ui_tree", "screenshot"}
        ]
        return result, offered, actions

    return repair


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("uninstall_app", {"app_id": "example.app"}),
        ("delete_file", {"path": "/sdcard/Download/fixture.txt"}),
        ("repair_fixture__change", {}),
    ],
)
async def test_mismatch_repair_refuses_tools_outside_native_catalog(repair_macro, name, arguments):
    result, offered, actions = await repair_macro((name, arguments))

    assert len(offered) == 2  # Rejected model call, then completion.
    for catalog in offered:
        assert {"tap", "complete"} <= catalog <= {*NATIVE_NAMES, "complete"}
        assert name not in catalog
    assert actions == []
    assert not result.success and "repair was not recorded" in result.answer


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("vision", "exclude", "indexed"),
    [("on", (), True), ("on", ("tap_element",), False), ("only", (), False)],
    ids=["indexed", "excluded", "vision-only"],
)
async def test_mismatch_repair_dispatches_taps_from_its_catalog(
    repair_macro, vision, exclude, indexed
):
    tap = ("tap_element", {"index": 1}) if indexed else ("tap", {"x": 5, "y": 5})
    result, offered, actions = await repair_macro(tap, vision=vision, exclude=exclude)

    assert all(("tap_element" in catalog) is indexed for catalog in offered)
    assert result.success, result.answer
    assert actions == [("tap", (20, 30) if indexed else (5, 5), {})]


@pytest.mark.parametrize("target", ["name", "folder", "file"])
def test_dry_run_resolves_latest_numeric_or_pinned_version(write_macro, target):
    pinned = write_macro([wait(0)])
    for version in (9, 10):
        write_macro([wait(version)], version)
    value = {"name": "inbox", "folder": str(pinned.parent), "file": str(pinned)}[target]
    result = CliRunner().invoke(
        cli, ["macro", "replay", "--on-mismatch", "agent", value, "--dry-run"]
    )
    assert result.exit_code == 0, result.exception
    assert result.output == f"1: wait seconds={0 if target == 'file' else 10}\n"


@pytest.mark.parametrize("dry_run", [True, False])
def test_invalid_agent_config_only_blocks_live_replay(write_macro, no_replay_client, dry_run):
    config = ConfigLoader.get_user_config_path()
    config.parent.mkdir(parents=True)
    config.write_text("profiles: [", encoding="utf-8")
    macro = write_macro([wait(0)])

    args = [str(macro), "--dry-run"] if dry_run else [str(macro), "emulator-5554"]
    result = CliRunner().invoke(cli, ["macro", "replay", "--on-mismatch", "agent", *args])

    if dry_run:
        assert result.exit_code == 0, result.exception
        assert result.output == "1: wait seconds=0\n"
    else:
        assert result.exit_code == 1
        assert result.output == "Error: Invalid agents.yaml syntax\n"


def test_direct_agent_replay_preflights_commerce_before_opening(
    write_macro, monkeypatch, no_replay_client
):
    module = import_module("mobilerun.macro.cli.replay")
    path = write_macro(
        [
            {
                "schema_version": 3,
                "i": 1,
                "action": "extension_call",
                "args": {"name": "sms.send", "arguments": {}},
            }
        ]
    )
    confirmations = []

    async def reject(label, *, yes, billing):
        confirmations.append((label, yes, billing))
        raise RuntimeError("not authorized")

    monkeypatch.setattr(module, "confirm_paid_action", reject)
    result = CliRunner().invoke(
        cli,
        ["macro", "replay", "--on-mismatch", "agent", str(path), "emulator-5554"],
        standalone_mode=False,
    )
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "not authorized"
    assert confirmations == [("Send 1 SMS", False, module.SMS_BILLING)]


@pytest.fixture
def sms_replay(write_macro, monkeypatch):
    messages, opened = [], []

    class Outbox(Extension):
        @function
        async def send(self, to: str, text: str) -> None:
            """Record an offline message."""
            messages.append((to, text))

    @asynccontextmanager
    async def open_fake(*, base_url):
        yield None

    async def connect_device(run, identifier, kind, settings, backend):
        opened.append(identifier)
        return fake_device()

    monkeypatch.setattr(base_replay_module.LocalSetup, "ensure_portal_ready", AsyncMock())
    monkeypatch.setattr(base_replay_module, "connect_device", connect_device)
    monkeypatch.setattr(base_replay_module, "open_client", open_fake)
    path = write_macro(
        [
            {
                "schema_version": 3,
                "i": 1,
                "action": "extension_call",
                "args": {
                    "name": "sms.send",
                    "arguments": {"to": "+15550100000", "text": "offline"},
                },
            }
        ]
    )
    return path, messages, opened, Outbox(name="sms")


def test_agent_cli_yes_allows_replaying_sms(sms_replay, monkeypatch):
    path, messages, opened, service = sms_replay
    module = import_module("mobilerun_agents.macro_agent.handoff")
    base_replay = module.run_replay

    def with_sms(operator_type, **options):
        options["extensions"] = (service,)
        base_replay(operator_type, **options)

    monkeypatch.setattr(module, "run_replay", with_sms)
    result = CliRunner().invoke(
        cli, ["macro", "replay", "--on-mismatch", "agent", str(path), "emulator-5554", "--yes"]
    )

    assert result.exit_code == 0, result.output
    assert opened == ["emulator-5554"]
    assert messages == [("+15550100000", "offline")]


def test_python_handoff_forwards_explicit_sms_consent(sms_replay, monkeypatch):
    path, messages, opened, service = sms_replay
    from mobilerun.errors.base import MobilerunError

    options = dict(
        path=str(path),
        target="emulator-5554",
        delay=0,
        start_from=1,
        max_steps=None,
        debug=False,
        dry_run=False,
        state_timeout=0,
        state_threshold=0.85,
        config_path=None,
        extensions=(service,),
    )

    with pytest.raises(MobilerunError, match="pass --yes"):
        replay_handoff(None, None, **options)
    assert opened == []

    replay_handoff(None, None, yes=True, **options)
    assert opened == ["emulator-5554"]
    assert messages == [("+15550100000", "offline")]


def test_schema_one_requires_rerecording_before_open(write_macro, no_replay_client):
    path = write_macro([wait(0, schema_version=1)])
    result = CliRunner().invoke(
        cli, ["macro", "replay", "--on-mismatch", "agent", str(path), "--dry-run"]
    )
    assert result.exit_code != 0
    assert "record it again with this version" in f"{result.output}{result.exception}"
