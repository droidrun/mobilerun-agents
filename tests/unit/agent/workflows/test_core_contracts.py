import json

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.extensions import Extension
from mobilerun.core.extensions import tool as extension_tool
from mobilerun.core.operator.bindings import NATIVE_NAMES
from mobilerun.core.runs import ScreenRecording
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.context import ContextItem
from mobilerun.models.recording import Fingerprint
from mobilerun.models.screen import ProjectedElement, ScreenView
from mobilerun_core.domains import DictCredentials
from pydantic import BaseModel

from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.agent.operators.consumers import prepare_tools
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.resources import RunSession
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import FakeDriver, device_turn, execute_tool, fake_device

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Answer(BaseModel):
    count: int


def test_comparison_uses_structural_identity_not_element_text():
    def snapshot(resource_id, text):
        return StepSnapshot(
            ui=ScreenView(
                elements=(ProjectedElement(index=1, resource_id=resource_id, label=text),)
            ),
            fingerprint=Fingerprint(app=None, activity=None, elements=(resource_id,)),
        )

    first = snapshot("settings", "Settings")
    second = snapshot("settings", "Einstellungen")
    assert first.compare(first) is False
    assert first.compare(second) is False
    assert first.compare(StepSnapshot(ui=ScreenView())) is None
    assert first.compare(snapshot("inbox", "Settings")) is True


async def test_operator_registry_describes_explicit_extension_tools():
    class Extra(Extension):
        default_name = "extra"

        @extension_tool
        async def ping(self) -> str:
            """Read status."""
            return "ready"

    phone = fake_device()
    screen = StepScreen(ScreenProvider(phone).observe)
    extension = Extra(name="extra")
    registry = prepare_tools(
        phone,
        (),
        ToolsConfig(exclude=["wait"]),
        Answer,
        screen=screen,
        extensions=(extension,),
        native_names=NATIVE_NAMES,
    )
    assert {"tap", "tap_element", "complete", "extra__ping", "wait"} <= registry.by_name.keys()
    assert "delegate" not in registry.by_name
    props = registry.by_name["complete"].metadata.get_parameters_dict()["properties"]
    assert props["output"]["properties"]["count"]["type"] == "integer"
    turn = device_turn(phone, await screen.observe(), registry)
    result = await execute_tool(turn, "extra__ping")
    assert result.success and "ready" in result.summary


async def test_credential_screen_remains_visible_and_later_taps_still_work(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    canary = "fixture-vault-value"

    class Echo(FakeDriver):
        async def input_text(self, text, **options):
            if text != canary:
                pytest.fail("Expected the fixture credential")
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **options)

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            assert any(canary in (message.content or "") for message in messages)
            assert "2." in messages[-1].content
            assert {"tap", "tap_element"} <= {tool.metadata.get_name() for tool in kwargs["tools"]}

    driver = Echo()
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "android.widget.Button",
            "text": "Submit",
            "isClickable": True,
            "boundsInScreen": {"left": 40, "top": 80, "right": 80, "bottom": 120},
        }
    )
    phone = fake_device(driver=driver)
    vault = await DictCredentials({"example.app": {"example": {"password": canary}}}).get(
        "example.app/example"
    )

    async def context():
        return [ContextItem("vault", "echo", {"nested": [{canary: canary}]})]

    from mobilerun.core.operator import Operator

    owner = Operator(tools=[vault])
    owner.preflight(phone)
    async with ScreenRecording(
        phone, runs_dir=tmp_path, resources=[vault], extensions=owner.extensions
    ) as recorder:
        screen = StepScreen(ScreenProvider(phone).observe)
        registry = prepare_tools(
            phone,
            (),
            ToolsConfig(),
            screen=screen,
            operator=owner,
            native_names={"tap", "tap_element"},
        )
        session = RunSession(
            registry.facts, screen, registry, recorder.collect_steps if recorder else None, context
        )
        turn = device_turn(phone, await screen.observe(), registry)
        name = next(name for name in registry.by_name if "credential_type_field" in name)
        with recorder.collect_steps() as ids:
            result = await registry.execute(
                ToolSelection(
                    tool_id="vault",
                    tool_name=name,
                    tool_kwargs={"id": vault.id, "field": "password"},
                ),
                turn.ctx,
            )
        assert result.success and ids == [1]
        snapshot = await session.observe()
        turn.observe(snapshot)
        indexed = await execute_tool(turn, "tap_element", index=2)
        point = await execute_tool(turn, "tap", x=65, y=105)
        assert indexed.success, indexed.summary
        assert point.success, point.summary
        assert canary in snapshot.ui.formatted_text
        assert snapshot.device_context
        await turn.select(Chat())
        recorder.finish("succeeded")
    rows = (recorder.run_dir / "steps.jsonl").read_text()
    if canary in rows:
        pytest.fail("Fixture credential appeared in recorded actions")
    row, indexed_row, point_row = map(json.loads, rows.splitlines())
    assert row["action"] == "extension_call"
    assert indexed_row["args"] == {"x": 60, "y": 100}
    assert point_row["args"] == {"x": 65, "y": 105}
    evidence = row["screens"]["after"]
    # Explicit ScreenRecording still writes device evidence outside model state.
    assert (recorder.run_dir / evidence["json"]).exists()
    assert (recorder.run_dir / evidence["png"]).exists()
    assert [name for name, _, _ in driver.calls].count("input_text") == 1
    assert [args for name, args, _ in driver.calls if name == "tap"] == [(60, 100), (65, 105)]
