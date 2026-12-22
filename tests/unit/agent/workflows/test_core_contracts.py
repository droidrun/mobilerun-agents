import pytest
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.screen import Fingerprint, ProjectedElement, ScreenView
from mobilerun_core import Resource
from pydantic import BaseModel

from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.models.config import ToolsConfig
from mobilerun_agents.models.workflows.step import StepSnapshot
from tests.unit.device_fixtures import device_turn, execute_tool, fake_device
from tests.unit.resource_fixtures import register_resource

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
    class Extra(Resource):
        id = None

        async def ping(self) -> str:
            """Read status."""
            return "ready"

    phone = fake_device()
    screen = StepScreen(ScreenProvider(phone))
    resource = Extra()
    registry = RunToolDispatcher.from_tools(
        phone,
        (),
        ToolsConfig(exclude=["wait"]),
        Answer,
        screen=screen,
        resource_tools=register_resource(Extra, "extra").toolset([resource]),
    )
    assert {"tap", "tap_element", "complete", "extra__ping", "wait"} <= registry.by_name.keys()
    assert "delegate" not in registry.by_name
    props = registry.by_name["complete"].metadata.get_parameters_dict()["properties"]
    assert props["output"]["properties"]["count"]["type"] == "integer"
    turn = device_turn(phone, await screen.observe(), registry)
    result = await execute_tool(turn, "extra__ping")
    assert result.success and "ready" in result.summary
