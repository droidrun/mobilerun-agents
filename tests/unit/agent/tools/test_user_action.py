import asyncio
from unittest.mock import AsyncMock

import pytest
from mobilerun.models.screen import ScreenView
from pydantic import ValidationError

from mobilerun_agents import StopRun, UserActionRequest, request_user_action
from mobilerun_agents.agent.operators.consumers import prepare_tools
from mobilerun_agents.agent.workflows.core.snapshot import StepSnapshot
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.device_fixtures import device_turn, execute_tool, fake_device


@pytest.fixture
async def action():
    ask = AsyncMock()
    async with fake_device() as phone:
        registry = prepare_tools(phone, [request_user_action(ask)], ToolsConfig(), native_names=())
        yield device_turn(phone, StepSnapshot(ui=ScreenView()), registry), ask


@pytest.mark.anyio
async def test_only_captcha_is_available(action):
    turn, ask = action
    options = await turn.registry.atomic_tools(exclude={"complete", "wait"})
    assert [(item.action.name, item.action.arguments) for item in options] == [
        ("request_user_action", {"reason": "captcha"})
    ]
    assert turn.registry.requires_alone("request_user_action")
    with pytest.raises(ValidationError):
        await execute_tool(turn, "request_user_action", reason="other")
    ask.assert_not_awaited()


@pytest.mark.anyio
async def test_captcha_tool_describes_when_to_wait_and_ask(action):
    turn, _ = action
    description = turn.registry.by_name["request_user_action"].metadata.description
    description = " ".join(description.split())
    assert "read the screen again after each wait" in description
    assert "up to five waits and aim for about 20 seconds total" in description
    assert "Continue without asking if the check clears" in description
    assert "still there after the fifth wait, call this tool alone" in description
    assert "Never solve, tap or retry the check" in description


@pytest.mark.anyio
async def test_ask_failure_stops_run_without_package(action):
    turn, ask = action
    failure = ValueError("unavailable")
    ask.side_effect = failure
    with pytest.raises(StopRun, match=r"^The person could not be asked\.$") as error:
        await execute_tool(turn, "request_user_action", reason="captcha")
    assert error.value.__cause__ is failure
    ask.assert_awaited_once_with(UserActionRequest("captcha", None))


@pytest.mark.anyio
@pytest.mark.parametrize("error", [StopRun("declined"), asyncio.CancelledError()])
async def test_ask_propagates_stop_and_cancellation(action, error):
    turn, ask = action
    ask.side_effect = error
    with pytest.raises(type(error)) as raised:
        await execute_tool(turn, "request_user_action", reason="captcha")
    assert raised.value is error
