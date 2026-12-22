import asyncio
from unittest.mock import AsyncMock

import pytest
from llama_index.core.llms import ChatMessage, ChatResponse
from mobilerun.models.screen import ScreenView

from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.errors.invalid_response import InvalidResponse
from mobilerun_agents.models.config import ToolsConfig
from mobilerun_agents.models.workflows.step import StepSnapshot
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import fake_device


def _turn(goal="Test"):
    device = fake_device()
    registry = RunToolDispatcher.from_tools(device, (), ToolsConfig(), native_names={"wait"})
    return Turn(goal, device=device, registry=registry, snapshot=StepSnapshot(ui=ScreenView()))


def test_invalid_reply_returns_safe_signal_for_workflow_repair():
    reply = ChatResponse(
        message=ChatMessage(role="assistant", content='<function_calls><invoke name="wait">'),
        additional_kwargs={"usage": {"input_tokens": 10}},
    )

    class Chat(LLMSelector):
        _achat = AsyncMock(return_value=reply)

    from mobilerun_agents import tool
    from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
    from mobilerun_agents.models.config import ToolsConfig

    @tool
    async def private_text(text: str) -> None:
        """Use a secret."""

    turn = _turn(goal="Wait")
    turn.registry = RunToolDispatcher.from_tools(turn.device, [private_text], ToolsConfig())
    chat = Chat()
    with pytest.raises(InvalidResponse) as error:
        asyncio.run(turn.select(chat))
    chat._achat.assert_awaited_once()
    assert "<invoke" not in str(error.value)
