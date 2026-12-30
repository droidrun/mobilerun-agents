import json
import re
from dataclasses import replace
from io import BytesIO

import pytest
from llama_index.core.base.llms.types import AudioBlock, TextBlock, ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse, ImageBlock
from llama_index.core.memory.memory import DEFAULT_MEMORY_BLOCKS_TEMPLATE
from llama_index.llms.anthropic.utils import messages_to_anthropic_messages
from llama_index.llms.google_genai.utils import prepare_chat_params
from llama_index.llms.openai.utils import to_openai_message_dict, to_openai_responses_message_dict
from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import NATIVE_NAMES
from mobilerun.core.screen import ScreenProvider
from mobilerun.models.context import ContextItem
from mobilerun.models.screen import ScreenView
from mobilerun.utils.images import resize_image_to_dimensions_with_grid
from mobilerun_core import ScreenGeometry
from mobilerun_core.domains import DictCredentials
from PIL import Image

from mobilerun_agents.agent.action_selector import DecisionSelector
from mobilerun_agents.agent.action_selector.decision_model.base import Decision
from mobilerun_agents.agent.action_selector.decision_model.images import prepare_image
from mobilerun_agents.agent.action_selector.llm.base import LLMSelector
from mobilerun_agents.agent.action_selector.llm.calls import InvalidResponse
from mobilerun_agents.agent.action_selector.llm.memory import LlamaIndexPromptMemory
from mobilerun_agents.agent.action_selector.llm.models import Capabilities, NativeToolAPI
from mobilerun_agents.agent.events import Detail, Observed
from mobilerun_agents.agent.logs import ConsoleLog
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.models.selection import ChatTurn, SelectedCall
from mobilerun_agents.agent.operators.consumers import prepare_tools
from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.state import Action, ActionRecord
from mobilerun_agents.config.user_config import (
    DecisionConfig,
    MemoryConfig,
    MobileConfig,
    ToolsConfig,
)
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, execute_tool, fake_device


def _wait_turn(goal="Test", ui=None):
    device = fake_device()
    registry = prepare_tools(device, (), ToolsConfig(), native_names={"wait"})
    return Turn(
        goal, device=device, registry=registry, snapshot=StepSnapshot(ui=ui or ScreenView())
    )


async def _visual_turn(image, goal="Test", native_names=("tap", "tap_element", "wait")):
    device = fake_device(driver=FakeDriver(screenshot_bytes=image))
    screen = StepScreen(ScreenProvider(device).observe)
    projected = await screen.observe(screenshot=True)
    registry = prepare_tools(device, (), ToolsConfig(), native_names=native_names, screen=screen)
    return Turn(goal, device=device, registry=registry, snapshot=projected)


@pytest.fixture
def image():
    stream = BytesIO()
    Image.new("RGB", (100, 200)).save(stream, "PNG")
    return stream.getvalue()


@pytest.mark.anyio
@pytest.mark.parametrize("normalized", [False, True])
async def test_model_grid_is_drawn_at_final_pixel_dimensions(image, normalized):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            (block,) = [b for b in messages[-1].blocks if isinstance(b, ImageBlock)]
            with block.resolve_image() as stream:
                assert stream.read() == resize_image_to_dimensions_with_grid(
                    image, 50, 100, divisions=0 if normalized else 10
                )

    turn = await _visual_turn(image)
    selector = Chat()
    selector._image_limits = Capabilities(max_image_side=100, normalized_coords=normalized)
    await turn.select(selector)


@pytest.mark.anyio
@pytest.mark.parametrize("clickable, secure", [(None, False), (False, False), (False, True)])
@pytest.mark.parametrize("path", ["decision", "llm", "dispatch"])
async def test_indexed_tap_eligibility_agrees_between_selectors_and_dispatch(
    clickable, secure, path
):
    expected = clickable is None

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            names = {tool.metadata.get_name() for tool in kwargs["tools"]}
            assert ("tap_element" in names) is expected

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            assert (
                any(option.action.name == "tap_element" for option in request.options) is expected
            )
            return Decision(option_index=0, confidence=1)

    driver = FakeDriver()
    if clickable is not None:
        driver.ui_tree["a11y_tree"][0].update(isClickable=clickable, isLongClickable=True)
    if secure:
        driver.ui_tree["a11y_tree"][0]["isPassword"] = True
    async with fake_device(driver=driver) as device:
        screen = StepScreen(ScreenProvider(device).observe)
        snapshot = await screen.observe()
        (row,) = snapshot.ui.elements
        registry = prepare_tools(
            device, [], ToolsConfig(), screen=screen, native_names=NATIVE_NAMES
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        if path == "decision":
            await turn.select(DecisionSelector(Model(), "off"))
        elif path == "llm":
            await turn.select(Chat("off"))
        else:
            result = await execute_tool(turn, "tap_element", index=row.index)
            assert result.success is expected
            assert any(name == "tap" for name, *_ in driver.calls) is expected


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["chat_completions", "responses", "xml"])
async def test_requests_keep_previous_messages_as_prefix(api):
    requests = []

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return api != "xml"

        @property
        def native_tool_api(self):
            return api

        async def _achat(self, messages, **kwargs):
            requests.append(messages)
            if api == "xml":
                return ChatResponse(
                    message=ChatMessage(
                        role="assistant",
                        content='<function_calls><invoke name="wait"></invoke></function_calls>',
                    )
                )
            call = ToolCallBlock(tool_name="wait", tool_call_id="reply", tool_kwargs={})
            return ChatResponse(message=ChatMessage(role="assistant", blocks=[call]))

    turn = _wait_turn("Find order", ScreenView(formatted_text="Inbox"))
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        for step in (1, 2, 3):
            turn.state.actions.append(
                ActionRecord(
                    step=step,
                    action=Action("wait", {}, "tool"),
                    call_id=str(step),
                    ok=True,
                    summary=f"Result {step}",
                    before=turn.state.current,
                    screen_changed=False,
                )
            )
            selection = await turn.select(Chat("off"))
            await LlamaIndexPromptMemory(turn.memory).commit(
                selection.chat_turn, enforce_budget=True
            )
        for previous, current in zip(requests[:-1], requests[1:], strict=True):
            assert current[: len(previous)] == previous
        for step, messages in enumerate(requests, 1):
            text = messages[-1].content
            assert text.count("<goal>") == text.count("Find order") == 1
            assert text.count("<last_step>") == text.count(f"Result {step}") == 1
            assert "Inbox" in text
        assert requests[-1][-1].content.count("<progress>") == 1
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
async def test_large_screens_keep_thoughts_and_calls_across_history_compaction():
    class Chat(LLMSelector):
        supports_native_tool_calls = True
        native_tool_api = "chat_completions"

        async def _achat(self, messages, **kwargs):
            self.request = messages
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[
                        TextBlock(text=f"Thought {step}"),
                        ToolCallBlock(tool_name="wait", tool_call_id="reply", tool_kwargs={}),
                    ],
                )
            )

    turn = _wait_turn()
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    turn.memory.tokenizer_fn = str.split
    prompt = LlamaIndexPromptMemory(turn.memory)
    chat = Chat("off")
    previous = []
    passes = 0
    try:
        for step in range(1, 61):
            screen = ScreenView(formatted_text=f"Screen #{step} " + "row " * 2100)
            turn.observe(StepSnapshot(ui=screen))
            selection = await turn.select(chat)
            request = chat.request
            if request[: len(previous)] != previous:
                passes += 1
                history = request[1:-1]
                assert turn.memory._estimate_token_count(history) <= 17_500
                assert len(history) == 3 * (step - 1)
                for index in range(1, len(previous)):
                    if request[index] != previous[index]:
                        assert previous[index].role == "user"
                        assert request[index].content == "Earlier screen omitted."
                for number, user in enumerate(history[-9::3], step - 3):
                    assert f"Screen #{number} " in user.content
                for assistant, receipt in zip(history[1::3], history[2::3], strict=True):
                    call = assistant.blocks[-1]
                    assert call.tool_name == "wait"
                    assert receipt.role == "tool"
                    assert receipt.additional_kwargs["tool_call_id"] == call.tool_call_id
            previous = request
            await prompt.commit(selection.chat_turn, enforce_budget=True)
        assert 1 <= passes <= 8
        assert request[1].content == "Earlier screen omitted."
        assert request[2].content == "Thought 1"
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
async def test_executor_request_renders_default_memory_order():
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            system, step = messages
            assert [message.role for message in messages] == ["system", "user"]
            assert "Mobilerun" in system.content
            assert re.findall(r"^<(\w+)>$", step.content, re.M) == [
                "memory",
                "setup",
                "goal",
                "last_step",
                "app_cards",
            ]
            assert step.content.index("</memory>") < step.content.index(
                "Inbox (current observation)"
            )
            assert "Inbox (current observation)" in step.content
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=('<function_calls><invoke name="wait"></invoke></function_calls>'),
                )
            )

    phone = {"packageName": "com.google.android.gm", "activityName": "Inbox"}
    turn = _wait_turn(
        "Find order", ScreenView(formatted_text="Inbox (current observation)", phone_state=phone)
    )
    before = StepSnapshot(ui=ScreenView(formatted_text="Previous inbox", phone_state=phone))
    turn.state.actions = [
        ActionRecord(
            step=step,
            action=Action("wait", {}, "tool"),
            call_id=str(step),
            ok=True,
            summary="Waited",
            before=before,
            screen_changed=True,
        )
        for step in (1, 2)
    ]
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        assert (await turn.select(Chat("off"))).calls[0].tool_name == "wait"
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["responses", "anthropic", "gemini"])
async def test_llm_replays_text_turns_without_images_or_unmatched_native_calls(image, api):
    requests = []

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return True

        @property
        def native_tool_api(self) -> NativeToolAPI:
            return api

        async def _achat(self, messages, **kwargs):
            requests.append(messages)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[
                        TextBlock(text=f"Thought {len(requests)}"),
                        ToolCallBlock(tool_name="wait", tool_call_id="provider-id", tool_kwargs={}),
                    ],
                )
            )

    turn = await _visual_turn(image, "Find order", native_names={"wait"})
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        for step in (1, 2, 3):
            turn.state.repair = f"Screen hint {step}"
            selection = await turn.select(Chat())
            assert selection.chat_turn is not None
            await LlamaIndexPromptMemory(turn.memory).commit(
                selection.chat_turn, enforce_budget=False
            )
        stored = await turn.memory.aget_all()
        assert [msg.role for msg in stored] == ["user", "assistant"] * 3
        assert [msg.content for msg in stored[1::2]] == [
            "Thought 1\nwait({})",
            "Thought 2\nwait({})",
            "Thought 3\nwait({})",
        ]
        assert all("Screen hint" not in msg.content for msg in stored[::2])
        assert all(isinstance(block, TextBlock) for msg in stored for block in msg.blocks)

        system, user1, assistant1, user2, assistant2, current = requests[2]
        assert "<goal>" in user2.content and "Find order" in user2.content
        assert "Screen hint 3" in current.content
        assert "Screen hint" not in user1.content + user2.content
        assert isinstance(current.blocks[-1], ImageBlock)
        assert all(isinstance(block, TextBlock) for msg in requests[2][:-1] for block in msg.blocks)
        for message in (assistant1, assistant2):
            expected = message.content
            assert to_openai_message_dict(message) == {"role": "assistant", "content": expected}
            assert to_openai_responses_message_dict(message) == {
                "role": "assistant",
                "content": expected,
            }
        anthropic, _ = messages_to_anthropic_messages(requests[2])
        assert anthropic[1]["content"] == [{"type": "text", "text": "Thought 1\nwait({})"}]
        _, gemini, uploads = await prepare_chat_params("gemini-2.5-flash", requests[2], "inline")
        assert not uploads
        assert gemini["history"][1].role == "model"
        assert gemini["history"][1].parts[0].text == "Thought 1\nwait({})"
        assert system.role == "system"
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("vision", ["on", "off"])
async def test_chat_completions_replays_calls_and_matching_receipts(image, vision):
    @tool
    async def note(text: str) -> None:
        """Record a note."""

    requests = []
    wait = ToolCallBlock(tool_name="wait", tool_call_id="provider-id", tool_kwargs={})
    responses = iter(
        [
            [TextBlock(text="Check the screen."), wait],
            [
                TextBlock(text="Keep the label."),
                wait,
                ToolCallBlock(
                    tool_name="note", tool_call_id="provider-note", tool_kwargs={"text": "Orders"}
                ),
            ],
            [wait],
            [wait],
        ]
    )

    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self) -> bool:
            return True

        @property
        def native_tool_api(self) -> NativeToolAPI:
            return "chat_completions"

        async def _achat(self, messages, **kwargs):
            requests.append(messages)
            return ChatResponse(message=ChatMessage(role="assistant", blocks=next(responses)))

    turn = await _visual_turn(image, "Find order", native_names={"wait"})
    turn.registry = turn.registry.with_tools([note])
    turn.memory = RunMemory.for_executor(MobileConfig(), "android")
    selector = Chat(vision)
    prompt = LlamaIndexPromptMemory(turn.memory)
    try:
        for step in (1, 2, 3):
            turn.state.repair = f"Screen hint {step}"
            selection = await turn.select(selector)
            assert selection.chat_turn is not None
            await prompt.commit(selection.chat_turn, enforce_budget=True)
        await turn.select(selector)

        stored = await turn.memory.aget_all()
        assert all(not isinstance(block, ImageBlock) for msg in stored for block in msg.blocks)
        history = [to_openai_message_dict(message) for message in requests[3][1:-1]]
        assert [msg["role"] for msg in history] == [
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
            "tool",
            "tool",
            "user",
            "assistant",
            "tool",
        ]
        assert all("Screen hint" not in history[i]["content"] for i in (0, 3, 7))
        assert all("Find order" in history[i]["content"] for i in (0, 3, 7))
        assert [history[i]["content"] for i in (1, 4, 8)] == [
            "Check the screen.",
            "Keep the label.",
            None,
        ]
        assert [len(history[i]["tool_calls"]) for i in (1, 4, 8)] == [1, 2, 1]
        calls = [call for i in (1, 4, 8) for call in history[i]["tool_calls"]]
        assert [call["type"] for call in calls] == ["function"] * 4
        assert [call["function"]["name"] for call in calls] == ["wait", "wait", "note", "wait"]
        assert [json.loads(call["function"]["arguments"]) for call in calls] == [
            {},
            {},
            {"text": "Orders"},
            {},
        ]
        ids = [call["id"] for call in calls]
        assert all(ids)
        assert len(set(ids)) == 4
        assert set(ids).isdisjoint({"provider-id", "provider-note"})
        for i, call_id in zip((2, 5, 6, 9), ids, strict=True):
            assert history[i] == {
                "role": "tool",
                "content": "Call recorded. The next message shows the current screen.",
                "tool_call_id": call_id,
            }
    finally:
        await turn.memory.aclose()


@pytest.mark.anyio
async def test_llm_keeps_native_media_from_configured_memory():
    audio = AudioBlock(url="https://example.test/recording.wav")

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert messages[-1].content.startswith("Reference audio\n")
            assert messages[-1].blocks[-1] == audio
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content='<function_calls><invoke name="wait"></invoke></function_calls>',
                )
            )

    turn = _wait_turn()
    turn.memory.aget.return_value = [
        ChatMessage(role="user", blocks=[TextBlock(text="Reference audio"), audio])
    ]
    assert (await turn.select(Chat("on"))).calls[0].tool_name == "wait"


@pytest.mark.anyio
async def test_llm_chat_history_contains_selected_tool_arguments():
    declared = "fake-declared-secret"

    @tool
    async def write_private(text: str) -> None:
        """Write a private value."""

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"Using {declared}. <function_calls>"
                        f'<invoke name="write_private"><parameter name="text">{declared}'
                        "</parameter></invoke></function_calls>"
                    ),
                )
            )

    turn = _wait_turn()
    turn.registry = turn.registry.with_tools([write_private])
    turn.state.repair = f"Never retain {declared}"
    memory = RunMemory.for_executor(MobileConfig(), "android")
    turn.memory = memory
    try:
        selected = await turn.select(Chat("off"))
        assert selected.calls[0].tool_kwargs == {"text": declared}
        assert await memory.aget_all() == []
        assert selected.chat_turn is not None
        assert declared in selected.chat_turn.assistant
        assert declared not in selected.chat_turn.user
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_vault_selection_preserves_other_calls_in_chat_history():
    marker = "fake-unrecognized-sensitive-value"
    ui = ScreenView(formatted_text=marker)
    device = fake_device()
    name, parameter = "credential_type_field", "text"
    extensions = (await DictCredentials({"work": "fake-vault-secret"}).get("/work"),)
    typed = f'<invoke name="type"><parameter name="{parameter}">{marker}</parameter></invoke>'
    calls = f'<invoke name="{name}"><parameter name="id">/work</parameter><parameter name="field">password</parameter></invoke>{typed}'
    owner = Operator(tools=extensions)
    owner.preflight(device)
    registry = prepare_tools(device, (), ToolsConfig(), operator=owner, native_names={"type"})
    turn = Turn(device=device, registry=registry, snapshot=StepSnapshot(ui=ui))

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=f"Saw {marker}. <function_calls>{calls}</function_calls>",
                )
            )

    memory = RunMemory.for_executor(MobileConfig(), "android")
    turn.memory = memory
    try:
        selection = await turn.select(Chat("off"))
        assert selection.calls[-1].tool_kwargs == {parameter: marker}
        assert selection.chat_turn is not None
        assert marker in selection.chat_turn.user
        assert marker in selection.chat_turn.assistant
        assert name in selection.chat_turn.assistant
    finally:
        await memory.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "token_limit,turn_kwargs,expected",
    [
        pytest.param(20, {}, ["screen 2", "thought 2", "screen 3", "thought 3"], id="text"),
        pytest.param(
            62,
            {
                "calls": (
                    SelectedCall(
                        tool_name="note",
                        tool_id="provider-id",
                        tool_kwargs={"text": "one two three four five six seven eight nine ten"},
                    ),
                ),
            },
            [
                "screen 3",
                "thought 3",
                "Call recorded. The next message shows the current screen.",
            ],
            id="native",
        ),
    ],
)
async def test_chat_history_evicts_oldest_turns_using_configured_token_share(
    token_limit, turn_kwargs, expected
):
    config = MobileConfig(
        memory=MemoryConfig.model_validate(
            {
                "token_limit": token_limit,
                "chat_history_ratio": 0.45,
                "executor": {"blocks": []},
            }
        )
    )
    memory = RunMemory.for_executor(config, "android")
    memory.tokenizer_fn = str.split
    memory.token_flush_size = 1
    prompt = LlamaIndexPromptMemory(memory)
    try:
        for step in (1, 2, 3):
            await prompt.commit(
                ChatTurn(user=f"screen {step}", assistant=f"thought {step}", **turn_kwargs),
                enforce_budget=True,
            )
        assert [msg.content for msg in await memory.aget()] == expected
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_oversized_screen_keeps_the_thought():
    memory = RunMemory.for_executor(MobileConfig(memory={"token_limit": 100}), "android")
    try:
        await LlamaIndexPromptMemory(memory).commit(
            ChatTurn(user=" row" * 100, assistant="Order total is $42."), enforce_budget=True
        )
        assert [msg.content for msg in await memory.aget_all()] == [
            "Earlier screen omitted.",
            "Order total is $42.",
        ]
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_small_budget_keeps_thoughts_before_recent_screens():
    turn = _wait_turn()
    memory = RunMemory.for_executor(MobileConfig(memory={"token_limit": 14_000}), "android")
    prompt = LlamaIndexPromptMemory(memory)
    try:
        for step in range(1, 21):
            screen = "\n".join(
                f'{row}. TextView "Order {step}-{row} pending" android:id/order_label '
                f"bounds=[10,{row}][600,{row + 1}] isChecked=false isEnabled=true isClickable=true"
                for row in range(110)
            )
            await prompt.commit(
                ChatTurn(user=screen, assistant=f"Thought {step}"), enforce_budget=True
            )
        history = await prompt.read(turn.ctx, selector="llm")
        assert [msg.content for msg in history if msg.role == "assistant"] == [
            f"Thought {step}" for step in range(1, 21)
        ]
        assert "Order 20-0 pending" in history[-3].content
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_decision_reads_only_current_blocks_after_stored_turns():
    turn = _wait_turn("Current goal")
    memory = RunMemory.for_executor(MobileConfig(), "android")
    prompt = LlamaIndexPromptMemory(memory)
    try:
        for step in (1, 2, 3):
            user = f"<memory>\n<goal>\nOld {step}\n</goal>\n</memory>\nScreen {step}"
            await prompt.commit(
                ChatTurn(user=user, assistant=f"Thought {step}"), enforce_budget=True
            )
        history = await prompt.read(turn.ctx, selector="jev")
        assert [msg.content for msg in history[:-1]] == [
            "Screen 1",
            "Thought 1",
            "Screen 2",
            "Thought 2",
            "Screen 3",
            "Thought 3",
        ]
        assert history[-1].content.count("<goal>") == 1
        assert "Current goal" in history[-1].content
    finally:
        await memory.aclose()


@pytest.mark.anyio
async def test_chat_history_admission_counts_native_call_arguments():
    config = MobileConfig(
        memory=MemoryConfig.model_validate(
            {"token_limit": 30, "chat_history_ratio": 0.5, "executor": {"blocks": []}}
        )
    )
    memory = RunMemory.for_executor(config, "android")
    memory.tokenizer_fn = str.split
    try:
        await LlamaIndexPromptMemory(memory).commit(
            ChatTurn(
                user="screen",
                assistant="thought",
                calls=(
                    SelectedCall(
                        tool_name="note",
                        tool_id="provider-id",
                        tool_kwargs={"text": "one two three four five six seven eight nine ten"},
                    ),
                ),
            ),
            enforce_budget=True,
        )
        assert await memory.aget_all() == []
    finally:
        await memory.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "thought,expected",
    [
        ("Save the label.", 'Save the label.\nnote({"text": "Café"})'),
        ("", 'note({"text": "Café"})'),
    ],
)
async def test_jev_reads_native_turn_as_thought_and_call_text(thought, expected):
    turn = _wait_turn()
    memory = RunMemory.for_executor(
        MobileConfig(memory=MemoryConfig.model_validate({"executor": {"blocks": []}})), "android"
    )
    prompt = LlamaIndexPromptMemory(memory)
    try:
        await prompt.commit(
            ChatTurn(
                user="Find the label.",
                assistant=thought,
                calls=(
                    SelectedCall(
                        tool_name="note",
                        tool_id="provider-id",
                        tool_kwargs={"text": "Café"},
                    ),
                ),
            ),
            enforce_budget=True,
        )
        history = await prompt.read(turn.ctx, vision=False, selector="jev")
        assert [(msg.role, msg.content) for msg in history] == [
            ("user", "Find the label."),
            ("assistant", expected),
        ]
    finally:
        await memory.aclose()


@pytest.mark.parametrize(
    "vision,has_tree,has_image", [("off", True, False), ("on", True, True), ("only", False, True)]
)
@pytest.mark.anyio
async def test_jev_builds_request_from_observation_registry_and_memory(
    vision, has_tree, has_image, image
):
    class Model:
        max_options = None
        locates_points = True

        async def decide(self, request):
            assert (request.state is not None) is has_tree
            assert (request.screenshot is not None) is has_image
            if has_image:
                assert Image.open(BytesIO(request.screenshot)).size == (100, 200)
            assert request.goal == "Use battery"
            assert request.memory == "checked settings"
            assert "retry here" in request.previous_action
            assert "63" in request.previous_action
            assert ("tap_element" in request.registry) is has_tree
            assert ("tap" in request.registry) is has_image
            return Decision(
                option_index=next(
                    i for i, option in enumerate(request.options) if option.action.name == "wait"
                )
            )

    turn = await _visual_turn(image, "Use battery")
    turn.state.repair = "retry here"
    turn.state.current.device_context = [
        ContextItem(source="battery", kind="status", data={"level": 63})
    ]
    turn.memory.aget.return_value = [
        ChatMessage(
            role="user",
            blocks=[
                TextBlock(text="checked settings"),
                ImageBlock(image=image),
            ],
        )
    ]
    result = await turn.select(DecisionSelector(Model(), vision=vision))
    turn.memory.aget.assert_awaited_once_with(state=turn.state)
    assert result.calls[0].tool_name == "wait"


@pytest.mark.parametrize(
    "vision,tool,has_image",
    [("off", "tap_element", False), ("on", "tap_element", True), ("only", "tap", True)],
)
@pytest.mark.anyio
async def test_llm_uses_vision_specific_inputs_and_tools(vision, tool, has_image, image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert any(isinstance(block, ImageBlock) for block in messages[-1].blocks) is has_image
            assert ("screen" in messages[-1].content) is (vision != "only") or has_image
            assert messages[-1].content.startswith("checked settings\n")
            assert [message.role for message in messages] == ["system", "user"]
            assert "retry here" in messages[-1].content
            assert "63" in messages[-1].content
            assert sum(isinstance(block, ImageBlock) for block in messages[-1].blocks) == (
                2 if has_image else 0
            )
            args = (
                '<parameter name="index">1</parameter>'
                if tool == "tap_element"
                else '<parameter name="x">20</parameter><parameter name="y">40</parameter>'
            )
            text = f'<function_calls><invoke name="{tool}">{args}</invoke></function_calls>'
            return ChatResponse(message=ChatMessage(role="assistant", content=text))

    turn = await _visual_turn(image)
    turn.state.repair = "retry here"
    turn.state.current.device_context = [
        ContextItem(source="battery", kind="status", data={"level": 63})
    ]
    turn.memory.aget.return_value = [
        ChatMessage(
            role="user",
            blocks=[
                TextBlock(text="checked settings"),
                ImageBlock(image=image),
            ],
        )
    ]
    result = await turn.select(Chat(vision))
    turn.memory.aget.assert_awaited_once_with(state=turn.state)
    assert result.calls[0].tool_name == tool


@pytest.mark.anyio
@pytest.mark.parametrize(
    "native_names, normalized, max_side, expected, size",
    [
        pytest.param(
            {"tap_element"}, True, None, {"tap_element"}, "100x200", id="normalized-index-only"
        ),
        pytest.param(
            {"tap_element"}, False, 100, {"tap_element"}, "50x100", id="resized-index-only"
        ),
        pytest.param(
            {"tap", "tap_element"},
            True,
            None,
            {"tap", "tap_element"},
            "100x200",
            id="normalized-both",
        ),
        pytest.param({"tap_element"}, False, None, {"tap_element"}, "100x200", id="index-only"),
        pytest.param(
            {"tap", "tap_element"}, False, None, {"tap", "tap_element"}, "100x200", id="both"
        ),
    ],
)
async def test_screen_guidance_matches_offered_tools(
    image, native_names, normalized, max_side, expected, size
):
    class Chat(LLMSelector):
        def __init__(self):
            super().__init__()
            self._image_limits = Capabilities(normalized_coords=normalized, max_image_side=max_side)

        @property
        def supports_native_tool_calls(self):
            return True

        async def _achat(self, messages, **kwargs):
            offered = {tool.metadata.get_name() for tool in kwargs["tools"]}
            assert offered == {*expected, "complete"}
            screen = messages[-1].content
            assert f"The screenshot is {size}." in screen
            assert "1. EditText" in screen
            if normalized or max_side:
                assert "(10,20,30,40)" not in screen
                assert "labeled coordinate grid" not in screen
            assert ("For coordinate tools," in screen) is ("tap" in expected)
            assert ("Use element indices for indexed tools." in screen) is (
                "tap_element" in expected
            )
            if "tap" in expected:
                assert (
                    "use 0–1000 on each axis" if normalized else "use pixels in this image"
                ) in screen
            return None

    turn = await _visual_turn(image, native_names=native_names)
    await turn.select(Chat())


@pytest.mark.anyio
@pytest.mark.parametrize("api", ["responses", "chat_completions", "anthropic", "gemini"])
async def test_native_requests_keep_system_text_and_prior_image_in_supported_roles(api, image):
    class Chat(LLMSelector):
        @property
        def supports_native_tool_calls(self) -> bool:
            return True

        @property
        def native_tool_api(self) -> NativeToolAPI:
            return api

        async def _achat(self, messages, **kwargs):
            system, memory, step = messages
            assert [message.role for message in messages] == ["system", "user", "user"]
            assert "previous action" in system.content
            assert all(isinstance(block, TextBlock) for block in system.blocks)
            assert memory.blocks == [previous_image]
            assert step.content and any(isinstance(block, ImageBlock) for block in step.blocks)
            assert kwargs["tool_required"] is (api == "responses")
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    blocks=[
                        ToolCallBlock(tool_name="wait", tool_call_id="reply", tool_kwargs={}),
                    ],
                )
            )

    previous_image = ImageBlock(image=image)
    turn = await _visual_turn(image, native_names={"wait"})
    turn.memory.aget.return_value = [
        ChatMessage(
            role="system",
            blocks=[
                TextBlock(text="previous action"),
                previous_image,
            ],
        )
    ]
    assert (await turn.select(Chat())).calls[0].tool_name == "wait"


@pytest.mark.anyio
async def test_llm_rejects_tool_excluded_by_vision(image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            reply = '<function_calls><invoke name="tap"><parameter name="x">20</parameter><parameter name="y">40</parameter></invoke></function_calls>'
            return ChatResponse(message=ChatMessage(role="assistant", content=reply))

    with pytest.raises(InvalidResponse):
        turn = await _visual_turn(image, native_names={"tap"})
        await turn.select(Chat("off"))


def test_typesafe_image_limits_and_coverage(image):
    data, coverage = prepare_image(image, DecisionConfig())
    with Image.open(BytesIO(data)) as padded:
        assert padded.width >= 280
        assert padded.height >= 280
    assert 0 < coverage[0] <= 1 and 0 < coverage[1] <= 1


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["llm", "jev"])
@pytest.mark.parametrize("level", ["DEBUG", "INFO"])
async def test_selector_reports_only_debug_memory(kind, level, caplog):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            return None

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            return None

    class DiagnosticMemory:
        memory_blocks = [type("Goal", (), {"name": "goal"})()]
        token_limit = 24000
        estimated = False

        async def aget(self, **kwargs):
            return history

        def _estimate_token_count(self, messages):
            self.estimated = True
            return 1900

    history = DEFAULT_MEMORY_BLOCKS_TEMPLATE.format_messages(
        memory_blocks=[("goal", [TextBlock(text="Find order\nfull block second line")])]
    )
    caplog.set_level(level, logger="mobilerun_agents.agent.logs.console")
    turn = _wait_turn()
    turn.memory = DiagnosticMemory()
    await turn.select(Chat("off") if kind == "llm" else DecisionSelector(Model(), vision="off"))
    details = [e for e in turn.events if isinstance(e, Detail) and e.section == "memory"]
    if level == "INFO":
        assert not details
        assert not turn.memory.estimated
        return

    (detail,) = details
    assert "Find order\nfull block second line" in detail.text
    console = ConsoleLog()
    console.event(Observed(step=31))
    console.event(detail)
    (compact,) = [message for message in caplog.messages if "memory: " in message]
    assert "1.9k/24k tokens · blocks: goal(2 lines)" in compact
    assert len(compact.splitlines()) <= 6
    assert "goal: Find order" in compact
    assert "full block second line" not in compact
    assert "msgs" not in compact


@pytest.mark.anyio
@pytest.mark.parametrize("selector_kind", ["llm", "decision"])
async def test_lazy_vision_replaces_tree_and_bound_snapshot_before_selection(image, selector_kind):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert "Second" in messages[-1].content and "First" not in messages[-1].content
            assert any(type(block) is ImageBlock for block in messages[-1].blocks)
            return None

    class Model:
        max_options = None
        locates_points = False

        async def decide(self, request):
            assert (
                "Second" in request.state.formatted_text
                and "First" not in request.state.formatted_text
            )
            assert Image.open(BytesIO(request.screenshot)).size == (100, 200)
            return None

    driver = FakeDriver(screenshot_bytes=image)
    async with fake_device(driver=driver) as device:
        row = driver.ui_tree["a11y_tree"][0]
        row["text"] = "First"
        first = await device.observe(screenshot=False)
        row["text"] = "Second"
        second = await device.observe(screenshot=True)
        device.state_provider = ScriptedStateProvider(first, second)
        screen = StepScreen(ScreenProvider(device).observe)
        snapshot = await screen.observe(screenshot=False)
        registry = prepare_tools(
            device, (), ToolsConfig(), screen=screen, native_names=NATIVE_NAMES
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        await turn.select(Chat() if selector_kind == "llm" else DecisionSelector(Model()))
        assert "Second" in turn.state.current.ui.formatted_text
        assert screen.current(turn.state.current) is not None
        assert screen.current(snapshot) is None


@pytest.mark.anyio
@pytest.mark.parametrize("normalized,model_x,model_y", [(False, 20, 40), (True, 200, 200)])
async def test_llm_can_use_bound_tree_coordinates_when_screenshot_is_unavailable(
    normalized, model_x, model_y
):
    from mobilerun.core.operator.bindings import observation_callback
    from mobilerun.core.screen import ScreenOptions

    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert all(type(block) is not ImageBlock for block in messages[-1].blocks)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f'<function_calls><invoke name="tap"><parameter name="x">{model_x}</parameter>'
                        f'<parameter name="y">{model_y}</parameter></invoke></function_calls>'
                    ),
                )
            )

    driver = FakeDriver(supported={"tap", "get_ui_tree"})
    async with fake_device(driver=driver) as device:
        screen = StepScreen(
            observation_callback(device, options=ScreenOptions(normalized=normalized))
        )
        snapshot = await screen.observe(screenshot=False)
        registry = prepare_tools(
            device, (), ToolsConfig(), screen=screen, native_names=NATIVE_NAMES
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        [call] = (await turn.select(Chat())).calls
        assert call.tool_kwargs == {"x": 20, "y": 40}


@pytest.mark.anyio
async def test_llm_excludes_native_coordinates_without_input_extent(image):
    class Chat(LLMSelector):
        async def _achat(self, messages, **kwargs):
            assert any(type(block) is ImageBlock for block in messages[-1].blocks)
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        '<function_calls><invoke name="tap"><parameter name="x">10</parameter>'
                        '<parameter name="y">20</parameter></invoke></function_calls>'
                    ),
                )
            )

    driver = FakeDriver(screenshot_bytes=image)
    async with fake_device(driver=driver) as device:
        captured = await device.observe(screenshot=True)
        no_extent = replace(captured, geometry=ScreenGeometry((100, 200), None))
        device.state_provider = ScriptedStateProvider(no_extent)
        screen = StepScreen(ScreenProvider(device).observe)
        snapshot = await screen.observe(screenshot=True)
        assert snapshot.ui.geometry.input_size is None
        registry = prepare_tools(
            device, (), ToolsConfig(), screen=screen, native_names=NATIVE_NAMES
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        with pytest.raises(InvalidResponse):
            await turn.select(Chat())
