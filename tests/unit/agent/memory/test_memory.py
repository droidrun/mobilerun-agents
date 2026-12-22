import asyncio
import socket
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from llama_index.core.base.llms.types import ImageBlock
from llama_index.core.llms import ChatMessage
from llama_index.core.memory import InsertMethod, StaticMemoryBlock
from llama_index.core.tools import ToolSelection
from mobilerun.addons.plugins import load_entry as framework_load_entry
from mobilerun.errors import PluginAPIVersionError
from mobilerun.models.screen import Fingerprint, ProjectedElement, ScreenView
from mobilerun_core import Action
from sqlalchemy.ext.asyncio import AsyncEngine

from mobilerun_agents.agent.memory.block_prompt import BlockPrompt
from mobilerun_agents.agent.memory.blocks.app_cards import AppCardBlock
from mobilerun_agents.agent.memory.blocks.goal import GoalBlock
from mobilerun_agents.agent.memory.blocks.history import HistoryBlock
from mobilerun_agents.agent.memory.blocks.last_step import LastStepBlock
from mobilerun_agents.agent.memory.helpers.engine import private_engine
from mobilerun_agents.agent.memory.memory import RunMemory
from mobilerun_agents.agent.tools import tool
from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.models.agent.context import ContextItem
from mobilerun_agents.models.config import MobileConfig
from mobilerun_agents.models.workflows.state import ActionRecord, AgentState, PlanningState
from mobilerun_agents.models.workflows.step import StepSnapshot
from mobilerun_agents.utils.llama_index.memory import read_memory
from tests.unit.agent.action_selector.fixtures import Store
from tests.unit.device_fixtures import fake_device


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("memory tests cannot open network connections")

    for method in ("connect", "connect_ex", "bind"):
        monkeypatch.setattr(socket.socket, method, blocked)


@pytest.fixture
def snapshot():
    return StepSnapshot(
        ui=ScreenView(phone_state={"packageName": "mail", "activityName": "Inbox"}),
        device_context=[ContextItem(source="battery", kind="status", data={"level": 63})],
    )


def test_state_block_requires_state_and_renders_it():
    from mobilerun_agents.agent.memory.blocks import StateBlock

    class GoalBlock(StateBlock[AgentState, str]):
        async def render(self, state: AgentState) -> str:
            return state.goal

    async def check():
        block = GoalBlock(name="goal")
        assert not block.accept_short_term_memory
        with pytest.raises(TypeError, match="requires.*state"):
            await block.aget()
        assert await block.aget(state=AgentState(goal="Find order")) == "Find order"

    asyncio.run(check())


def test_read_memory_renders_the_latest_persisted_state():

    async def check():
        first = AgentState(goal="Find order")
        second = AgentState(goal="Find receipt")
        ctx = SimpleNamespace(
            store=SimpleNamespace(get_state=AsyncMock(side_effect=[first, second]))
        )
        memory = RunMemory.for_executor(MobileConfig(), "android")
        try:
            assert "Find order" in (await read_memory(memory, ctx))[0].content
            messages = await read_memory(memory, ctx)
            assert "Find receipt" in messages[0].content and "Find order" not in messages[0].content
        finally:
            await memory.aclose()

    asyncio.run(check())


@pytest.mark.anyio
async def test_executor_setup_builds_pinned_static_memory():
    memory = RunMemory.for_executor(MobileConfig(), "android")
    try:
        setup = memory.memory_blocks[0]
        assert (setup.name, setup.priority) == ("setup", 0)
        assert (await setup.aget())[0].text.startswith("You are the executor.")
    finally:
        await memory.aclose()


def test_goal_renders_planning_state_and_last_step_is_empty_before_acting():
    assert asyncio.run(GoalBlock().render(PlanningState(goal="Find order", notes=["Pending"]))) == (
        "Goal: Find order\nPending"
    )
    assert asyncio.run(LastStepBlock().render(AgentState())) == []


def test_history_window_groups_calls_and_truncates_oldest_first(snapshot):
    async def check():
        snapshot.ui = snapshot.ui.model_copy(
            update={
                "elements": (
                    ProjectedElement(index=19, label="Search on eBay", class_name="Button"),
                )
            }
        )
        actions = [
            ActionRecord(
                step=step,
                action=Action(name, {"index": 19}, "tool"),
                call_id=str(step),
                ok=ok,
                summary="not the compact label",
                before=snapshot,
                screen_changed=True,
            )
            for step, name, ok in [
                (1, "open", True),
                (2, "swipe", True),
                (3, "tap_element", True),
                (3, "wait", False),
                (4, "complete", True),
            ]
        ]
        block = HistoryBlock(steps=2)
        text = await block.render(AgentState(actions=actions))
        older, newer = text.splitlines()
        assert older.startswith("2 · swipe")
        assert (
            newer
            == '3 · tap_element [19] Button "Search on eBay" ✓: not the compact label · wait [19] Button "Search on eBay" ✗: not the compact label · screen changed'
        )
        assert await block.atruncate(text, 1) == newer
        assert await block.atruncate(text, 1000) == ""

    asyncio.run(check())


def test_executor_config_and_last_step_content(snapshot, tmp_path):
    async def check():
        config = MobileConfig(
            memory={
                "executor": {
                    "blocks": ["setup", "last_step", "goal"],
                    "options": {"last_step": {"screenshot": False}},
                }
            }
        )
        memory = RunMemory.for_executor(config, "android")
        snapshot.ui = snapshot.ui.model_copy(
            update={
                "phone_state": {**snapshot.ui.phone_state, "keyboardVisible": True},
                "elements": (ProjectedElement(index=19, hint="Search"),),
                "focused_index": 19,
            }
        )
        after = StepSnapshot(
            ui=ScreenView(
                phone_state={
                    "packageName": "browser",
                    "activityName": "Results",
                    "keyboardVisible": False,
                },
            )
        )
        actions = [
            ActionRecord(
                step=step,
                action=Action(name, {"index": 19}, "tool"),
                call_id=name,
                ok=ok,
                summary=summary,
                thought="Find the order",
                before=snapshot,
                screen_changed=True,
            )
            for step, name, ok, summary in [
                (1, "open", True, "Old result"),
                (2, "tap_element", True, "Opened results"),
                (2, "wait", False, "Timed out"),
            ]
        ]
        ctx = SimpleNamespace(
            store=SimpleNamespace(
                get_state=AsyncMock(
                    return_value=AgentState(
                        goal="Find order",
                        notes=["Order is pending"],
                        current=after,
                        actions=actions,
                    )
                )
            )
        )
        try:
            assert [block.name for block in memory.memory_blocks] == ["setup", "last_step", "goal"]
            (message,) = await read_memory(memory, ctx)
            text = message.content
            assert [text.index(f"<{name}>") for name in ("setup", "last_step", "goal")] == sorted(
                text.index(f"<{name}>") for name in ("setup", "last_step", "goal")
            )
            for part in (
                'tap_element({"index": 19})',
                "ok=true",
                "ok=false",
                "Opened results",
                "Timed out",
                "Find the order",
                "mail",
                "Inbox",
                "browser",
                "Results",
                "Search",
                "true → false",
                "Screen changed: true",
                "Order is pending",
            ):
                assert part in text
            assert "Old result" not in text and "<history>" not in text
            assert all(not isinstance(block, ImageBlock) for block in message.blocks)
            assert not list(tmp_path.rglob("*.png"))
        finally:
            await memory.aclose()

    asyncio.run(check())


def test_shared_engine_keeps_sessions_separate_and_is_caller_owned():
    async def check():
        engine = private_engine()
        try:
            config = MobileConfig()
            first = RunMemory.for_executor(
                config, "android", async_engine=engine, session_id="first"
            )
            second = RunMemory.for_executor(
                config, "android", async_engine=engine, session_id="second"
            )
            assert (first.session_id, second.session_id) == ("first", "second")
            await first.aput(ChatMessage(role="user", content="first only"))
            await second.aput(ChatMessage(role="user", content="second only"))
            assert [m.content for m in await first.aget_all()] == ["first only"]
            await first.aclose()
            assert [m.content for m in await second.aget_all()] == ["second only"]
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_repeat_uses_the_matching_snapshot_when_two_actions_share_a_step(snapshot):
    snapshot.ui = snapshot.ui.model_copy(
        update={"elements": (ProjectedElement(index=3, label="first"),)}
    )
    snapshot.fingerprint = Fingerprint(app="mail", activity="Inbox", elements=())
    other = StepSnapshot(
        ui=ScreenView(
            elements=(ProjectedElement(index=4),),
            phone_state={"packageName": "mail", "activityName": "Sent"},
        ),
        fingerprint=Fingerprint(app="mail", activity="Sent", elements=()),
    )
    calls = [
        ToolSelection(tool_id=str(i), tool_name=name, tool_kwargs={"index": i})
        for i, name in [(3, "tap"), (4, "long_press")]
    ]
    actions = [
        ActionRecord(
            step=1,
            action=Action(call.tool_name, call.tool_kwargs, "tool"),
            call_id=call.tool_id,
            ok=True,
            summary="ok",
            before=before,
        )
        for call, before in zip(calls, (snapshot, other), strict=True)
    ]
    state = AgentState(current=snapshot, actions=actions)

    async def check():
        memory = RunMemory.for_executor(
            MobileConfig(memory={"executor": {"blocks": ["history"]}}), "android"
        )
        try:
            for current, expected in [(snapshot, "tap"), (other, "long_press")]:
                state.current = current
                messages = await memory.aget(state=state)
                hints = "\n".join(m.content or "" for m in messages)
                (hint,) = [line for line in hints.splitlines() if "Last action here:" in line]
                assert f"Last action here: {expected}" in hint
        finally:
            await memory.aclose()

    asyncio.run(check())


@pytest.mark.parametrize(
    ("platform", "executor", "expected"),
    [
        ("android", None, True),
        ("ios", None, True),
        ("web", None, False),
        ("android", {"blocks": ["setup"]}, False),
    ],
)
def test_app_cards_follow_executor_block_list_on_supported_platforms(platform, executor, expected):
    config = MobileConfig(memory={"executor": executor} if executor else {})
    memory = RunMemory.for_executor(config, platform)
    assert any(block.name == "app_cards" for block in memory.memory_blocks) is expected
    asyncio.run(memory.aclose())


@pytest.mark.parametrize("method", list(InsertMethod))
def test_blocks_render_notes_but_not_current_device_context(snapshot, method):
    state = AgentState(goal="Find order", notes=["Order is pending"], current=snapshot)
    memory = RunMemory.for_executor(MobileConfig(memory={"insert_method": method}), "android")

    async def check():
        try:
            result = await memory.aget(state=state)
            text = result[0].content
            assert result[0].role.value == method.value
            assert "Find order" in text and "battery" not in text
            assert text.count("Order is pending") == 1
            state.notes.clear()
            assert "Order is pending" not in (await memory.aget(state=state))[0].content
            assert await memory.aget_all() == []
        finally:
            await memory.aclose()

    asyncio.run(check())


def test_executor_first_turn_renders_pinned_memory_under_token_pressure():
    async def check():
        memory = RunMemory.for_executor(MobileConfig(memory={"token_limit": 1}), "android")
        try:
            (message,) = await memory.aget(state=AgentState(goal="Find order"))
            assert "Goal: Find order" in message.content
            assert "<history>" not in message.content
        finally:
            await memory.aclose()

    asyncio.run(check())


def test_history_keeps_arguments_and_compact_lookup_result(snapshot):
    async def check():
        prefix = "Tracking number: 123. " + "a" * 92
        calls = [
            (
                "lookup",
                {"query": "order", "account": "private-recipient"},
                prefix + "private-recipient" + "unneeded tail",
            ),
            ("wait", {}, "Waited"),
        ]
        state = AgentState(
            actions=[
                ActionRecord(
                    step=step,
                    action=Action(name, args, "tool"),
                    call_id=str(step),
                    ok=True,
                    summary=summary,
                    before=snapshot,
                )
                for step, (name, args, summary) in enumerate(calls, 1)
            ]
        )
        memory = RunMemory.for_executor(
            MobileConfig(memory={"executor": {"blocks": ["history"]}}), "android"
        )
        try:
            (message,) = await memory.aget(state=state)
            assert '{"query":"order","account":"private-recipient"}' in message.content
            assert f"{prefix}privat · screen change unknown\n" in message.content
            assert "unneeded tail" not in message.content
        finally:
            await memory.aclose()

    asyncio.run(check())


def test_executor_truncates_app_cards_before_action_history(snapshot):
    async def check():
        snapshot.ui.phone_state["packageName"] = "com.google.android.gm"
        state = AgentState(
            current=snapshot,
            actions=[
                ActionRecord(
                    step=step,
                    action=Action("wait", {}, "tool"),
                    call_id=str(step),
                    ok=True,
                    summary="Waited",
                    before=snapshot,
                )
                for step in (1, 2)
            ],
        )
        memory = RunMemory.for_executor(
            MobileConfig(
                memory={"token_limit": 300, "executor": {"blocks": ["history", "app_cards"]}}
            ),
            "android",
        )
        try:
            (message,) = await memory.aget(state=state)
            assert "<app_cards>" not in message.content
            assert "1 · wait" in message.content
        finally:
            await memory.aclose()

    asyncio.run(check())


def test_local_card_mapping_cannot_escape_platform_folder(snapshot, tmp_path):
    folder = tmp_path / "android"
    folder.mkdir()
    (tmp_path / "outside.md").write_text("private")
    (folder / "app_cards.json").write_text('{"mail":"../outside.md"}')
    block = AppCardBlock(platform="android", cards_dir=tmp_path)
    assert asyncio.run(block.aget(state=AgentState(current=snapshot))) == ""


def test_local_card_ignores_non_string_package_name(snapshot, tmp_path):
    snapshot.ui.phone_state["packageName"] = ["mail"]
    block = AppCardBlock(platform="android", cards_dir=tmp_path)
    assert asyncio.run(block.aget(state=AgentState(current=snapshot))) == ""


def test_local_card_uses_platform_and_caches_by_package(snapshot, tmp_path):
    for platform in ("ios", "android"):
        folder = tmp_path / platform
        folder.mkdir()
        (folder / "app_cards.json").write_text('{"mail":"mail.md"}')
        (folder / "mail.md").write_text(f"{platform} guide")

    block = AppCardBlock(platform="ios", cards_dir=tmp_path)

    async def check():
        state = AgentState(goal="Find order", current=snapshot)
        assert await block.aget(state=state) == "ios guide"
        (tmp_path / "ios" / "mail.md").write_text("updated guide")
        state.goal = "Find receipt"
        assert await block.aget(state=state) == "ios guide"
        snapshot.ui.phone_state["packageName"] = "browser"
        assert await block.aget(state=state) == ""
        snapshot.ui.phone_state.pop("packageName")
        assert await block.aget(state=state) == ""

    asyncio.run(check())


@pytest.mark.parametrize("planner", [False, True])
def test_builders_share_the_prompt_template_and_private_engine_cleanup(monkeypatch, planner):
    engine = Mock(spec=AsyncEngine)
    monkeypatch.setattr("mobilerun_agents.agent.memory.memory.private_engine", lambda: engine)
    config = MobileConfig()
    memory = (
        RunMemory.for_planner(config, PlanningState(), "android")
        if planner
        else RunMemory.for_executor(config, "android")
    )

    asyncio.run(memory.aclose())

    engine.dispose.assert_awaited_once_with()
    assert type(memory.memory_blocks_template) is BlockPrompt


@pytest.fixture
def installed_blocks(monkeypatch):
    from mobilerun_agents.agent.memory import registry

    entries = []
    queries = []

    def entry_points(group):
        queries.append(group)
        return entries

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    monkeypatch.setattr(registry.plugins, "load_entry", lambda entry: entry.load())
    yield entries, queries


def test_unconfigured_broken_memory_plugin_is_not_loaded(installed_blocks):
    entries, _ = installed_blocks
    broken = Mock(side_effect=ImportError("broken plugin"))
    entries.append(SimpleNamespace(name="broken", value="shop.blocks:broken", load=broken))
    RunMemory.for_executor(MobileConfig(), "android")
    broken.assert_not_called()


def test_memory_plugin_rejects_incompatible_api_version(installed_blocks, monkeypatch, tmp_path):
    from mobilerun_agents.agent.memory import registry

    entries, _ = installed_blocks
    (tmp_path / "incompatible_memory.py").write_text("PLUGIN_API_VERSION = 999\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    entries.append(
        metadata.EntryPoint(
            name="price_watch", value="incompatible_memory:factory", group="mobilerun.memory_blocks"
        )
    )
    monkeypatch.setattr(registry.plugins, "load_entry", framework_load_entry)
    config = MobileConfig(memory={"executor": {"blocks": ["price_watch"]}})
    with pytest.raises(PluginAPIVersionError, match="(?i)plugin.*api.*999"):
        RunMemory.for_executor(config, "android")


def test_memory_plugin_load_failure_is_not_cached(installed_blocks):
    entries, _ = installed_blocks
    load = Mock(side_effect=[ImportError("temporary"), lambda _: GoalBlock()])
    entries.append(SimpleNamespace(name="goal_plugin", value="shop.blocks:goal", load=load))
    config = MobileConfig(memory={"executor": {"blocks": ["goal_plugin"]}})
    with pytest.raises(ValueError, match="Cannot load"):
        RunMemory.for_executor(config, "android")
    # A second load reaches the factory rather than reusing the first error.
    with pytest.raises(ValueError, match="returned a block named"):
        RunMemory.for_executor(config, "android")
    assert load.call_count == 2


@pytest.mark.anyio
async def test_entry_point_block_renders_state_in_configured_order(installed_blocks):
    from mobilerun_agents.agent.memory import StateBlock
    from mobilerun_agents.models.memory.blocks import BlockContext

    class PriceWatch(StateBlock[AgentState, str]):
        name: str = "price_watch"
        priority: int = 3
        currency: str

        async def render(self, state: AgentState) -> str:
            return f"{self.currency}: {state.goal}"

    contexts = []

    def factory(context: BlockContext):
        contexts.append(context)
        return PriceWatch(currency=context.options["currency"])

    entries, queries = installed_blocks
    load = Mock(return_value=factory)
    entries.append(SimpleNamespace(name="price_watch", value="shop.blocks:price_watch", load=load))
    config = MobileConfig(
        memory={
            "executor": {
                "blocks": ["setup", "price_watch", "goal"],
                "options": {"price_watch": {"currency": "EUR"}},
            }
        }
    )
    state = AgentState(goal="Watch private-item")
    ctx = SimpleNamespace(store=SimpleNamespace(get_state=AsyncMock(return_value=state)))
    for _ in range(2):
        memory = RunMemory.for_executor(config, "ios")
        try:
            (message,) = await read_memory(memory, ctx)
            assert message.content.index("<setup>") < message.content.index("<price_watch>")
            assert message.content.index("<price_watch>") < message.content.index("<goal>")
            assert "<price_watch>\nEUR: Watch private-item\n</price_watch>" in message.content
        finally:
            await memory.aclose()
    assert len(contexts) == 2 and contexts[0].config is config
    assert (contexts[0].agent, contexts[0].platform) == ("executor", "ios")
    assert queries == ["mobilerun.memory_blocks"] * 2
    assert load.call_count == 2


@pytest.mark.anyio
@pytest.mark.parametrize("role", ["executor", "planner"])
@pytest.mark.parametrize("enabled", [False, True])
async def test_only_configured_notes_block_adds_a_tool(role, enabled):
    from mobilerun_agents.utils.memory.tools import block_tools

    config = (
        MobileConfig(memory={role: {"blocks": ["goal", "notes"]}}) if enabled else MobileConfig()
    )
    state = AgentState() if role == "executor" else PlanningState(notes=["Planner finding"])
    memory = (
        RunMemory.for_executor(config, "android")
        if role == "executor"
        else RunMemory.for_planner(config, state, "android")
    )
    ctx = SimpleNamespace(store=Store(AsyncMock(return_value=state)))
    try:
        registry = RunToolDispatcher.from_tools(
            fake_device(), block_tools(memory.memory_blocks), config.tools
        )
        assert ("note" in registry.by_name) is enabled
        if enabled:

            async def note(text):
                return await registry.execute(
                    ToolSelection(
                        tool_id="note-call", tool_name="note", tool_kwargs={"text": text}
                    ),
                    ctx,
                )

            assert await note("  Compare the same edition  ") == "Note saved."
            assert await note("Compare the same edition") == "Note already saved."
            assert await note("   ") == "No note saved: text is empty."
            saved = await ctx.store.get_state()
            expected = ["Compare the same edition"]
            if role == "planner":
                expected.insert(0, "Planner finding")
            assert saved.notes == expected
            (message,) = await memory.aget(state=saved)
            assert "<notes>" in message.content
            assert message.content.count("Compare the same edition") == 1
        else:
            (message,) = await memory.aget(state=state)
            assert "<notes>" not in message.content
        if role == "planner":
            assert message.content.count("Planner finding") == 1
    finally:
        await memory.aclose()


def test_configured_entry_point_block_contributes_tools(installed_blocks):
    from mobilerun_agents.agent.memory.registry import configured_blocks
    from mobilerun_agents.models.memory.blocks import BlockContext
    from mobilerun_agents.utils.memory.tools import block_tools

    @tool
    async def check_price() -> str:
        """Read a price from the shop."""
        return "$42"

    class PriceWatch(StaticMemoryBlock):
        name: str = "price_watch"

        def tools(self):
            return [check_price]

    entries, _ = installed_blocks
    entries.append(
        SimpleNamespace(
            name="price_watch",
            value="shop.blocks:price_watch",
            load=lambda: lambda _: PriceWatch(static_content="Watch prices"),
        )
    )
    config = MobileConfig(memory={"executor": {"blocks": ["goal", "price_watch"]}})
    blocks = configured_blocks(BlockContext("executor", "android", {}, config), {})
    registry = RunToolDispatcher.from_tools(fake_device(), block_tools(blocks), config.tools)
    assert registry.by_name["check_price"].metadata.description == "Read a price from the shop."


@pytest.mark.parametrize(
    ("name", "entry_name", "problem", "message"),
    [
        (
            "missing",
            "price_watch",
            "none",
            r"Unknown memory block 'missing'.*goal \(built-in\).*price_watch .*shop\.blocks",
        ),
        ("goal", "goal", "none", r"shop\.blocks:price_watch.*built-in.*'goal'"),
        (
            "price_watch",
            "price_watch",
            "import",
            r"Cannot load.*'price_watch'.*shop\.blocks:price_watch",
        ),
        ("price_watch", "price_watch", "none", r"'price_watch'.*shop\.blocks:price_watch.*'goal'"),
        ("findings", None, "none", r"Unknown memory block 'findings'"),
    ],
)
def test_registry_rejects_invalid_blocks_at_build(
    installed_blocks, name, entry_name, problem, message
):
    entries, _ = installed_blocks
    if entry_name:
        entries.append(
            SimpleNamespace(
                name=entry_name,
                value="shop.blocks:price_watch",
                load=Mock(
                    side_effect=ImportError("unavailable") if problem == "import" else None,
                    return_value=lambda _: GoalBlock(),
                ),
            )
        )
    config = MobileConfig(memory={"executor": {"blocks": [name]}})
    with pytest.raises(ValueError, match=message):
        RunMemory.for_executor(config, "android")


@pytest.mark.parametrize(("name", "source"), [("goal", "built-in"), ("price_watch", "shop.blocks")])
def test_operator_factory_cannot_shadow_a_registration(installed_blocks, name, source):
    entries, _ = installed_blocks
    entries.append(
        SimpleNamespace(name="price_watch", value="shop.blocks:price_watch", load=lambda: GoalBlock)
    )
    config = MobileConfig(memory={"executor": {"blocks": []}})
    with pytest.raises(ValueError, match=rf"Operator-supplied memory block '{name}'.*{source}"):
        RunMemory.for_executor(config, "android", extra={name: lambda _: GoalBlock()})


@pytest.mark.parametrize(
    ("agent", "name", "options", "message"),
    [
        ("executor", "history", {"steps": 0}, "greater than 0"),
        ("planner", "subgoal_history", {"subgoals": 0}, "greater than 0"),
        (
            "executor",
            "last_step",
            {"screenshot": True},
            r"memory\.executor\.options\.last_step\.screenshot.*remove.*vision: on",
        ),
        ("executor", "goal", {"notes": False}, "Extra inputs"),
    ],
)
def test_builtin_validates_options_when_built(agent, name, options, message):
    config = MobileConfig(memory={agent: {"blocks": [name], "options": {name: options}}})
    with pytest.raises(ValueError, match=message):
        if agent == "executor":
            RunMemory.for_executor(config, "android")
        else:
            RunMemory.for_planner(config, PlanningState(), "android")
