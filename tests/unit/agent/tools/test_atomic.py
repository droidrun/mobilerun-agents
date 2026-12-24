from dataclasses import replace
from typing import Annotated, Literal

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.extensions import Extension, function
from mobilerun.core.extensions import tool as extension_tool
from mobilerun.core.operator import Operator
from mobilerun.core.operator.bindings import NATIVE_NAMES
from mobilerun.core.proxy import apply_proxy
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from mobilerun_core import ConnectProxyRef, UnsupportedOperation
from mobilerun_core.domains import PhoneNumber, Proxy
from mobilerun_core.testing import FakeCredential, FakeDevice, FakeMailbox, FakeTasks
from mobilerun_sdk import omit
from pydantic import AfterValidator, Field

from mobilerun_agents.agent.operators.consumers import prepare_tools
from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.user_config import ToolsConfig
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.mark.anyio
async def test_atomic_expands_finite_addon_choices():
    @tool
    async def mode(value: Literal["on", "off"], quiet: bool = True) -> None:
        """Change mode."""

    @tool
    async def required_text(value: str) -> None:
        """Read a value."""

    @tool
    async def optional_text(value: str = "sample") -> None:
        """Read a value."""

    @tool
    async def secret(value: Literal["a", "b"]) -> None:
        """Use a secret."""

    async with fake_device() as phone:
        registry = prepare_tools(
            phone,
            [mode, required_text, optional_text, secret],
            ToolsConfig(max_schema_combinations=4),
            native_names=(),
        )
        options = await registry.atomic_tools(exclude={"wait"})
        assert {a.action.name for a in options} == {"mode", "optional_text", "secret", "complete"}
        assert [a.action.arguments for a in options if a.action.name == "optional_text"] == [{}]
        assert [a.action.arguments for a in options if a.action.name == "mode"] == [
            {"quiet": False, "value": "off"},
            {"quiet": False, "value": "on"},
            {"quiet": True, "value": "off"},
            {"quiet": True, "value": "on"},
        ]
        assert [a.action.arguments for a in options if a.action.name == "complete"] == [
            {"success": True},
            {"success": False},
        ]
        limited = prepare_tools(
            phone, [mode], ToolsConfig(max_schema_combinations=3), native_names=NATIVE_NAMES
        )
        assert "mode" not in {a.action.name for a in await limited.atomic_tools()}


@pytest.mark.anyio
async def test_atomic_omits_free_parameter_with_default_factory():
    @tool
    async def mode(value: Literal["on"], label: str = Field(default_factory=str)) -> None:
        """Change mode."""

    async with fake_device() as phone:
        registry = prepare_tools(phone, [mode], ToolsConfig(), native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [option.action.arguments for option in options] == [{"value": "on"}]


@pytest.mark.anyio
async def test_atomic_expands_nullable_literal_choices():
    @tool
    async def mode(value: Literal["a", "b"] | None = None) -> None:
        """Change mode."""

    async with fake_device() as phone:
        registry = prepare_tools(phone, [mode], ToolsConfig(), native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [option.action.arguments for option in options] == [
        {"value": "a"},
        {"value": "b"},
        {"value": None},
    ]


@pytest.mark.anyio
async def test_atomic_omits_arguments_refused_by_own_tool():
    def refuse_b(value: str) -> str:
        if value == "b":
            raise ValueError("This mode is unavailable")
        return value

    @tool
    async def mode(value: Annotated[Literal["a", "b"], AfterValidator(refuse_b)]) -> None:
        """Change mode."""

    async with fake_device() as phone:
        registry = prepare_tools(phone, [mode], ToolsConfig(), native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [option.action.arguments for option in options] == [{"value": "a"}]


@pytest.mark.anyio
async def test_atomic_drops_tool_when_accepted_options_exceed_limit():
    @tool
    async def mode(value: Literal["a", "b", "c", "d"]) -> None:
        """Change mode."""

    async with fake_device() as phone:
        registry = prepare_tools(
            phone, [mode], ToolsConfig(max_schema_combinations=2), native_names=()
        )
        assert await registry.atomic_tools(exclude={"complete"}) == ()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("select", "expected"),
    [
        (
            lambda: [FakeMailbox(id="mail-1")],
            [
                ("mailbox_messages", {"id": "mail-1"}),
                ("mailbox_wait_for_otp", {"id": "mail-1"}),
            ],
        ),
        (
            lambda: [FakeMailbox(id="mail-1").wait_for_otp],
            [("mailbox_wait_for_otp", {"id": "mail-1"})],
        ),
        (
            lambda: [FakeMailbox(id="mail-1"), FakeMailbox(id="mail-2")],
            [
                ("mailbox_messages", {"id": "mail-1"}),
                ("mailbox_messages", {"id": "mail-2"}),
                ("mailbox_wait_for_otp", {"id": "mail-1"}),
                ("mailbox_wait_for_otp", {"id": "mail-2"}),
            ],
        ),
    ],
    ids=["whole", "bound", "two"],
)
async def test_mailbox_atomic_options(select, expected):
    async with FakeDevice.build() as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), extensions=select(), native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [(option.action.name, option.action.arguments) for option in options] == expected


@pytest.mark.anyio
async def test_mailbox_atomic_dispatch_keeps_defaults_and_llm_parameters():
    mailbox = FakeMailbox(id="mail-1", codes=["123456"])
    async with FakeDevice.build() as phone:
        registry = prepare_tools(
            phone, (), ToolsConfig(), extensions=[mailbox.wait_for_otp], native_names=()
        )
        [tool] = registry.tools(exclude={"complete"})
        assert set(tool.metadata.get_parameters_dict()["properties"]) == {"id", "sender", "timeout"}
        [option] = await registry.atomic_tools(exclude={"complete"})
        turn = Turn(device=phone, registry=registry)
        call = ToolSelection(
            tool_id="otp",
            tool_name=option.action.name,
            tool_kwargs=dict(option.action.arguments),
        )
        assert (await registry.execute(call, turn.ctx)).success
    assert mailbox.waits == [{"timeout": 120, "sender": omit, "after": omit}]


@pytest.mark.anyio
async def test_credential_atomic_options_match_fields_to_ids():
    credentials = [
        FakeCredential(
            "com.a", "work", ["user", "password"], id="00000000-0000-4000-8000-000000000001"
        ),
        FakeCredential("com.c", "play", ["token"], id="00000000-0000-4000-8000-000000000003"),
    ]
    async with fake_device() as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), extensions=credentials, native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [(option.action.name, option.action.arguments) for option in options] == [
        (
            "credential_type_field",
            {"id": "00000000-0000-4000-8000-000000000001", "field": "password"},
        ),
        ("credential_type_field", {"id": "00000000-0000-4000-8000-000000000003", "field": "token"}),
        ("credential_type_field", {"id": "00000000-0000-4000-8000-000000000001", "field": "user"}),
    ]


@pytest.mark.anyio
async def test_credential_atomic_limit_counts_only_valid_pairs():
    credentials = [
        FakeCredential(
            "com.a", "work", ["username", "password"], id="00000000-0000-4000-8000-000000000001"
        ),
        FakeCredential(
            "com.b", "work", ["email", "password"], id="00000000-0000-4000-8000-000000000002"
        ),
        FakeCredential(
            "com.c",
            "work",
            ["username", "password", "totp"],
            id="00000000-0000-4000-8000-000000000003",
        ),
        FakeCredential(
            "com.d", "work", ["phone", "pin"], id="00000000-0000-4000-8000-000000000004"
        ),
    ]
    async with fake_device() as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), extensions=credentials, native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [option.action.arguments for option in options] == [
        {"field": "email", "id": "00000000-0000-4000-8000-000000000002"},
        {"field": "password", "id": "00000000-0000-4000-8000-000000000001"},
        {"field": "password", "id": "00000000-0000-4000-8000-000000000002"},
        {"field": "password", "id": "00000000-0000-4000-8000-000000000003"},
        {"field": "phone", "id": "00000000-0000-4000-8000-000000000004"},
        {"field": "pin", "id": "00000000-0000-4000-8000-000000000004"},
        {"field": "totp", "id": "00000000-0000-4000-8000-000000000003"},
        {"field": "username", "id": "00000000-0000-4000-8000-000000000001"},
        {"field": "username", "id": "00000000-0000-4000-8000-000000000003"},
    ]


@pytest.mark.anyio
async def test_phone_number_atomic_options():
    class Number(PhoneNumber):
        id = "number-1"
        phone_number = None
        state = None
        messages = None

    async with FakeDevice.build() as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), extensions=[Number()], native_names=())
        options = await registry.atomic_tools(exclude={"complete"})
    assert [(option.action.name, option.action.arguments) for option in options] == [
        ("phone_number_messages", {"id": "number-1"}),
        ("phone_number_wait_for_code", {"id": "number-1"}),
    ]


@pytest.mark.anyio
async def test_proxy_apply_atomic_option(monkeypatch):
    class AccountProxy(Proxy):
        id = "proxy-1"
        name = None
        status = None

    async with FakeDevice.build() as phone:
        monkeypatch.setattr(phone, "proxy_types", (ConnectProxyRef,))
        monkeypatch.setattr(phone, "supports", lambda name: name == "set_proxy")
        registry = prepare_tools(
            phone, (), ToolsConfig(), extensions=[apply_proxy(AccountProxy())], native_names=()
        )
        options = await registry.atomic_tools(exclude={"complete"})
    assert [(option.action.name, option.action.arguments) for option in options] == [
        ("proxy_apply", {"id": "proxy-1"})
    ]


@pytest.mark.anyio
async def test_tasks_run_requires_free_text():
    async with FakeDevice.build() as phone:
        registry = prepare_tools(
            phone, (), ToolsConfig(), extensions=[FakeTasks()], native_names=()
        )
        [tool] = registry.tools(exclude={"complete"})
        assert tool.metadata.get_name() == "tasks_run"
        assert await registry.atomic_tools(exclude={"complete"}) == ()


@pytest.mark.anyio
async def test_classic_extension_named_extensions_keeps_parameterized_tool_hidden():
    class Settings(Extension):
        @extension_tool
        async def set_flag(self, enabled: bool) -> None:
            """Set the flag."""

    async with FakeDevice.build() as phone:
        registry = prepare_tools(
            phone, (), ToolsConfig(), extensions=[Settings(name="extensions")], native_names=()
        )
        assert [member.metadata.get_name() for member in registry.tools(exclude={"complete"})] == [
            "extensions__set_flag",
        ]
        assert await registry.atomic_tools(exclude={"complete"}) == ()


@pytest.mark.anyio
async def test_compiled_alias_projects_once_and_resolves_to_its_canonical_parent():
    compiled, called = [], []

    def choices(bound):
        compiled.append(True)

        async def quiet() -> None:
            """Set quiet mode."""
            await bound("quiet")

        return (quiet,)

    class Settings(Extension):
        @function(to_atomic=choices)
        async def set_mode(self, mode: str) -> None:
            """Set the mode."""
            called.append(mode)

        @function
        async def set_flag(self, enabled: bool) -> None:
            """Set the flag without declaring atomic options."""

    operator = Operator(extensions=(Settings(name="settings"),))
    async with fake_device() as phone:
        registry = prepare_tools(
            phone,
            (),
            ToolsConfig(),
            native_names=(),
            extensions=operator.extensions,
        )
        turn = Turn(device=phone, registry=registry)
        options = await registry.atomic_tools(exclude={"complete", "wait"})
        assert [(a.action.name, a.action.arguments, a.action.scope) for a in options] == [
            ("settings__quiet", {}, "extension")
        ]
        assert await registry.atomic_tools(exclude={"complete", "wait", "settings.set_mode"}) == ()
        call = ToolSelection(tool_id="x", tool_name=options[0].action.name, tool_kwargs={})
        assert registry.resolve(call).tool_name == "settings.set_mode"
        await registry.execute(call, turn.ctx)
        assert compiled == [True] and called == ["quiet"]


@pytest.mark.anyio
@pytest.mark.parametrize("normalized", [False, True])
async def test_swipe_atomic_uses_native_pixels_for_dispatch(normalized, monkeypatch):
    driver = FakeDriver(supported={"swipe", "get_ui_tree"})
    async with fake_device(driver=driver) as phone:
        info = phone.info()
        monkeypatch.setattr(phone, "info", lambda: replace(info, backend="cloud"))
        screen = StepScreen(
            ScreenProvider(phone, options=ScreenOptions(normalized=normalized)).observe
        )
        snapshot = await screen.observe()
        registry = prepare_tools(phone, (), ToolsConfig(), screen=screen, native_names={"swipe"})
        assert not any(a.action.name == "swipe" for a in await registry.atomic_tools())
        turn = Turn(device=phone, registry=registry, snapshot=snapshot)
        choices = await registry.atomic_tools(snapshot=snapshot)
        swipe = next(a for a in choices if a.action.name == "swipe")
        assert swipe.action.arguments == {"x1": 50, "y1": 40, "x2": 50, "y2": 159, "ms": 500}
        selected = ToolSelection(
            tool_id="x", tool_name=swipe.action.name, tool_kwargs=dict(swipe.action.arguments)
        )
        output = await registry.execute(selected, turn.ctx)
        assert output.success
        verb, args, options = driver.calls[-1]
        assert verb == "swipe" and args == (50, 40, 50, 159)
        assert type(options["duration_ms"]) is int and options["duration_ms"] == 500


@pytest.mark.anyio
async def test_atomic_apps_prioritize_named_goal():
    driver = FakeDriver(
        supported={"start_app", "get_apps"},
        apps=[{"app_id": "org.maps", "label": "Maps"}, {"app_id": "org.notes", "label": "Notes"}],
    )
    async with fake_device(driver=driver) as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), native_names={"start_app", "list_apps"})
        choices = await registry.atomic_tools(goal="Read a note in Notes")
        assert [(a.action.arguments, a.label) for a in choices if a.action.name == "start_app"] == [
            ({"app_id": "org.notes"}, "start_app Notes"),
            ({"app_id": "org.maps"}, "start_app Maps"),
        ]
        assert driver.calls == [("get_apps", (), {"include_system": True})]


@pytest.mark.anyio
@pytest.mark.parametrize("declared", [False, True])
async def test_atomic_apps_missing_inventory_leaves_other_options(declared):
    driver = FakeDriver(
        supported={"start_app", "get_apps"} if declared else {"start_app"},
        failures={
            "get_apps": UnsupportedOperation(verb="list_apps", backend="fixture", reason="none")
        },
    )
    async with fake_device(driver=driver) as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), native_names={"start_app", "list_apps"})
        assert {a.action.name for a in await registry.atomic_tools(exclude={"wait"})} == (
            {"complete", "list_apps"} if declared else {"complete"}
        )


@pytest.mark.anyio
async def test_key_uses_core_parameter_for_name_or_code():
    driver = FakeDriver(supported={"press_button"})
    async with fake_device(driver=driver) as phone:
        registry = prepare_tools(phone, (), ToolsConfig(), native_names={"key"})
        key = registry.by_name["key"]
        assert set(key.metadata.get_parameters_dict()["properties"]) == {"name_or_code"}
        choices = await registry.atomic_tools(exclude={"complete", "wait"})
        assert {a.action.arguments["name_or_code"] for a in choices} == set(
            phone.capabilities["buttons"]
        )
        assert any(a.action.arguments == {"name_or_code": "home"} for a in choices)
        assert (
            registry.validate(
                ToolSelection(tool_id="code", tool_name="key", tool_kwargs={"name_or_code": 3})
            )
            is None
        )


@pytest.mark.anyio
@pytest.mark.parametrize("native", [False, True])
async def test_llm_keeps_extension_alias_and_does_not_remap_extension_coordinates(native):
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, ToolCallBlock

    from mobilerun_agents.agent.action_selector.llm.base import LLMSelector

    class Settings(Extension):
        @function
        async def point(self, x: int, y: int) -> int:
            """Set an abstract point, unrelated to phone coordinates."""
            return x + y

    class Selector(LLMSelector):
        @property
        def supports_native_tool_calls(self):
            return native

        async def _achat(self, messages, **kwargs):
            if native:
                assert "settings__point" in {tool.metadata.get_name() for tool in kwargs["tools"]}
                return ChatResponse(
                    message=ChatMessage(
                        role="assistant",
                        blocks=[
                            ToolCallBlock(
                                tool_name="settings__point", tool_kwargs={"x": 1200, "y": 30}
                            )
                        ],
                    )
                )
            assert "settings__point: Set an abstract point" in messages[0].content
            return ChatResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        '<function_calls><invoke name="settings__point"><parameter name="x">1200</parameter>'
                        '<parameter name="y">30</parameter></invoke></function_calls>'
                    ),
                )
            )

    operator = Operator(extensions=(Settings(name="settings"),))
    async with fake_device() as device:
        screen = StepScreen(ScreenProvider(device).observe)
        snapshot = await screen.observe(screenshot=False)
        registry = prepare_tools(
            device,
            (),
            ToolsConfig(),
            extensions=operator.extensions,
            screen=screen,
            native_names=(),
        )
        turn = Turn(device=device, registry=registry, snapshot=snapshot)
        [call] = (await turn.select(Selector("off"))).calls
        assert call.tool_name == "settings__point" and call.tool_kwargs == {"x": 1200, "y": 30}
        assert registry.resolve(call).tool_name == "settings.point"
        assert (await registry.execute(call, turn.ctx)).success
