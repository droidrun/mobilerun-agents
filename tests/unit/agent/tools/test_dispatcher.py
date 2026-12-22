import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, tzinfo
from typing import Annotated, Literal, Optional, Union
from uuid import UUID

import pytest
from llama_index.core.tools import ToolSelection
from mobilerun.core.credentials import DictCredentials
from mobilerun.core.screen import ScreenProvider
from mobilerun_core import Mailbox, PhoneNumber, Resource
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)
from pydantic_core import PydanticCustomError, SchemaValidator, core_schema

from mobilerun_agents.agent.tools.declarations.decorator import tool
from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.agent.tools.helpers.errors import tool_error_summary
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.models.config import ToolsConfig
from mobilerun_agents.models.tools.results import ActionResult
from mobilerun_agents.utils.tools.dispatch import tool_dispatch_guard
from tests.unit.agent.action_selector.fixtures import Turn
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, execute_tool, fake_device
from tests.unit.resource_fixtures import register_resource


def test_tool_invocation_error_uses_code_without_message():
    from mobilerun.errors.tools import ToolInvocationError

    error = ToolInvocationError("sensitive message")
    error.code = "payment_required"
    assert tool_error_summary(error) == "payment_required"
    del error.code
    assert tool_error_summary(error) == "ToolInvocationError"


def call(name, **arguments):
    return ToolSelection(tool_id="x", tool_name=name, tool_kwargs=arguments)


class Bench(Resource):
    id = None

    async def ping(self, text: str) -> str:
        """Return the supplied bench label."""
        return text


class Inbox(Mailbox):
    id = None

    @property
    def address(self) -> str | None:
        raise AssertionError("Tool discovery must not resolve the mailbox address")

    async def wait_for_otp(
        self, *, sender: str | None = None, timeout: float = 60, after: datetime | None = None
    ) -> str:
        """Read one synthetic result."""
        return "482913"


def registry(phone, *resources, native_names=(), catalog=None, **options):
    return RunToolDispatcher.from_tools(
        phone,
        (),
        ToolsConfig(),
        native_names=native_names,
        resource_tools=(catalog or ToolRegistry.default()).toolset(resources),
        **options,
    )


def test_native_swipe_uses_core_duration_constraint_without_exposing_hold():
    phone = fake_device(driver=FakeDriver(supported={"swipe"}))
    tools = registry(phone, native_names={"swipe"})
    args = {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    assert tools.validate(call("swipe", **args, ms=10)) is None
    assert tools.validate(call("swipe", **args, ms=-1)) is not None
    assert tools.validate(call("swipe", **args, hold_ms=10)) is not None


def test_native_allowlist_is_gated_by_capabilities_and_never_widened():
    phone = fake_device(driver=FakeDriver(supported={"tap", "uninstall_app"}))
    tools = registry(phone, native_names={"tap", "uninstall_app", "type"})
    assert set(tools.by_name) == {"tap", "complete"}
    assert tools.device is phone


@pytest.mark.anyio
async def test_list_apps_is_offered_only_on_supported_devices():
    unsupported = fake_device(driver=FakeDriver(supported={"tap"}))
    assert "list_apps" not in registry(unsupported, native_names={"list_apps"}).by_name
    driver = FakeDriver(apps=[{"packageName": "example.notes", "label": "Notes"}])
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, native_names={"list_apps"})
        assert "list_apps" in tools.by_name
        turn = Turn(device=phone, registry=tools)
        ordinary = await execute_tool(turn, "list_apps")
        all_apps = await execute_tool(turn, "list_apps", include_system=True)
        assert ordinary.success and "example.notes" in ordinary.summary
        assert "Notes" in ordinary.summary
        assert all_apps.success and "example.notes" in all_apps.summary
    assert driver.calls == [
        ("get_apps", (), {"include_system": False}),
        ("get_apps", (), {"include_system": True}),
    ]


@pytest.mark.anyio
async def test_native_uses_core_dispatch_once_and_safe_failure():
    driver = FakeDriver(failures={"start_app": RuntimeError("do not echo fixture detail")})
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, native_names={"type", "start_app"})
        turn = Turn(device=phone, registry=tools)
        assert (await execute_tool(turn, "type", text="ordinary text")).success
        assert await execute_tool(turn, "start_app", app_id="sample") == ActionResult(
            False, "RuntimeError"
        )
    assert [entry[0] for entry in driver.calls] == ["input_text", "start_app"]


@pytest.mark.anyio
async def test_projected_index_must_still_match_native_observation():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        observed = await phone.observe()
        phone.state_provider = ScriptedStateProvider(observed, replace(observed, elements=()))
        screen = StepScreen(ScreenProvider(phone))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap", "tap_element"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        [displayed] = snapshot.ui.elements
        result = await execute_tool(turn, "tap_element", index=displayed.index)
        assert result == ActionResult(False, "StaleElement: observe the screen and select again")
        assert [entry[0] for entry in driver.calls] == ["get_ui_tree"]


@pytest.mark.anyio
async def test_index_projection_cannot_dispatch_on_another_core_handle():
    left = FakeDriver(device_id="left")
    right = FakeDriver(device_id="right")

    async with (
        fake_device(driver=left) as phone,
        fake_device(driver=right) as other,
    ):
        screen = StepScreen(ScreenProvider(other))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap_element"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        [displayed] = snapshot.ui.elements
        result = await execute_tool(turn, "tap_element", index=displayed.index)
        assert not result.success
        assert "tap" not in [row[0] for row in left.calls + right.calls]


@pytest.mark.anyio
async def test_coordinate_dispatch_uses_pinned_native_pixels():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        screen = StepScreen(ScreenProvider(phone))
        snapshot = await screen.observe()
        tools = registry(phone, native_names={"tap"}, screen=screen)
        turn = Turn(device=phone, registry=tools, snapshot=snapshot)
        assert (await execute_tool(turn, "tap", x=10, y=12)).success
        assert not (await execute_tool(turn, "tap", x=100, y=12)).success
        assert [entry for entry in driver.calls if entry[0] == "tap"] == [("tap", (10, 12), {})]


@pytest.mark.anyio
async def test_extension_alias_dispatch_and_canonical_exclusion():
    service = Bench()
    async with fake_device() as phone:
        tools = registry(phone, service, catalog=register_resource(Bench, "bench"))
        chosen = call("bench__ping", text="ready")
        assert tools.resolve(chosen) == call("bench.ping", text="ready")
        assert (
            "text" in json.loads(tools.by_name["bench__ping"].metadata.fn_schema_str)["properties"]
        )
        assert {entry.metadata.get_name() for entry in tools.tools(exclude={"bench.ping"})} == {
            "complete"
        }
        assert tools.validate(call("bench__ping", text="ready", extra=True)) is not None
        assert tools.validate(call("bench__ping", text=42)) is not None
        assert tools.validate(chosen) is None
        turn = Turn(device=phone, registry=tools)
        assert "ready" in (await execute_tool(turn, "bench__ping", text="ready")).summary


def test_excluded_alias_cannot_hide_a_collision():
    @tool
    async def bench__ping() -> None:
        """Duplicate an existing model-facing alias."""

    service = Bench()
    with pytest.raises(ValueError, match="Duplicate tool name"):
        RunToolDispatcher.from_tools(
            fake_device(),
            (bench__ping,),
            ToolsConfig(exclude=["bench.ping"]),
            resource_tools=register_resource(Bench, "bench").toolset([service]),
        )


@pytest.mark.anyio
async def test_bound_vault_types_on_its_device_handle():
    driver = FakeDriver()
    data = {"work": "fixture-credential-value"}
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, DictCredentials(data))
        assert (
            await execute_tool(
                Turn(device=phone, registry=tools), "vault__type_secret", name="work"
            )
        ).success
        assert [name for name, *_ in driver.calls].count("input_text") == 1


def test_instance_attribute_cannot_expose_phone_number_send(monkeypatch):
    class Number(PhoneNumber):
        phone_number = None
        id = "fixture-number"
        device_id = None

        async def messages(self, *, after: datetime | None = None) -> list[str]:
            return []

        async def wait_for_code(
            self, *, sender: str | None = None, timeout: float = 60, after: datetime | None = None
        ) -> str:
            return "482913"

        async def send(self, to: str, text: str) -> None:
            pytest.fail("Sending must not reach the service")

    number = Number()
    monkeypatch.setattr(number, "send", None)
    tools = registry(fake_device(), number)
    assert "sms__deliver" not in tools.by_name
    assert "sms__messages" in tools.by_name


@pytest.mark.anyio
async def test_bad_args_never_dispatch_and_nested_toolset_dispatch_is_guarded():
    seen = []
    ping = register_resource(Bench, "bench").toolset([Bench()]).tools(None)[0]

    class NestedBench(Bench):
        async def nested(self) -> bool:
            await ping.invoke({"text": "ready"})
            return False

        async def broken(self) -> None:
            raise RuntimeError("fixture failure")

    async with fake_device() as phone:
        tools = registry(phone, NestedBench(), catalog=register_resource(NestedBench, "bench"))
        turn = Turn(device=phone, registry=tools)
        with tool_dispatch_guard(lambda info: seen.append(info.name)):
            assert not (await execute_tool(turn, "bench__ping", text=4)).success
            assert not (await execute_tool(turn, "bench__nested")).success
            assert not (await execute_tool(turn, "bench__broken")).success
    assert seen == ["bench.nested", "bench.ping", "bench.broken"]


@pytest.mark.anyio
async def test_named_mailbox_offers_reads_not_sending():
    async with fake_device() as phone:
        tools = RunToolDispatcher.from_tools(
            phone,
            (),
            ToolsConfig(),
            resource_tools=ToolRegistry.default().toolset({"recovery": Inbox()}),
        )
        turn = Turn(device=phone, registry=tools)
        assert "recovery__send" not in tools.by_name
        read = await execute_tool(turn, "recovery__wait_for_otp")
        assert read.success and "482913" in read.summary


@pytest.mark.anyio
async def test_local_extension_send_is_model_callable():
    class LocalOutbox(Resource):
        id = None

        async def send(self, text: str) -> str:
            """Send a label to an in-memory display."""
            return f"Displayed {text}"

    async with fake_device() as phone:
        outbox = LocalOutbox()
        tools = registry(phone, outbox, catalog=register_resource(LocalOutbox, "email"))
        assert "email__send" in tools.by_name
        result = await execute_tool(Turn(device=phone, registry=tools), "email__send", text="ready")
        assert result.success and "Displayed ready" in result.summary


@pytest.mark.anyio
async def test_native_deep_link_rejects_dangerous_or_credential_bearing_urls():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        tools = registry(phone, native_names={"open_deep_link"})
        turn = Turn(device=phone, registry=tools)
        for url in ("file:///outside", "javascript:invalid", "https://user:pass@example.invalid"):
            result = await execute_tool(turn, "open_deep_link", deep_link=url)
            assert not result.success and url not in result.summary
        assert driver.calls == []
        assert (
            await execute_tool(turn, "open_deep_link", deep_link="https://example.invalid")
        ).success
        assert [entry[0] for entry in driver.calls] == ["open_deep_link"]


def test_validation_summary_omits_input_controlled_keys_and_values():
    class Address(BaseModel):
        model_config = ConfigDict(extra="forbid")
        city: str

    class Order(BaseModel):
        addresses: list[Address]
        tags: dict[str, int]

    with pytest.raises(ValidationError) as caught:
        Order.model_validate(
            {
                "addresses": [{"city": 5, "fixture-extra": True}],
                "tags": {"fixture-key": "fixture-value"},
            }
        )
    summary = tool_error_summary(caught.value, Order)
    assert "addresses.0.city:" in summary
    assert "tags.*:" in summary
    assert "fixture" not in summary


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str


class Parcel(BaseModel):
    address: Optional[Annotated[Address, AfterValidator(lambda address: address)]] = None
    value: int | str = 0
    stops: Union[tuple[Address, int], list[str]]
    tags: Mapping[str, int]


def test_validation_summary_uses_schema_fields_not_input_keys():
    with pytest.raises(ValidationError) as caught:
        Parcel.model_validate(
            {
                "address": {"city": 5, "fixture-extra": True},
                "value": [1],
                "stops": [{"city": 3}, 7],
                "tags": {"k": "unknown"},
            }
        )
    summary = tool_error_summary(caught.value, Parcel)
    assert "address.city:" in summary
    assert "stops.0.city:" in summary
    assert "tags.*:" in summary
    assert "fixture-extra" not in summary


@pytest.mark.parametrize(
    "field,key,nested,path",
    [
        (Field(validation_alias=AliasChoices("innerA", "innerB")), "innerB", False, "innerB"),
        (Field(validation_alias=AliasPath("items", 0)), "items", True, "items.0"),
        (
            Field(validation_alias=AliasChoices("innerA", AliasPath("items", 0))),
            "items",
            True,
            "items.0",
        ),
        (Field(alias="innerB"), "innerB", False, "innerB"),
    ],
)
def test_validation_summary_keeps_alias_paths_but_omits_extra_keys(field, key, nested, path):
    class Outer(BaseModel):
        inner: Address = field

    class Output(BaseModel):
        outer: Outer

    value = {"city": "Berlin", "fixture-extra": True}
    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"outer": {key: [value] if nested else value}})
    summary = tool_error_summary(caught.value, Output)
    assert summary == f"outer.{path}.*: Extra inputs are not permitted"


def test_validation_summary_keeps_field_paths_inside_ordinary_unions():
    class Output(BaseModel):
        target: Annotated[Address, AfterValidator(lambda address: address)] | list[Address]
        value: int | str

    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"target": {"city": 3}, "value": [1]})
    assert "target.city:" in tool_error_summary(caught.value, Output)


class Primary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["a"]
    count: int


class Secondary(BaseModel):
    kind: Literal["b"]
    fixture_extra: str = ""


class Tagged(BaseModel):
    choice: Primary | Secondary = Field(discriminator="kind")


def test_discriminated_union_summary_keeps_fields_but_omits_extra_keys():
    with pytest.raises(ValidationError) as caught:
        Tagged.model_validate({"choice": {"kind": "a", "count": "bad", "fixture_extra": 1}})
    summary = tool_error_summary(caught.value, Tagged)
    assert "choice.count:" in summary
    assert "fixture_extra" not in summary


class BrokenOffset(tzinfo):
    def utcoffset(self, dt):
        raise ValueError("fixture-echo")


class BrokenAttribute:
    @property
    def amount(self):
        raise ValueError("fixture-echo")


class AttributeModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    amount: int


class AssignmentModel(BaseModel):
    model_config = ConfigDict(validate_assignment=True)
    amount: int = 0


def assign_unknown_attribute(name):
    setattr(AssignmentModel(), name, 1)


class BrokenMapping(Mapping):
    def __getitem__(self, key):
        raise KeyError(key)

    def __iter__(self):
        raise ValueError("fixture-echo")

    def __len__(self):
        return 1


def broken_iterable():
    yield 1
    raise ValueError("fixture-echo")


def test_custom_validation_message_does_not_echo_the_input():
    class Output(BaseModel):
        code: str

        @field_validator("code")
        @classmethod
        def validate_code(cls, value: str) -> str:
            raise PydanticCustomError("custom_code", "Bad code {value}", {"value": value})

    with pytest.raises(ValidationError) as caught:
        Output.model_validate({"code": "fixture-secret"})
    [issue] = caught.value.errors(include_input=False, include_context=False)
    assert issue["msg"] == "Bad code fixture-secret"
    assert tool_error_summary(caught.value, Output) == "code: Invalid value"


@pytest.mark.parametrize(
    ("validate", "value", "error_type", "echo"),
    [
        (
            Tagged.model_validate,
            {"choice": {"kind": "fixture-echo"}},
            "union_tag_invalid",
            "fixture-echo",
        ),
        (AttributeModel.model_validate, BrokenAttribute(), "get_attribute_error", "fixture-echo"),
        (assign_unknown_attribute, "fixture-echo", "no_such_attribute", "fixture-echo"),
        (
            TypeAdapter(dict[str, int]).validate_python,
            BrokenMapping(),
            "mapping_type",
            "fixture-echo",
        ),
        (
            TypeAdapter(list[int]).validate_python,
            broken_iterable(),
            "iteration_error",
            "fixture-echo",
        ),
        (TypeAdapter(UUID).validate_python, "x" + "0" * 35, "uuid_parsing", "`x`"),
        (
            TypeAdapter(bytes, config=ConfigDict(val_json_bytes="hex")).validate_json,
            '"z1"',
            "bytes_invalid_encoding",
            "'z'",
        ),
        (
            SchemaValidator(core_schema.datetime_schema(tz_constraint=0)).validate_python,
            "2020-01-01T00:00:00+02:34",
            "timezone_offset",
            "9240",
        ),
        (
            TypeAdapter(AwareDatetime).validate_python,
            datetime(2020, 1, 1, tzinfo=BrokenOffset()),
            "datetime_object_invalid",
            "fixture-echo",
        ),
    ],
)
def test_summary_does_not_echo_input_or_input_originated_exceptions(
    validate, value, error_type, echo
):
    with pytest.raises(ValidationError) as caught:
        validate(value)
    [issue] = caught.value.errors(include_input=False, include_context=False)
    assert issue["type"] == error_type
    assert echo in issue["msg"]
    assert echo not in tool_error_summary(caught.value)
