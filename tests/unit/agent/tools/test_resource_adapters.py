import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Literal

import pytest
from mobilerun.errors.tools import ToolInvocationError
from mobilerun_core import AsyncMobilerun, Secret
from mobilerun_core.models.credentials import CredentialEntry
from mobilerun_core.models.mailbox import MailboxMessage
from mobilerun_core.models.proxy import ConnectProxyRef, ProxyProduct
from mobilerun_core.models.sms import SmsMessage
from mobilerun_core.resources.credentials import ANY_PACKAGE, AnyPackage, Credentials
from mobilerun_core.resources.mailbox import Mailbox
from mobilerun_core.resources.phone_number import PhoneNumber
from mobilerun_core.resources.proxy import CloudConnectProxy
from pydantic import BaseModel, ConfigDict, Field

from mobilerun_agents.agent.tools import ToolRegistry, resources
from mobilerun_agents.errors import ToolArgumentsError, ToolCompilationError
from mobilerun_agents.models.agent.context import ContextItem
from mobilerun_agents.utils.tools.dispatch import tool_dispatch_guard
from tests.unit.device_fixtures import FakeDriver, fake_device


class FakeMailbox(Mailbox):
    id = "mailbox-1"
    address = "work@example.test"

    async def messages(self) -> list[MailboxMessage]:
        return [
            MailboxMessage(
                "message-1",
                "from@example.test",
                True,
                self.id,
                "private-preview",
                datetime(2026, 12, 17, tzinfo=UTC),
                "private-subject",
            )
        ]

    async def wait_for_otp(self, *, sender=None, timeout=60, after=None) -> str:
        assert (sender, timeout, after) == (
            "sender@example.test",
            7,
            None,
        )
        return "1234"

    async def release(self) -> None:
        pytest.fail("a built-in account mutation must never become a tool")


class FakeNumber(PhoneNumber):
    id = "number-1"
    phone_number = "+15550001001"

    def __init__(self):
        super().__init__()
        self.sent = []

    async def messages(self, *, after=None) -> list[SmsMessage]:
        return [
            SmsMessage(
                "message-1",
                "inbound",
                "received",
                datetime(2026, 12, 17, tzinfo=UTC),
                body="sms-private-canary",
            )
        ]

    async def wait_for_code(self, *, sender=None, timeout=60, after=None) -> str:
        return "5678"

    async def send(self, to, text) -> SmsMessage:
        self.sent.append((to, text))
        return SmsMessage("sent-1", "outbound", "sent", datetime(2026, 12, 17, tzinfo=UTC))


class FakeVault(Credentials):
    id = "example.app"
    package_name = "example.app"
    credential_names = ("work-mail", "another_login")
    entries = (
        CredentialEntry("work-mail", ("password",), None, package_name="example.app"),
        CredentialEntry("another_login", ("username",), "1password", package_name="example.app"),
    )

    async def lookup(
        self,
        credential_name: str,
        *,
        field: str | None = None,
        package_name: str | None | AnyPackage = ANY_PACKAGE,
    ) -> Secret:
        assert package_name in {ANY_PACKAGE, None, "example.app"}
        assert (credential_name, field) in {("work-mail", None), ("work-mail", "password")}
        return Secret("never-record-this")

    async def update(self, name, field, value) -> None:
        pytest.fail("writing vault entries must not be a tool")


@pytest.fixture
def proxy():
    run = AsyncMobilerun()
    return CloudConnectProxy._from_api(
        run._run_context,
        ProxyProduct(
            ConnectProxyRef("proxy-1"), "Example residential", "DE", "active", "residential"
        ),
    )


class FakeProxyDevice:
    def __init__(self):
        self.calls = []

    async def set_proxy(self, proxy, *, replace=False):
        self.calls.append(("set_proxy", proxy, replace))


def test_builtin_allowlist_excludes_account_writes_and_all_other_methods(proxy):
    device = FakeProxyDevice()
    handles = [FakeMailbox(), FakeNumber(), FakeVault(), proxy]
    tools = ToolRegistry.default().toolset(handles).tools(device)
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {
        "email.messages",
        "email.wait_for_otp",
        "sms.messages",
        "sms.wait_for_code",
        "vault.list",
        "vault.type_secret",
        "proxy.apply",
        "proxy.status",
    }

    async def invoke():
        assert await by_name["email.messages"].invoke({}) == [
            {
                "id": "message-1",
                "mailbox_id": "mailbox-1",
                "from_address": "from@example.test",
                "has_otp": True,
                "received_at": "2026-12-17T00:00:00+00:00",
            }
        ]
        assert (
            await by_name["email.wait_for_otp"].invoke(
                {"sender": "sender@example.test", "timeout": 7}
            )
            == "1234"
        )
        assert await by_name["sms.messages"].invoke({}) == [
            {
                "id": "message-1",
                "direction": "inbound",
                "status": "received",
                "occurred_at": "2026-12-17T00:00:00+00:00",
            }
        ]
        assert await by_name["sms.wait_for_code"].invoke({}) == "5678"
        assert await by_name["vault.list"].invoke({}) == [
            {"package": "example.app", "name": "work-mail", "fields": ["password"]},
            {
                "package": "example.app",
                "name": "another_login",
                "fields": ["username"],
                "source": "1password",
            },
        ]

    asyncio.run(invoke())
    assert device.calls == []


def test_legacy_canonical_tool_names_and_argument_schemas(proxy):
    string = {"type": "string"}
    optional_string = {"anyOf": [string, {"type": "null"}], "default": None}
    wait = {
        "sender": optional_string,
        "timeout": {"type": "number", "default": 60},
    }
    expected = {
        "email.messages": {},
        "email.wait_for_otp": wait,
        "sms.messages": {},
        "sms.wait_for_code": wait,
        "vault.list": {"package": optional_string},
        "vault.type_secret": {
            "name": string,
            "package": optional_string,
            "field": optional_string,
            "unscoped": {"type": "boolean", "default": False},
        },
        "proxy.apply": {"replace": {"type": "boolean", "default": False}},
        "proxy.status": {},
    }
    toolset = ToolRegistry.default().toolset([FakeMailbox(), FakeNumber(), FakeVault(), proxy])
    tools = toolset.tools(FakeProxyDevice())
    assert {tool.name for tool in tools} == expected.keys()
    for tool in tools:
        schema = tool.input_schema
        assert schema["additionalProperties"] is False
        properties = {
            key: {k: v for k, v in prop.items() if k != "title"}
            for key, prop in schema["properties"].items()
        }
        assert properties == expected[tool.name]
        assert schema.get("required", []) == [
            name for name, spec in properties.items() if "default" not in spec
        ]


def test_context_contains_only_public_facts(proxy):
    toolset = ToolRegistry.default().toolset(
        {
            "work_mail": FakeMailbox(),
            "work_sms": FakeNumber(),
            "work_vault": FakeVault(),
            "work_proxy": proxy,
        }
    )
    context = asyncio.run(toolset.context())
    assert context == [
        ContextItem("work_mail", "mailbox", {"address": "work@example.test"}),
        ContextItem("work_sms", "phone_number", {"phone_number": "+15550001001"}),
        ContextItem(
            "work_vault",
            "credentials",
            {
                "package": "example.app",
                "credential_names": ["work-mail", "another_login"],
            },
        ),
        ContextItem(
            "work_proxy",
            "proxy",
            {"product": "Example residential", "country": "DE"},
        ),
    ]
    assert "never-record-this" not in repr(context)
    assert "proxy-1" not in repr(context)


def test_context_flattens_public_items_in_binding_order():
    class Vault(FakeVault):
        async def lookup(self, credential_name, *, field=None, package_name=ANY_PACKAGE) -> Secret:
            pytest.fail("prompt context must not look up credential values")

    class MailBinding(resources.MailboxTools):
        async def context(self) -> list[ContextItem]:
            return [
                *await super().context(),
                ContextItem(self.name, "label", {"tag": "work"}),
            ]

    catalog = ToolRegistry.default().with_tools(FakeMailbox, MailBinding)
    toolset = catalog.toolset({"z_vault": Vault(), "a_mail": FakeMailbox()})
    assert asyncio.run(toolset.context()) == [
        ContextItem(
            "z_vault",
            "credentials",
            {
                "package": "example.app",
                "credential_names": ["work-mail", "another_login"],
            },
        ),
        ContextItem("a_mail", "mailbox", {"address": "work@example.test"}),
        ContextItem("a_mail", "label", {"tag": "work"}),
    ]


def test_binding_repr_never_includes_resource_repr():
    class SecretBearingVault(FakeVault):
        def __repr__(self):
            return "private-resource-canary"

    binding = ToolRegistry.default().toolset([SecretBearingVault()]).bindings[0]
    assert "private-resource-canary" not in repr(binding)


@pytest.mark.parametrize("name", ["", "UPPER", "1start", "a-b", "a" * 33, "a\n", 42])
def test_prefix_is_validated_at_binding(name):
    with pytest.raises(ToolCompilationError, match="prefix"):
        ToolRegistry.default().toolset({name: FakeMailbox()})


def test_proxy_tools_use_only_the_explicit_native_target(proxy):
    target, other = FakeProxyDevice(), FakeProxyDevice()
    toolset = ToolRegistry.default().toolset([proxy])
    apply, status = toolset.tools(target)
    assert [tool.name for tool in toolset.tools(None)] == ["proxy.status"]

    async def invoke():
        with pytest.raises(ToolArgumentsError):
            await apply.invoke({"device": "other"})
        await apply.invoke({"replace": True})
        assert await status.invoke({}) == "active"

    asyncio.run(invoke())
    assert target.calls == [
        ("set_proxy", proxy, True),
    ]
    assert other.calls == []


def test_proxy_apply_defaults_to_not_replacing(proxy):
    target = FakeProxyDevice()
    apply, *_ = ToolRegistry.default().toolset([proxy]).tools(target)
    assert asyncio.run(apply.invoke({})) is None
    assert target.calls == [("set_proxy", proxy, False)]


def test_mailbox_without_history_only_offers_verification_codes():
    class CodesOnly(Mailbox):
        id = None
        address = None

        async def wait_for_otp(self, *, sender=None, timeout=60, after=None):
            return "1234"

    (tool,) = ToolRegistry.default().toolset([CodesOnly()]).tools(None)
    assert tool.name == "email.wait_for_otp"
    assert asyncio.run(tool.invoke({})) == "1234"


def test_vault_without_device_only_offers_safe_metadata():
    (tool,) = ToolRegistry.default().toolset([FakeVault()]).tools(None)
    assert tool.name == "vault.list"
    assert asyncio.run(tool.invoke({"package": "other.app"})) == []


def test_legacy_unscoped_selector_requires_a_provider_with_known_scope():
    class UnknownScope(Credentials):
        id = None

        async def lookup(self, credential_name, *, field=None, package_name=None) -> Secret:
            pytest.fail("must not type a credential from an unverified scope")

    async def invoke():
        async with fake_device() as device:
            tool, _ = ToolRegistry.default().toolset([UnknownScope()]).tools(device)
            with pytest.raises(ToolInvocationError):
                await tool.invoke({"name": "login", "unscoped": True})

    asyncio.run(invoke())


def test_scoped_local_credential_references_select_exact_package():
    class LocalVault(Credentials):
        id = None
        credential_names = ("login", "login", "login")
        entries = (
            CredentialEntry("login", ("password",), None),
            CredentialEntry("login", ("password",), None, package_name="example.app"),
            CredentialEntry("login", ("password",), None, package_name="other.app"),
            CredentialEntry("login", ("passcode",), None, package_name="ambiguous.app"),
            CredentialEntry("login", ("passcode",), None, package_name="ambiguous.app"),
            CredentialEntry("unique", ("password",), None, package_name="other.app"),
        )

        async def lookup(self, credential_name, *, field=None, package_name=ANY_PACKAGE) -> Secret:
            return Secret(
                {
                    ("login", None, "password"): "flat-canary",
                    ("login", "example.app", None): "app-canary",
                    ("unique", ANY_PACKAGE, "password"): "any-canary",
                }[credential_name, package_name, field]
            )

    typed = []

    class RecordingDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            typed.append(text)
            return await super().input_text(text, **kwargs)

    driver = RecordingDriver()
    resource = LocalVault()

    async def invoke():
        async with fake_device(driver=driver) as device:
            canonical, listing = ToolRegistry.default().toolset([resource]).tools(device)
            assert await listing.invoke({"package": "example.app"}) == [
                {"package": "example.app", "name": "login", "fields": ["password"]}
            ]
            assert canonical.name == "vault.type_secret"
            await canonical.invoke({"name": "login", "package": "example.app"})
            await canonical.invoke({"name": "login", "field": "password", "unscoped": True})
            await canonical.invoke({"name": "unique", "field": "password"})
            for arguments in (
                {"package": "missing.app"},
                {"package": "ambiguous.app"},
                {"package": "example.app", "field": "username"},
                {"package": "example.app", "unscoped": True},
            ):
                with pytest.raises(ToolInvocationError) as error:
                    await canonical.invoke({"name": "login", **arguments})
                assert error.value.code == "CredentialFieldNotFound"

    asyncio.run(invoke())
    assert typed == [
        "app-canary",
        "flat-canary",
        "any-canary",
    ]


class Payload(BaseModel):
    value: int


@dataclass
class Report:
    count: int


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


def test_explicit_tool_exposes_schemas_and_invokes_with_typed_arguments():
    class SummarizeArguments(NoArguments):
        query: str
        limit: int
        ratio: float
        unread: bool
        labels: list[str]
        payload: Payload
        report: Report
        folder: Literal["inbox", "drafts"] = "inbox"
        skip: int | None = None

    async def summarize(*, payload: Payload, report: Report, **kwargs) -> Report:
        return Report(payload.value + report.count)

    tool = resources.Tool(
        "mail.summarize",
        SummarizeArguments,
        summarize,
        returns=Report,
        description="Summarize matching messages. Include the selected folder.",
    )
    assert isinstance(tool, resources.Tool)
    assert tool.name == "mail.summarize"
    assert tool.description == "Summarize matching messages. Include the selected folder."
    schema = tool.input_schema
    props = schema["properties"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == [
        "query",
        "limit",
        "ratio",
        "unread",
        "labels",
        "payload",
        "report",
    ]
    assert {
        name: props[name]["type"] for name in ("query", "limit", "ratio", "unread", "labels")
    } == {
        "query": "string",
        "limit": "integer",
        "ratio": "number",
        "unread": "boolean",
        "labels": "array",
    }
    assert props["labels"]["items"] == {"type": "string"}
    assert props["folder"]["enum"] == ["inbox", "drafts"]
    assert props["folder"]["default"] == "inbox"
    assert props["skip"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert schema["$defs"]["Payload"]["properties"]["value"]["type"] == "integer"
    assert tool.output_schema["properties"]["count"]["type"] == "integer"
    assert asyncio.run(
        tool.invoke(
            dict(
                query="go",
                limit=1,
                ratio=0.5,
                unread=True,
                labels=["work"],
                payload={"value": 4},
                report={"count": 2},
            )
        )
    ) == {"count": 6}


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"count": "private-canary"},
        {"count": 1, "extra": True},
        [],
        {1: 1},
        {"count": float("nan")},
    ],
)
def test_input_rejected_before_call(arguments):
    class CountArguments(NoArguments):
        count: int

    async def set_count(count: int) -> None:
        pytest.fail("invalid arguments reached the body")

    tool = resources.Tool("extension.set_count", CountArguments, set_count, returns=None)
    with pytest.raises(ToolArgumentsError, match="extension.set_count") as caught:
        asyncio.run(tool.invoke(arguments))
    assert caught.value.__context__ is None and "private-canary" not in str(caught.value)


def test_wrong_output_is_a_safe_invocation_error():
    async def count() -> str:
        return "wrong output canary"

    tool = resources.Tool("extension.count", NoArguments, count, returns=int)
    with pytest.raises(ToolInvocationError) as captured:
        asyncio.run(tool.invoke({}))
    assert "wrong output canary" not in repr(captured.value)
    assert captured.value.__context__ is None


@pytest.mark.parametrize("cloud", [False, True])
def test_invocation_error_exposes_safe_failure_code(cloud):
    import httpx
    from mobilerun_sdk import APIStatusError

    async def fail() -> None:
        if cloud:
            raise APIStatusError(
                "sensitive-canary",
                response=httpx.Response(402, request=httpx.Request("POST", "https://sdk.test")),
                body={"code": "payment_required"},
            )
        raise ValueError("sensitive-canary")

    tool = resources.Tool("extension.fail", NoArguments, fail, returns=None)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.invoke({}))
    assert caught.value.code == ("APIStatusError" if cloud else "ValueError")
    assert "sensitive-canary" not in str(caught.value)
    assert "sensitive-canary" not in caught.value.code


def test_invocation_error_never_trusts_caller_supplied_code():
    async def fail() -> None:
        raise ToolInvocationError("secret-message", code="secret-canary")

    tool = resources.Tool("extension.fail", NoArguments, fail, returns=None)
    with pytest.raises(ToolInvocationError) as caught:
        asyncio.run(tool.invoke({}))
    assert caught.value.code == "ToolInvocationError"
    assert "secret-canary" not in str(caught.value)


def test_validate_returns_typed_values_without_dispatch():
    class UpdateArguments(NoArguments):
        payload: Payload
        multiplier: int = 2

    async def update(payload: Payload, multiplier: int) -> None:
        pytest.fail("preflight invoked the tool")

    def reject_dispatch(info):
        pytest.fail(f"preflight attempted to dispatch {info.name}")

    tool = resources.Tool("extension.update", UpdateArguments, update, returns=None)
    with tool_dispatch_guard(reject_dispatch):
        values = tool.validate({"payload": {"value": 4}})
    assert dict(values) == {"payload": Payload(value=4), "multiplier": 2}


@pytest.mark.parametrize(
    "aliases",
    [{"alias": "wireText"}, {"validation_alias": "wireText", "serialization_alias": "outText"}],
    ids=["shared-alias", "separate-aliases"],
)
def test_tool_uses_validation_alias_on_the_wire(aliases):
    class SendArguments(NoArguments):
        text: Annotated[str, Field(**aliases)]
        suffix: str = "!"

    async def send(text: str, suffix: str) -> str:
        return text + suffix

    tool = resources.Tool("service.send", SendArguments, send, returns=str)
    assert set(tool.input_schema["properties"]) == {"wireText", "suffix"}
    assert asyncio.run(tool.invoke({"wireText": "ok"})) == "ok!"


@pytest.mark.parametrize("arguments", [None, object, {"a": str}])
def test_invalid_tool_model_fails_with_safe_declaration_error(arguments):
    async def work() -> None:
        pass

    with pytest.raises(ToolCompilationError, match="custom.work") as caught:
        resources.Tool("custom.work", arguments, work, returns=None)
    assert caught.value.__context__ is None


def test_sync_handler_is_rejected_at_declaration():
    def work() -> None:
        pass

    with pytest.raises(ToolCompilationError, match="async"):
        resources.Tool("custom.work", NoArguments, work, returns=None)
