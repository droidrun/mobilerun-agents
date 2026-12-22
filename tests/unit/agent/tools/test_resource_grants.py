from contextlib import aclosing

import httpx
import pytest
from mobilerun.core.credentials import DictCredentials
from mobilerun_core import AsyncDevice, AsyncMobilerun, Mailbox, Resource, Secret
from mobilerun_core.models.credentials import VaultEntry
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_sdk import AsyncMobilerun as SDK

from mobilerun_agents import CloudAgentOperator, LocalAgentOperator, ToolRegistry
from mobilerun_agents.agent.tools.resources import ResourceTools
from mobilerun_agents.agent.tools.resources.credentials import CredentialTools
from mobilerun_agents.errors import ToolCompilationError, UnsupportedResourceError
from tests.unit.agent.tools.test_resource_adapters import FakeNumber
from tests.unit.device_fixtures import FakeDriver, fake_device


class Inbox(Mailbox):
    id = None
    address = "work@example.test"

    async def wait_for_otp(self, *, sender=None, timeout=60, after=None):
        assert after is None
        return "1234"

    async def export_all(self) -> str:
        return "internal"


@pytest.mark.anyio
async def test_bound_method_grants_only_its_declared_operation():
    inbox = Inbox()
    operator = LocalAgentOperator(resources={"mailbox": inbox.wait_for_otp})
    (tool,) = operator._toolset.tools(None)
    assert tool.name == "mailbox.wait_for_otp"
    assert set(tool.input_schema["properties"]) == {"sender", "timeout"}
    assert await tool.invoke({}) == "1234"


@pytest.mark.parametrize("method", ["aclose", "on_close", "export_all"])
def test_bound_method_cannot_bypass_the_interface(method):
    with pytest.raises(ToolCompilationError, match=method):
        LocalAgentOperator(resources=[getattr(Inbox(), method)])


class Inventory(Resource):
    id = None

    async def count(self, device: AsyncDevice, *, zones: tuple[str, ...] = ("west",)) -> int:
        return len(zones) if device.info().platform else 0

    async def lookup_secret(self) -> list[Secret]:
        raise AssertionError("must not expose credential values")

    async def delete_item(self, item: str) -> None:
        raise AssertionError("must not expose deletes")

    async def label(self) -> str:
        return "stock"


class InventoryTools(ResourceTools[Inventory]):
    family = "inventory"


@pytest.mark.anyio
async def test_custom_resource_injects_device_and_omits_non_scalar_defaults():
    registry = ToolRegistry.default().with_tools(Inventory, InventoryTools)
    inventory = Inventory()
    operator = LocalAgentOperator(resources=[inventory.count], registry=registry)
    assert not operator._toolset.tools(None)
    (tool,) = operator._toolset.tools(fake_device())
    assert tool.name == "inventory.count"
    assert tool.input_schema["properties"] == {}
    assert await tool.invoke({}) == 1


def test_distinct_bound_methods_share_the_same_resource_prefix():
    registry = ToolRegistry.default().with_tools(Inventory, InventoryTools)
    inventory = Inventory()
    toolset = registry.toolset([inventory.count, inventory.label])
    assert toolset.resources == (inventory,)
    assert {tool.name for tool in toolset.tools(fake_device())} == {
        "inventory.count",
        "inventory.label",
    }


@pytest.mark.parametrize("method", ["delete_item", "lookup_secret"])
def test_custom_secrets_and_destructive_methods_cannot_be_granted(method):
    registry = ToolRegistry.default().with_tools(Inventory, InventoryTools)
    inventory = Inventory()
    with pytest.raises(ToolCompilationError, match=method):
        registry.toolset([getattr(inventory, method)])
    assert {tool.name for tool in registry.toolset([inventory]).tools(fake_device())} == {
        "inventory.count",
        "inventory.label",
    }


def test_required_non_scalar_argument_fails_at_binding():
    class Catalog(Resource):
        id = None

        async def labels(self, tags: list[str]) -> int:
            return len(tags)

    class CatalogTools(ResourceTools[Catalog]):
        family = "catalog"

    registry = ToolRegistry.default().with_tools(Catalog, CatalogTools)
    with pytest.raises(ToolCompilationError, match="tags.*JSON scalar"):
        LocalAgentOperator(resources=[Catalog()], registry=registry)


def test_custom_prefix_registration_cannot_unproject_sms_bodies():
    class NumberTools(ResourceTools[FakeNumber]):
        family = "recovery"

    catalog = ToolRegistry.default().with_tools(FakeNumber, NumberTools)
    number = FakeNumber()
    assert {tool.name for tool in catalog.toolset([number]).tools(None)} == {
        "recovery.wait_for_code",
    }
    with pytest.raises(ToolCompilationError, match="messages"):
        catalog.toolset([number.messages])


@pytest.mark.anyio
async def test_bound_vault_typing_does_not_grant_listing_or_lookup():
    driver = FakeDriver()
    async with aclosing(DictCredentials({"test": "fixture-secret"})) as vault:
        async with fake_device(driver=driver) as device:
            operator = LocalAgentOperator(resources=[vault.type_secret])
            (tool,) = operator._toolset.tools(device)
            assert tool.name == "vault.type_secret"
            assert await tool.invoke({"name": "test"}) is None
            assert [name for name, *_ in driver.calls].count("input_text") == 1
        with pytest.raises(ToolCompilationError, match="lookup"):
            LocalAgentOperator(resources=[vault.lookup])


@pytest.mark.anyio
@pytest.mark.parametrize("register_concrete_interface", [False, True])
async def test_cloud_vault_exposes_only_metadata_and_core_typing(register_concrete_interface):
    def reject_request(request):
        pytest.fail("Binding or listing cached metadata must not call the SDK")

    catalog = ToolRegistry.default()
    if register_concrete_interface:
        catalog = catalog.with_tools(CloudCredentials, CredentialTools)

    async with (
        SDK(
            api_key="fixture",
            base_url="https://api.example.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject_request)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
        aclosing(
            CloudCredentials._from_api(
                run._run_context,
                "app",
                [
                    VaultEntry("app", "login", {"password": "never-expose"}),
                ],
            )
        ) as vault,
    ):
        operator = LocalAgentOperator(resources=[vault], registry=catalog)
        tools = {tool.name: tool for tool in operator._toolset.tools(fake_device())}
        assert tools.keys() == {"vault.list", "vault.type_secret"}
        assert await tools["vault.list"].invoke({}) == [
            {"package": "app", "name": "login", "fields": ["password"]},
        ]
        for method in (vault.lookup, vault.update, vault.delete):
            with pytest.raises(ToolCompilationError, match=method.__name__):
                LocalAgentOperator(resources=[method], registry=catalog)


@pytest.mark.anyio
async def test_real_cloud_mailbox_generates_safe_tools_and_hosted_rejects_method_grants():
    calls = []

    def respond(request):
        assert request.method == "GET"
        path = request.url.path
        calls.append(path)
        if path == "/mailboxes/m1":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "m1",
                        "address": "work@example.test",
                        "status": "active",
                    }
                },
            )
        if path == "/mailboxes/m1/otp":
            assert request.url.params["sender"] == "sender@example.test"
            return httpx.Response(200, json={"data": {"code": "012345"}})
        assert path == "/mailboxes/m1/messages"
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "message-1",
                        "mailboxId": "m1",
                        "fromAddress": "sender@example.test",
                        "receivedAt": "2026-12-17T00:00:00Z",
                        "hasOtp": True,
                        "preview": "private-preview",
                        "subject": "private-subject",
                    }
                ],
                "nextCursor": None,
            },
        )

    async with (
        SDK(
            api_key="fixture",
            base_url="https://api.example.test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
    ):
        mailbox = await run.mailboxes.connect("m1")
        try:
            with pytest.raises(UnsupportedResourceError, match="local-only"):
                CloudAgentOperator(run, resources=[mailbox.wait_for_otp])
            with pytest.raises(ToolCompilationError, match="release"):
                LocalAgentOperator(resources=[mailbox.release])

            (wait,) = LocalAgentOperator(resources=[mailbox.wait_for_otp])._toolset.tools(None)
            assert await wait.invoke({"sender": "sender@example.test"}) == "012345"

            (history,) = LocalAgentOperator(resources=[mailbox.messages])._toolset.tools(None)
            assert await history.invoke({}) == [
                {
                    "id": "message-1",
                    "mailbox_id": "m1",
                    "has_otp": True,
                    "from_address": "sender@example.test",
                    "received_at": "2026-12-17T00:00:00+00:00",
                }
            ]
        finally:
            await mailbox.aclose()
    assert calls == ["/mailboxes/m1", "/mailboxes/m1/otp", "/mailboxes/m1/messages"]
