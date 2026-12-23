from copy import copy
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from mobilerun.core.extensions import Extension
from mobilerun.core.operator import CloudAgentOperator, Operator
from mobilerun.core.operator.helpers import plugins
from mobilerun.errors.operator_plugins import OperatorPluginError
from mobilerun.models.results import ExecutionResult, ExpectationVerdict
from mobilerun_core.testing import FakeMailbox
from pydantic import BaseModel

from mobilerun_agents import ExternalOperator, MobilerunAgent
from tests.unit.device_fixtures import fake_device

PLUGIN_API_VERSION = 1


class Count(BaseModel):
    items: int


class InventoryOperator(Operator):
    def __init__(self, *, extensions=()):
        super().__init__(tools=extensions)
        self.checks = []
        self.calls = []
        self.result = ExecutionResult[Count](success=True, output=Count(items=3), device="demo")

    def check(self, device):
        self.checks.append(device)

    async def _execute(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        self.calls.append((device, instruction, output, max_steps, timeout))
        if output is ExpectationVerdict:
            return ExecutionResult[ExpectationVerdict](
                success=True, output=ExpectationVerdict(passed=True, reason="found"), device="demo"
            )
        return self.result


class InvalidConstructor(InventoryOperator):
    def __init__(self, required):
        pytest.fail("signature must be checked before construction")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def install_plugin(monkeypatch):
    def install(plugin):
        monkeypatch.setitem(globals(), "fixture_plugin", plugin)
        entry = EntryPoint("inventory", f"{__name__}:fixture_plugin", "mobilerun.operators")

        def discover(group):
            assert group == "mobilerun.operators"
            return {entry.name: entry}

        monkeypatch.setattr(plugins, "discover", discover)

    return install


@pytest.mark.anyio
async def test_external_operator_passes_extensions_and_checks_once_per_invocation(install_plugin):
    instances = []
    supplied = []

    class Plugin(InventoryOperator):
        def __init__(self, *, extensions=()):
            supplied.append(extensions)
            super().__init__(extensions=extensions)
            instances.append(self)

    install_plugin(Plugin)
    extension = Extension()
    operator = ExternalOperator("inventory", tools=[extension])
    copy(operator)
    assert not instances
    async with fake_device() as device:
        first = await operator.do(device, "Count items", output=Count, max_steps=4, timeout=2.5)
        second = await operator.do(device, "Count again")
        expectation = await operator.expect(device, "Items exist", timeout=1.5)
        [plugin] = instances
        assert first is second is plugin.result
        assert expectation.passed and expectation.reason == "found"
        assert supplied[0] == operator.extensions == plugin.extensions
        assert plugin.extensions == (extension,)
        assert len(plugin.checks) == 3 and all(checked is device for checked in plugin.checks)
        assert all(call[0] is device for call in plugin.calls)
        assert [call[1:] for call in plugin.calls[:2]] == [
            ("Count items", Count, 4, 2.5),
            ("Count again", None, None, None),
        ]
        assert plugin.calls[2][2:] == (ExpectationVerdict, None, 1.5)


@pytest.mark.filterwarnings("error:extensions= is deprecated:DeprecationWarning")
def test_external_agent_subclass_receives_extensions(install_plugin):
    class Plugin(MobilerunAgent):
        def __init__(self, *, extensions):
            super().__init__(tools=extensions)

    install_plugin(Plugin)
    mailbox = FakeMailbox()
    wrapper = ExternalOperator("inventory", tools=[mailbox])

    assert {tool.name for tool in wrapper._operator.tools()} == {
        "mailbox_messages",
        "mailbox_wait_for_otp",
    }


@pytest.mark.filterwarnings("error:extensions= is deprecated:DeprecationWarning")
def test_external_plugin_with_inherited_agent_constructor_does_not_warn(install_plugin):
    class Plugin(MobilerunAgent):
        pass

    install_plugin(Plugin)
    wrapper = ExternalOperator("inventory", tools=[FakeMailbox()])

    assert {tool.name for tool in wrapper._operator.tools()} == {
        "mailbox_messages",
        "mailbox_wait_for_otp",
    }


def test_external_legacy_extensions_warn_and_preserve_mailbox_tools(install_plugin):
    install_plugin(InventoryOperator)
    mailbox = FakeMailbox()

    with pytest.warns(DeprecationWarning, match="pass the same items in tools=") as caught:
        legacy = ExternalOperator("inventory", extensions=[mailbox])

    (warning,) = caught
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
    current = ExternalOperator("inventory", tools=[mailbox])
    assert legacy._operator.selection == current._operator.selection == (mailbox,)


@pytest.mark.anyio
async def test_external_operator_rejects_bad_pairing_before_dispatch(install_plugin):
    checks = []

    class Plugin(InventoryOperator):
        def check(self, device):
            checks.append(device)
            raise ValueError("unsupported fixture device")

        async def _execute(self, *args, **kwargs):
            pytest.fail("must not dispatch after a failed device check")

    install_plugin(Plugin)
    async with fake_device() as device:
        with pytest.raises(ValueError, match="unsupported fixture device"):
            await ExternalOperator("inventory").do(device, "Count items")
        assert len(checks) == 1 and checks[0] is device


@pytest.mark.anyio
@pytest.mark.parametrize(
    "plugin, match",
    [(Operator, "concrete Operator subclass"), (InvalidConstructor, "tools= or extensions=")],
)
async def test_external_operator_uses_framework_entry_validation(install_plugin, plugin, match):
    install_plugin(plugin)
    async with fake_device() as device:
        with pytest.raises(OperatorPluginError, match=match):
            await ExternalOperator("inventory").do(device, "Count items")


@pytest.mark.anyio
async def test_external_operator_forwards_original_selection(install_plugin):
    supplied = []

    class Plugin(InventoryOperator):
        def __init__(self, *, extensions):
            supplied.append(extensions)
            super().__init__(extensions=extensions)

    install_plugin(Plugin)
    async with fake_device() as device:
        for selection in (None, [], ()):
            await ExternalOperator("inventory", tools=selection).do(device, "Count items")
        assert supplied == [(), (), ()]

        tap = device.tap
        grants = [tap]
        selected = ExternalOperator("inventory", tools=grants)
        grants.clear()
        await copy(selected).do(device, "Tap")
        assert supplied[-1] is selected.selection
        [action] = supplied[-1]
        assert action is tap


@pytest.mark.anyio
async def test_external_cloud_plugin_distinguishes_omitted_and_empty_selection(install_plugin):
    supplied = []

    class Plugin(CloudAgentOperator):
        def __init__(self, *, extensions):
            supplied.append(extensions)

        async def do(self, device, instruction, **kwargs):
            return ExecutionResult(success=True, device="demo")

    install_plugin(Plugin)
    async with fake_device() as device:
        for selection in (None, ()):
            assert (
                await ExternalOperator("inventory", tools=selection).do(device, "Finish")
            ).success
    assert supplied == [None, ()]


@pytest.mark.anyio
async def test_external_copy_binds_plugin_to_its_own_device(install_plugin):
    from mobilerun_core.testing import FakeTasks

    from tests.unit.device_fixtures import FakeDriver

    class Plugin(InventoryOperator):
        async def _execute(self, device, instruction, **kwargs):
            [run] = self.tools()
            await run.invoke({"task": instruction})
            return self.result

    install_plugin(Plugin)
    tasks = FakeTasks()
    original = ExternalOperator("inventory", tools=[tasks.run])
    async with (
        fake_device(driver=FakeDriver(device_id="first")) as first,
        fake_device(driver=FakeDriver(device_id="second")) as second,
    ):
        first.cloud_resolvable = second.cloud_resolvable = True
        await original.do(first, "one")
        await copy(original).do(second, "two")
        await original.do(first, "three")
    assert tasks.calls == [
        {"device_id": "first", "task": "one"},
        {"device_id": "second", "task": "two"},
        {"device_id": "first", "task": "three"},
    ]


@pytest.mark.anyio
async def test_external_operator_snapshots_mixed_grants_before_dispatch(install_plugin):
    import httpx
    from mobilerun_sdk import AsyncMobilerun
    from mobilerun_sdk.sdk import AsyncPhoneNumberManager

    instances = []

    class Plugin(InventoryOperator):
        def __init__(self, *, extensions):
            super().__init__(extensions=extensions)
            instances.append(self)

    install_plugin(Plugin)
    async with (
        AsyncMobilerun(
            api_key="offline",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail())),
        ) as client,
        fake_device() as device,
    ):
        number = AsyncPhoneNumberManager(client).from_id("selected")
        operator = ExternalOperator("inventory", tools=[Extension(name="bench"), number])
        number.id = "unselected"
        await copy(operator).do(device, "Count copy")
        await operator.do(device, "Count items")
        [plugin] = instances
        assert [extension.name for extension in plugin.extensions] == ["bench", "extensions"]
        messages = next(tool for tool in plugin.tools() if tool.name == "phone_number_messages")
        assert messages.input_schema["properties"]["id"]["const"] == "selected"
