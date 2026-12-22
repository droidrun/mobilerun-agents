from importlib.metadata import EntryPoint

import pytest
from mobilerun_core import AsyncMobilerun, Operator, Resource
from mobilerun_core.models.results import ExecutionResult, ExpectationResult, ExpectationVerdict
from pydantic import BaseModel

from mobilerun_agents import ExternalOperator, ToolRegistry
from mobilerun_agents.config import OPERATOR_ENTRY_POINT_GROUP
from mobilerun_agents.errors import OperatorPluginError
from mobilerun_agents.utils.operators import plugins
from tests.unit.device_fixtures import fake_device

PLUGIN_API_VERSION = 1


class Count(BaseModel):
    items: int


class InventoryOperator(Operator):
    def __init__(self, *, resources=(), registry=None):
        self.resources = resources
        self.registry = registry
        self.checks = []
        self.calls = []
        self.result = ExecutionResult[Count](success=True, output=Count(items=3), device="demo")

    async def do(self, device, instruction, *, output=None, max_steps=None, timeout=None):
        for resource in self.resources:
            resource.check_bind(device)
        self.calls.append((device, instruction, output, max_steps, timeout))
        if output is ExpectationVerdict:
            return ExecutionResult[ExpectationVerdict](
                success=True, output=ExpectationVerdict(passed=True, reason="found"), device="demo"
            )
        return self.result

    async def expect(self, device, condition, **options):
        execution = await self.do(device, condition, output=ExpectationVerdict, **options)
        return ExpectationResult(
            passed=True, condition=condition, reason="found", execution=execution
        )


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
        entry = EntryPoint("inventory", f"{__name__}:fixture_plugin", OPERATOR_ENTRY_POINT_GROUP)

        def discover(group):
            assert group == OPERATOR_ENTRY_POINT_GROUP
            return {entry.name: entry}

        monkeypatch.setattr(plugins, "discover", discover)

    return install


@pytest.mark.anyio
async def test_external_operator_passes_resources_and_checks_once_per_invocation(install_plugin):
    instances = []
    supplied = []
    registry = ToolRegistry.default()

    class Plugin(InventoryOperator):
        def __init__(self, *, resources=(), registry=None):
            supplied.append((resources, registry))
            super().__init__(resources=resources, registry=registry)
            instances.append(self)

    install_plugin(Plugin)
    checks = []

    class Inventory(Resource):
        id = None

        def check_bind(self, device, *, native=True):
            checks.append(device)

    resource = Inventory()
    operator = ExternalOperator("inventory", resources=[resource], registry=registry)
    assert not instances
    async with fake_device() as device:
        first = await operator.do(device, "Count items", output=Count, max_steps=4, timeout=2.5)
        second = await operator.do(device, "Count again")
        expectation = await operator.expect(device, "Items exist", timeout=1.5)
        [plugin] = instances
        assert first is second is plugin.result
        assert expectation.passed and expectation.reason == "found"
        assert supplied == [([resource], registry)]
        assert checks == [device, device, device]
        assert all(call[0] is device for call in plugin.calls)
        assert [call[1:] for call in plugin.calls[:2]] == [
            ("Count items", Count, 4, 2.5),
            ("Count again", None, None, None),
        ]
        assert plugin.calls[2][2:] == (ExpectationVerdict, None, 1.5)


@pytest.mark.anyio
async def test_external_operator_passes_run_only_to_cloud_plugin(install_plugin):
    class Hosted(InventoryOperator):
        def __init__(self, run, /, *, resources, registry):
            super().__init__(resources=resources, registry=registry)
            assert run is session

    install_plugin(Hosted)
    async with AsyncMobilerun() as session:
        async with fake_device() as device:
            with pytest.raises(OperatorPluginError, match="requires a cloud run"):
                await ExternalOperator("inventory").do(device, "Count items")
            result = await ExternalOperator("inventory", run=session).do(device, "Count items")
    assert result.output == Count(items=3)


@pytest.mark.anyio
async def test_external_operator_rejects_bad_pairing_before_dispatch(install_plugin):
    checks = []

    class InvalidResource(Resource):
        id = None

        def check_bind(self, device, *, native=True):
            checks.append(device)
            raise ValueError("unsupported fixture device")

    class Plugin(InventoryOperator):
        def __init__(self, *, resources, registry):
            super().__init__(resources=resources)
            self.calls = None  # Any dispatch after preflight would fail.

    install_plugin(Plugin)
    async with fake_device() as device:
        with pytest.raises(OperatorPluginError, match="inventory"):
            await ExternalOperator("inventory", resources=[InvalidResource()]).do(
                device, "Count items"
            )
        assert len(checks) == 1 and checks[0] is device


@pytest.mark.anyio
@pytest.mark.parametrize(
    "plugin, match", [(Operator, "concrete Operator subclass"), (InvalidConstructor, "resources=")]
)
async def test_external_operator_validates_the_entry(install_plugin, plugin, match):
    install_plugin(plugin)
    async with fake_device() as device:
        with pytest.raises(OperatorPluginError, match=match):
            await ExternalOperator("inventory").do(device, "Count items")


@pytest.mark.anyio
async def test_external_operator_constructor_failure_is_value_free(install_plugin):
    class Plugin(InventoryOperator):
        def __init__(self, *, resources, registry):
            raise ValueError("private constructor details")

    install_plugin(Plugin)
    with pytest.raises(OperatorPluginError, match="inventory") as caught:
        await ExternalOperator("inventory").do("device", "goal")
    assert caught.value.__context__ is None
    assert "private constructor details" not in str(caught.value)


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["do", "expect"])
@pytest.mark.parametrize("mode", ["wrong", "secret"])
async def test_plugin_result_and_exception_boundary(install_plugin, method, mode):
    import traceback

    class Plugin(InventoryOperator):
        async def do(self, *args, **kwargs):
            if mode == "secret":
                raise RuntimeError("private-canary")
            return "invalid"

        async def expect(self, *args, **kwargs):
            if mode == "secret":
                raise RuntimeError("private-canary")
            return "invalid"

    install_plugin(Plugin)
    with pytest.raises(OperatorPluginError, match="inventory") as caught:
        await getattr(ExternalOperator("inventory"), method)("device", "goal")
    assert "private-canary" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None
