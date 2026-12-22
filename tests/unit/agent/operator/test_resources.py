from unittest.mock import AsyncMock

import pytest
from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from mobilerun_core.errors.resources import ResourceClosed
from mobilerun_core.models.results import ExecutionResult, ExpectationVerdict
from mobilerun_core.resources.mailbox import CloudMailbox

from mobilerun_agents import LocalAgentOperator, PlanningOperator, ToolRegistry
from mobilerun_agents.errors import (
    ExpectationFailed,
    ExpectationInconclusive,
    ToolCompilationError,
    UnsupportedResourceError,
)
from tests.unit.device_fixtures import fake_device


@pytest.mark.parametrize("operator_type", [LocalAgentOperator, PlanningOperator])
@pytest.mark.parametrize("method", ["do", "expect"])
def test_operator_binds_named_resource_to_core_preflight(operator_type, method):
    import asyncio

    from mobilerun_core import Resource

    from mobilerun_agents.agent.tools.resources import ResourceTools

    class ClosedResource(Resource):
        id = None

        def check_bind(self, device, *, native=True):
            raise ValueError("private-canary")

    class ClosedTools(ResourceTools[ClosedResource]):
        family = "closed"

    async def run():
        resource = ClosedResource()
        with pytest.raises(UnsupportedResourceError, match="ClosedResource"):
            operator_type(resources=[resource])
        operator = operator_type(
            resources={"inventory": resource},
            registry=ToolRegistry.default().with_tools(ClosedResource, ClosedTools),
        )
        async with fake_device() as device:
            with pytest.raises(ToolCompilationError, match="closed.*check_bind") as caught:
                await getattr(operator, method)(device, "Count items")
            assert "private-canary" not in str(caught.value)
            assert caught.value.__cause__ is None
            assert caught.value.__context__ is None
            with pytest.raises(TypeError, match="Unsupported operator options: resources"):
                await getattr(operator, method)(device, "Count items", resources=[resource])

    asyncio.run(run())


@pytest.mark.anyio
async def test_core_resource_binding_keeps_core_error():
    mailbox = CloudMailbox()
    await mailbox.aclose()
    async with fake_device() as device:
        with pytest.raises(ResourceClosed, match="Resource is closed"):
            await LocalAgentOperator(resources=[mailbox]).do(device, "Read messages")


@pytest.mark.anyio
@pytest.mark.parametrize("credential_type", [DictCredentials, EnvCredentials, FileCredentials])
async def test_closed_local_credentials_keep_core_error(credential_type, tmp_path):
    inputs = {
        DictCredentials: {},
        EnvCredentials: "UNUSED_TEST_CREDENTIAL_PREFIX_",
        FileCredentials: tmp_path / "credentials.yaml",
    }
    credentials = credential_type(inputs[credential_type])
    await credentials.aclose()
    async with fake_device() as device:
        with pytest.raises(ResourceClosed, match="Resource is closed"):
            await LocalAgentOperator(resources=[credentials]).do(device, "Check credentials")


@pytest.mark.anyio
@pytest.mark.parametrize("passed", [True, False, None])
async def test_expect_preserves_typed_verdicts(monkeypatch, passed):
    output = None if passed is None else ExpectationVerdict(passed=passed, reason="fixture")
    execution = ExecutionResult(success=True, device="memory", output=output)
    do = AsyncMock(return_value=execution)
    monkeypatch.setattr(LocalAgentOperator, "do", do)
    operator = LocalAgentOperator()
    device = fake_device()

    if passed is None:
        with pytest.raises(ExpectationInconclusive) as error:
            await operator.expect(device, "the count is 4", timeout=3)
        assert error.value.execution is execution
    elif not passed:
        with pytest.raises(ExpectationFailed) as error:
            await operator.expect(device, "the count is 4", timeout=3)
        assert error.value.reason == "fixture"
    else:
        result = await operator.expect(device, "the count is 4", timeout=3)
        assert result.passed and result.condition == "the count is 4"

    args, kwargs = do.call_args
    assert args[0] is device and "the count is 4" in args[1]
    assert kwargs == {"output": ExpectationVerdict, "timeout": 3}
