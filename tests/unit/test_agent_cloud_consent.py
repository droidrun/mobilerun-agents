import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun.cli.app import cli
from mobilerun.cli.devices.base import selection
from mobilerun_core import AsyncMobilerun, Devices
from mobilerun_core.models.results import ExecutionResult

from mobilerun_agents import LocalAgentOperator
from mobilerun_agents.cli.agent import agent
from mobilerun_agents.cli.agent.helpers import local_run
from tests.unit.device_fixtures import fake_device

_connect = AsyncMobilerun.connect
_connect_device = Devices.connect


@pytest.fixture(autouse=True)
def configured_model(monkeypatch):
    monkeypatch.setattr(
        local_run,
        "build_setup",
        AsyncMock(return_value=SimpleNamespace(planner=None, selector=None)),
    )


def test_local_agent_can_attach_to_cloud_without_task_consent(
    monkeypatch, isolate_device_discovery
):
    monkeypatch.setenv("MOBILERUN_API_KEY", "test-key")
    phone = fake_device()
    connect = AsyncMock(return_value=phone)
    run = AsyncMock(return_value=ExecutionResult(success=True, answer="ok", device="phone-id"))
    monkeypatch.setattr(AsyncMobilerun, "connect", connect)
    monkeypatch.setattr(LocalAgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud", "--local"])
    assert result.exit_code == 0, result.output
    connect.assert_awaited_once_with("phone-id", backend="cloud")
    run.assert_awaited_once_with(phone, "goal", max_steps=None)


def test_explicit_cloud_target_requires_login_before_attachment(monkeypatch):
    operator = AsyncMock()
    monkeypatch.setattr(LocalAgentOperator, "do", operator)

    def deny_network(*args, **kwargs):
        pytest.fail("Unauthenticated agent attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(AsyncMobilerun, "connect", _connect)
    monkeypatch.setattr(Devices, "connect", _connect_device)
    arguments = ["agent", "run", "goal", "phone-id", "--cloud", "--local"]
    result = CliRunner().invoke(cli, arguments)
    assert result.exit_code == 1
    assert "Not logged in. Run `mobilerun account login`" in result.output
    operator.assert_not_called()


def test_local_agent_does_not_require_consent(monkeypatch, isolate_device_discovery):
    events = []

    class FakeClient:
        def __init__(self, **options):
            self.local = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def connect(self, serial, **options):
            events.append(("connect", serial))
            return fake_device()

    monkeypatch.setattr(selection, "core_session", FakeClient)
    run = AsyncMock(return_value=ExecutionResult(success=True, answer="ok", device="serial"))
    monkeypatch.setattr(LocalAgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "serial", "--android", "--local"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert events == [("connect", "serial")]
    run.assert_awaited_once()
