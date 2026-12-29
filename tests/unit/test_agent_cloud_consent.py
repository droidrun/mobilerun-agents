from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from mobilerun.cli.app import cli
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun.models.results import ExecutionResult
from mobilerun_core.domains import CloudDevices

from mobilerun_agents import MobilerunAgent
from mobilerun_agents.cli.agent import adapter
from tests.unit.device_fixtures import fake_device


@pytest.fixture(autouse=True)
def configured_model(monkeypatch):
    monkeypatch.setattr(
        adapter, "build_setup", AsyncMock(return_value=SimpleNamespace(planner=None, selector=None))
    )


def test_cloud_agent_runs_without_additional_consent(monkeypatch, isolate_device_discovery):
    monkeypatch.setenv("MOBILERUN_API_KEY", "test-key")
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    phone = fake_device()
    connect = AsyncMock(return_value=phone)
    run = AsyncMock(return_value=ExecutionResult(success=True, answer="ok", device="fake"))
    monkeypatch.setattr(CloudDevices, "get", connect)
    monkeypatch.setattr(MobilerunAgent, "do", run)
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 0, result.output
    connect.assert_awaited_once_with("phone-id")
    run.assert_awaited_once_with(phone, "goal", max_steps=None)
    prompt.assert_not_called()


def test_explicit_cloud_target_requires_login_before_attachment(monkeypatch):
    operator = AsyncMock()
    monkeypatch.setattr(MobilerunAgent, "do", operator)
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 1
    assert "Not logged in. Run `mobilerun account login`" in result.output
    operator.assert_not_called()


def test_local_agent_does_not_require_consent(monkeypatch, isolate_device_discovery):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    events = []

    class FakeClient:
        async def get(self, serial, **options):
            events.append(("connect", serial))
            return fake_device()

    monkeypatch.setattr(connection, "LocalDevices", FakeClient)
    run = AsyncMock(return_value=ExecutionResult(success=True, answer="ok", device="fake"))
    monkeypatch.setattr(MobilerunAgent, "do", run)
    result = CliRunner().invoke(cli, ["agent", "run", "goal", "serial", "--android"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert events == [("connect", "serial")]
    run.assert_awaited_once()
    prompt.assert_not_awaited()
