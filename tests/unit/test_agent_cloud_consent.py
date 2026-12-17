import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner
from mobilerun.cli.devices.base import selection
from mobilerun.cli.devices.cloud.resume import resume as resume_command
from mobilerun.cli.devices.utils import approval
from mobilerun.cli.devices.utils.connection import device as connection
from mobilerun_core import HitlDenied
from mobilerun_core.domains import CloudDevices

from mobilerun_agents import AgentOperator
from mobilerun_agents.cli.agent import agent
from tests.unit.device_fixtures import fake_device


@pytest.fixture(autouse=True)
def configured_model(monkeypatch):
    module = importlib.import_module("mobilerun_agents.cli.agent.run")
    monkeypatch.setattr(
        module, "build_setup", AsyncMock(return_value=SimpleNamespace(planner=None, selector=None))
    )


def test_cloud_agent_runs_without_additional_consent(monkeypatch, isolate_device_discovery):
    monkeypatch.setenv("MOBILERUN_API_KEY", "test-key")
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    phone = fake_device()
    connect = AsyncMock(return_value=phone)
    run = AsyncMock(return_value=SimpleNamespace(success=True, error=None, answer="ok"))
    monkeypatch.setattr(CloudDevices, "get", connect)
    monkeypatch.setattr(AgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 0, result.output
    connect.assert_awaited_once_with("phone-id")
    run.assert_awaited_once_with(phone, "goal", max_steps=None)
    prompt.assert_not_called()


def test_explicit_cloud_target_requires_login_before_attachment(monkeypatch):
    operator = AsyncMock()
    monkeypatch.setattr(AgentOperator, "do", operator)
    result = CliRunner().invoke(agent, ["run", "goal", "phone-id", "--cloud"])
    assert result.exit_code == 1
    assert "Not logged in. Run `mobilerun account login`" in result.output
    operator.assert_not_called()


def test_local_agent_does_not_require_consent(monkeypatch, isolate_device_discovery):
    monkeypatch.setattr(approval, "is_interactive", lambda: False)
    prompt = AsyncMock()
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    events = []

    class FakeClient:
        def __init__(self, *, hitl_gate, **options):
            self.gate = hitl_gate
            self.local = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def get(self, serial, **options):
            events.append(("connect", serial))
            return fake_device(hitl_gate=self.gate)

    monkeypatch.setattr(connection, "LocalDevices", FakeClient)
    run = AsyncMock(return_value=SimpleNamespace(success=True, error=None, answer="ok"))
    monkeypatch.setattr(AgentOperator, "do", run)
    result = CliRunner().invoke(agent, ["run", "goal", "serial", "--android"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert events == [("connect", "serial")]
    run.assert_awaited_once()
    prompt.assert_not_awaited()


@pytest.mark.parametrize(
    ("flags", "interactive", "answer", "allowed"),
    [
        ([], False, False, False),
        ([], True, False, False),
        ([], True, True, True),
        (["--yes"], False, False, True),
        (["-y"], True, False, True),
    ],
    ids=["noninteractive-denial", "prompt-refused", "prompt-approved", "yes", "short-yes"],
)
def test_potentially_paid_cloud_resume_requires_consent(
    monkeypatch, flags, interactive, answer, allowed
):
    monkeypatch.setattr(approval, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=answer)
    monkeypatch.setattr(approval, "confirm_prompt_async", prompt)
    resume = AsyncMock()
    client = Mock()
    client.with_options.return_value.devices.resume = resume
    monkeypatch.setattr(selection, "cloud_client", lambda **kwargs: nullcontext(client))
    result = CliRunner().invoke(resume_command, ["phone-id", *flags])

    assert result.exit_code == (0 if allowed else 1), (result.output, result.exception)
    if allowed:
        client.with_options.assert_called_once_with(max_retries=0)
        resume.assert_awaited_once_with("phone-id")
    else:
        client.with_options.assert_not_called()
        resume.assert_not_called()
        assert isinstance(result.exception, HitlDenied)
        assert ("not approved" if interactive else "pass --yes") in str(result.exception)
    if interactive and not flags:
        prompt.assert_awaited_once_with(
            "Approve device resume?\n"
            "Phone time uses included credits first, then prepaid credits and permitted paid overage.",
            default=True,
        )
    else:
        prompt.assert_not_awaited()
