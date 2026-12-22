import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from click.testing import CliRunner
from mobilerun.cli.app import cli
from mobilerun_sdk.types.task_retrieve_response import Task


def test_root_registers_only_agent_group():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "agent" in result.output
    assert CliRunner().invoke(cli, ["operator", "--help"]).exit_code == 2
    assert CliRunner().invoke(cli, ["task", "--help"]).exit_code != 0


def test_run_help_describes_submit_and_followup():
    result = CliRunner().invoke(cli, ["agent", "run", "--help"])
    assert result.exit_code == 0
    assert "task ID" in result.output
    assert "agent status TASK_ID" in " ".join(result.output.split())


def test_billing_listing_includes_only_cloud_agent_runs():
    result = CliRunner().invoke(cli, ["billing", "commands", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [
        (row["command"], row["charges"]) for row in rows if row["command"].startswith("agent ")
    ] == [("agent run", "cloud runs: cloud task credits")]


def test_run_text_reports_how_to_follow_task(monkeypatch):
    from mobilerun_agents.cli.agent import run as commands

    service = SimpleNamespace(submit=AsyncMock(return_value="task-1"))

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(operators=SimpleNamespace(cloud=lambda: service))

    monkeypatch.setattr(commands, "open_client", open_client)
    monkeypatch.setattr(commands, "CloudAgentOperator", lambda _: service)
    result = CliRunner().invoke(cli, ["agent", "run", "go", "--device", "phone", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Task ID: task-1" in result.output
    assert "mobilerun agent status task-1" in result.output


def test_agent_list_uses_namespace(monkeypatch):
    from mobilerun_agents.cli.agent import list as commands

    async def empty(**kwargs):
        for item in ():
            yield item

    service = Mock(list=Mock(side_effect=empty))

    @asynccontextmanager
    async def open_client(**kwargs):
        yield object()

    monkeypatch.setattr(commands, "open_client", open_client)
    monkeypatch.setattr(commands, "CloudTasks", lambda _: service)
    result = CliRunner().invoke(cli, ["agent", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == []
    service.list.assert_called_once_with(status=None, limit=50)


def test_cancelled_submit_exits_without_result(monkeypatch):
    from mobilerun_agents.cli.agent import run as commands

    service = SimpleNamespace(submit=AsyncMock(side_effect=asyncio.CancelledError))

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
            operators=SimpleNamespace(cloud=lambda: service),
        )

    monkeypatch.setattr(commands, "open_client", open_client)
    monkeypatch.setattr(commands, "CloudAgentOperator", lambda _: service)
    result = CliRunner().invoke(cli, ["agent", "run", "go", "--device", "phone", "--yes", "--json"])
    assert result.exit_code == 130
    assert result.stdout == ""


def test_status_gets_requested_task(monkeypatch):
    from mobilerun_agents.cli.agent import status as commands

    state = Task(
        id="task-1",
        deviceId="phone",
        displayId=0,
        llmModel="fixture-model",
        ownerId="owner",
        status="running",
        terminal=False,
        task="go",
        tmpDevice=False,
        userId="user",
    )
    get = AsyncMock(return_value=state)

    @asynccontextmanager
    async def open_client(**kwargs):
        yield object()

    monkeypatch.setattr(commands, "open_client", open_client)
    monkeypatch.setattr(commands, "CloudTasks", lambda _: Mock(get=get))
    result = CliRunner().invoke(cli, ["agent", "status", "task-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["state"] == "running"
    get.assert_awaited_once_with("task-1")
