import json
from contextlib import asynccontextmanager
from importlib import import_module
from unittest.mock import AsyncMock, create_autospec

from click.testing import CliRunner
from mobilerun.cli.app import cli
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import AsyncMobilerun as SDK
from mobilerun_sdk.resources.tasks import AsyncTasksResource
from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskGetTrajectoryResponse,
    TaskListResponse,
    TaskRetrieveResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types.shared import PaginationMeta
from mobilerun_sdk.types.task_list_response import Item
from mobilerun_sdk.types.task_retrieve_response import Task


def test_commands_use_real_core_transport_with_fake_sdk(monkeypatch):
    task = dict(
        id="task-1",
        deviceId="phone",
        displayId=0,
        llmModel="fixture-model",
        ownerId="owner",
        status="running",
        task="Open settings",
        terminal=False,
        tmpDevice=False,
        userId="user",
    )
    sdk_runs = create_autospec(AsyncTasksResource, instance=True)
    sdk_runs.run.return_value = TaskRunResponse(id="task-1", status="running")
    sdk_runs.list.return_value = TaskListResponse(
        items=[Item(**task)],
        pagination=PaginationMeta(
            hasNext=False, hasPrev=False, page=1, pages=1, pageSize=50, total=1
        ),
    )
    sdk_runs.get_status.return_value = TaskGetStatusResponse(status="running", terminal=False)
    sdk_runs.retrieve.return_value = TaskRetrieveResponse(task=Task(**task))
    sdk_runs.stop.return_value = TaskStopResponse(cancelled=True)
    sdk_runs.get_trajectory.return_value = TaskGetTrajectoryResponse(trajectory=[])

    sdk = create_autospec(SDK, instance=True)
    sdk.tasks = sdk_runs
    sdk.with_options.return_value = sdk

    @asynccontextmanager
    async def open_client(**kwargs):
        async with AsyncMobilerun(client=sdk) as run:
            run.connect = AsyncMock(side_effect=AssertionError("device connection forbidden"))
            yield run

    for name in ("run", "list", "status", "trajectory", "stop"):
        command = import_module(f"mobilerun_agents.cli.agent.{name}")
        monkeypatch.setattr(command, "open_client", open_client)
    runner = CliRunner()

    result = runner.invoke(
        cli,
        ["agent", "run", "Open settings", "phone", "--yes", "--json"],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "task-1"}
    sdk_runs.run.assert_awaited_once_with(device_id="phone", task="Open settings")

    result = runner.invoke(cli, ["agent", "list", "--json"])
    assert result.exit_code == 0, result.output
    entry = json.loads(result.stdout)[0]
    assert entry["id"] == "task-1"
    assert entry["state"] == "running"
    assert entry["instruction"] == "Open settings"
    assert entry["device_id"] == "phone"
    assert entry["source"] == "cloud"
    sdk_runs.list.assert_awaited_once_with(page=1, page_size=50, status=None)
    sdk_runs.get_status.assert_not_awaited()

    result = runner.invoke(cli, ["agent", "status", "task-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == "task-1"
    assert json.loads(result.stdout)["state"] == "running"

    result = runner.invoke(cli, ["agent", "trajectory", "task-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"trajectory": []}
    sdk_runs.get_trajectory.assert_awaited_once_with("task-1")

    result = runner.invoke(cli, ["agent", "stop", "task-1", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "task-1", "cancelled": True}
    sdk_runs.stop.assert_awaited_once_with("task-1")
