import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner
from mobilerun.cli.app import cli
from mobilerun_sdk import NotFoundError
from mobilerun_sdk.types import TaskGetTrajectoryResponse

from mobilerun_agents.cli.agent import trajectory as trajectory_cli


@pytest.fixture(autouse=True)
def fake_run(monkeypatch):

    @asynccontextmanager
    async def open_client(**kwargs):
        yield object()

    monkeypatch.setattr(trajectory_cli, "open_client", open_client)
    monkeypatch.setattr(trajectory_cli, "CloudTasks", lambda _: Operators)


class Operators:
    trajectory = None


def response(index=3, url="https://example.test/image"):
    return TaskGetTrajectoryResponse.model_validate(
        {"trajectory": [{"event": "ScreenshotEvent", "data": {"index": index, "url": url}}]}
    )


def mock_transfer(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_trajectory_json(monkeypatch):
    result = TaskGetTrajectoryResponse.model_validate({"trajectory": []})
    retrieve = AsyncMock(return_value=result)
    monkeypatch.setattr(Operators, "trajectory", retrieve)
    result = CliRunner().invoke(cli, ["agent", "trajectory", "task-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"trajectory": []}
    retrieve.assert_awaited_once_with("task-1")


def test_trajectory_downloads_screenshots(monkeypatch, tmp_path):
    monkeypatch.setattr(Operators, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(monkeypatch, lambda request: httpx.Response(200, content=b"image"))
    result = CliRunner().invoke(cli, ["agent", "trajectory", "task-1", "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "screenshot-3.png").read_bytes() == b"image"


@pytest.mark.parametrize("symlink", [False, True], ids=["existing-file", "symlink"])
def test_trajectory_does_not_overwrite_existing_paths(monkeypatch, tmp_path, symlink):
    screenshot = tmp_path / "screenshot-3.png"
    target = tmp_path / "target" if symlink else screenshot
    target.write_bytes(b"original")
    if symlink:
        screenshot.symlink_to(target)
    monkeypatch.setattr(Operators, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(monkeypatch, lambda request: httpx.Response(200, content=b"new"))
    result = CliRunner().invoke(cli, ["agent", "trajectory", "task-1", "--out", str(tmp_path)])
    assert result.exit_code != 0
    assert "Error:" in result.output
    assert target.read_bytes() == b"original"


def test_trajectory_not_found(monkeypatch):
    monkeypatch.setattr(
        Operators,
        "trajectory",
        AsyncMock(
            side_effect=NotFoundError(
                "Not found",
                response=httpx.Response(404, request=httpx.Request("GET", "https://sdk.test")),
                body={},
            )
        ),
    )
    result = CliRunner().invoke(cli, ["agent", "trajectory", "missing"])
    assert result.exit_code != 0
    assert "404" in result.output


def test_download_http_error_is_not_wrapped(monkeypatch, tmp_path):
    monkeypatch.setattr(Operators, "trajectory", AsyncMock(return_value=response()))
    mock_transfer(monkeypatch, lambda request: httpx.Response(503))
    result = CliRunner().invoke(
        cli, ["--debug", "agent", "trajectory", "task-1", "--out", str(tmp_path)]
    )
    assert "HTTPStatusError" in result.output
    assert "Could not save task screenshots" not in result.output
