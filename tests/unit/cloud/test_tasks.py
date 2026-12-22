import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx
import pytest
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import AsyncMobilerun as SDK
from mobilerun_sdk.types import TaskGetTrajectoryResponse, TaskStopResponse
from mobilerun_sdk.types.task_list_response import Item
from mobilerun_sdk.types.task_retrieve_response import Task
from mobilerun_sdk.types.tasks.screenshot_list_response import ScreenshotListResponse

from mobilerun_agents.agent.operators import CloudTasks


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def cloud_tasks(respond):
    async with (
        SDK(
            api_key="fake",
            base_url="https://sdk.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
    ):
        yield CloudTasks(run)


@pytest.mark.anyio
async def test_list_fetches_sdk_pages_lazily_and_stops_at_limit():
    calls = []

    def respond(request):
        assert request.url.path == "/v1/tasks"
        calls.append(dict(request.url.params))
        page = len(calls)
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": str(page),
                        "deviceId": "phone",
                        "displayId": 0,
                        "llmModel": "fixture-model",
                        "ownerId": "owner",
                        "status": "completed",
                        "terminal": True,
                        "task": "test",
                        "tmpDevice": False,
                        "userId": "user",
                        "finishedAt": "2026-12-17T00:00:00Z",
                        "creditsUsed": page,
                    }
                ],
                "pagination": {
                    "hasNext": True,
                    "hasPrev": page > 1,
                    "page": page,
                    "pages": 3,
                    "pageSize": 1,
                    "total": 3,
                },
            },
        )

    async with cloud_tasks(respond) as tasks:
        listing = tasks.list(status="completed", limit=2)
        assert calls == []
        first = await anext(listing)
        assert len(calls) == 1
        records = [first, *[item async for item in listing]]
    assert all(type(record) is Item for record in records)
    assert [(r.id, r.status, r.terminal, r.task) for r in records] == [
        ("1", "completed", True, "test"),
        ("2", "completed", True, "test"),
    ]
    assert records[1].finished_at == datetime(2026, 12, 17, tzinfo=UTC)
    assert records[1].credits_used == 2
    assert calls == [
        {"page": "1", "pageSize": "2", "status": "completed"},
        {"page": "2", "pageSize": "2", "status": "completed"},
    ]


@pytest.mark.anyio
async def test_get_returns_sdk_task_with_task_and_status_fields():
    def respond(request):
        assert request.url.path == "/v1/tasks/task-1"
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "task-1",
                    "deviceId": "phone",
                    "displayId": 0,
                    "llmModel": "fixture-model",
                    "ownerId": "owner",
                    "status": "completed",
                    "terminal": True,
                    "task": "Inspect the device",
                    "tmpDevice": False,
                    "userId": "user",
                    "steps": 3,
                }
            },
        )

    async with cloud_tasks(respond) as tasks:
        task = await tasks.get("task-1")
    assert type(task) is Task
    assert (task.id, task.task, task.status, task.terminal, task.steps) == (
        "task-1",
        "Inspect the device",
        "completed",
        True,
        3,
    )


@pytest.mark.anyio
async def test_submit_returns_task_id_and_serializes_sdk_options():
    def respond(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/tasks"
        assert json.loads(request.content) == {
            "deviceId": "phone",
            "task": "Open Settings",
            "maxSteps": 4,
        }
        return httpx.Response(200, json={"id": "task-1", "status": "queued"})

    async with cloud_tasks(respond) as tasks:
        assert await tasks.submit("phone", "Open Settings", max_steps=4) == "task-1"


@pytest.mark.anyio
async def test_submit_rejects_invalid_options_without_sending_request():
    async with AsyncMobilerun() as run:
        with pytest.raises(ValueError, match="max_steps"):
            await CloudTasks(run).submit("phone", "Open Settings", max_steps=True)


@pytest.mark.anyio
@pytest.mark.parametrize("limit", [0, -1, True, 2.5])
async def test_invalid_limit_is_rejected_before_sdk_access(limit):
    async with AsyncMobilerun() as run:
        with pytest.raises(ValueError, match="limit"):
            await anext(CloudTasks(run).list(limit=limit))


@pytest.mark.anyio
@pytest.mark.parametrize("task_id", ["", "  "])
@pytest.mark.parametrize("method", ["get", "stop", "trajectory", "screenshots", "progress"])
async def test_blank_task_ids_are_rejected_before_sdk_access(task_id, method):
    async with AsyncMobilerun() as run:
        with pytest.raises(ValueError, match="task_id"):
            result = getattr(CloudTasks(run), method)(task_id)
            if method == "progress":
                await anext(result)
            else:
                await result


@pytest.mark.anyio
async def test_progress_closes_stream_when_consumer_stops_early():
    class Progress(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"one\n"
            yield b"two\n"

        async def aclose(self):
            self.closed = True

    progress = Progress()

    def respond(request):
        assert request.url.path == "/v1/tasks/task-1/attach"
        return httpx.Response(200, stream=progress)

    async with cloud_tasks(respond) as tasks:
        stream = tasks.progress("task-1")
        assert await anext(stream) == "one"
        assert not progress.closed
        await stream.aclose()
        assert progress.closed


@pytest.mark.anyio
async def test_task_operations_return_sdk_response_models():
    def respond(request):
        assert not request.url.query
        path = request.url.path
        if path == "/v1/tasks/task-1/screenshots":
            return httpx.Response(200, json={"urls": ["https://example.test/1"]})
        if path == "/v1/tasks/task-1/trajectory":
            return httpx.Response(200, json={"trajectory": []})
        assert request.method == "POST"
        assert path == "/v1/tasks/task-1/cancel"
        return httpx.Response(200, json={"cancelled": True})

    async with cloud_tasks(respond) as tasks:
        with pytest.raises(TypeError, match="unexpected keyword argument 'limit'"):
            await tasks.screenshots("task-1", limit=1)
        assert await tasks.screenshots("task-1") == ScreenshotListResponse(
            urls=["https://example.test/1"]
        )
        assert await tasks.trajectory("task-1") == TaskGetTrajectoryResponse(trajectory=[])
        assert await tasks.stop("task-1") == TaskStopResponse(cancelled=True)
