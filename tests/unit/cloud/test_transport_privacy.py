from contextlib import AsyncExitStack

import httpx
import pytest
from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIStatusError, APITimeoutError
from mobilerun_sdk import AsyncMobilerun as SDK
from mobilerun_sdk.types import TaskRunResponse

from mobilerun_agents import CloudAgentOperator
from mobilerun_agents.agent.operators import CloudTasks
from mobilerun_agents.errors import TaskSubmissionOutcomeUnknown


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_status_sdk_error_is_not_modified_after_submission():
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    error = APIStatusError(
        "Cloud error",
        response=httpx.Response(409, request=httpx.Request("GET", "https://sdk.test")),
        body={},
    )

    class API:
        @property
        def with_streaming_response(self):
            return self

        async def run(self, **kwargs):
            return TaskRunResponse(id="task-1", status="queued")

        @asynccontextmanager
        async def attach(self, task_id, *, timeout):
            yield self

        async def iter_lines(self):
            if False:
                yield ""

        async def get_status(self, task_id):
            raise error

    sdk = SimpleNamespace(tasks=API())
    sdk.with_options = lambda **kwargs: sdk
    async with AsyncMobilerun(client=sdk) as run:
        with pytest.raises(APIStatusError) as caught:
            await CloudAgentOperator(run).do("device", "goal")
    assert caught.value is error
    assert not getattr(error, "__notes__", [])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body", [b"", b'{"id":', b"\xff", b"null", b'{"status":"queued"}', b'{"id":"  "}']
)
async def test_success_without_task_id_warns_against_retry(body):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    async with (
        SDK(
            api_key="fake",
            max_retries=2,
            base_url="https://sdk.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
    ):
        with pytest.raises(
            TaskSubmissionOutcomeUnknown, match="check `mobilerun agent list` before retrying"
        ):
            await CloudTasks(run).submit("device", "goal")
    assert len(requests) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("status", [307, 308, 503, None], ids=["307", "308", "503", "timeout"])
@pytest.mark.parametrize("borrowed", [False, True], ids=["owned", "borrowed"])
@pytest.mark.parametrize("operation", ["submit", "stop"])
async def test_writes_do_not_follow_redirects_or_replay_post(
    status, borrowed, operation, monkeypatch
):
    requests = []

    def respond(request):
        requests.append(request)
        if status is None:
            raise httpx.ReadTimeout("response lost", request=request)
        if request.url.host == "redirect.test":
            return httpx.Response(200, json={"id": "task-1", "status": "queued"})
        if status in {307, 308}:
            return httpx.Response(status, headers={"location": "https://redirect.test/task"})
        return httpx.Response(status)

    def offline_http(**kwargs):
        return httpx.AsyncClient(**kwargs, transport=httpx.MockTransport(respond))

    base_url = "https://sdk.test/v1"
    async with AsyncExitStack() as stack:
        if borrowed:
            sdk = await stack.enter_async_context(
                SDK(
                    api_key="fake",
                    base_url=base_url,
                    http_client=offline_http(follow_redirects=False),
                )
            )
            run = await stack.enter_async_context(AsyncMobilerun(client=sdk))
        else:
            monkeypatch.setattr("mobilerun_sdk.DefaultAsyncHttpxClient", offline_http)
            run = await stack.enter_async_context(AsyncMobilerun(bearer="fake", base_url=base_url))
        tasks = CloudTasks(run)
        if operation == "submit":
            call = tasks.submit("device", "goal")
            timeout_error = TaskSubmissionOutcomeUnknown
            endpoint = "/v1/tasks"
        else:
            call = tasks.stop("task-1")
            timeout_error = APITimeoutError
            endpoint = "/v1/tasks/task-1/cancel"
        with pytest.raises(timeout_error if status is None else APIStatusError) as caught:
            await call
        if status is not None:
            assert caught.value.status_code == status
    (request,) = requests
    assert request.method == "POST"
    assert request.url.path == endpoint
    assert request.headers["idempotency-key"]
