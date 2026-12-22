import asyncio
import json
import traceback
from contextlib import asynccontextmanager
from inspect import Parameter, signature
from types import SimpleNamespace

import httpx
import pytest
from mobilerun_core import AsyncDevice, AsyncMobilerun, Operator
from mobilerun_core.config import BACKEND_CLOUD
from mobilerun_core.errors.resources import ResourceClosed
from mobilerun_core.models.credentials import VaultEntry
from mobilerun_core.models.device import DeviceDescriptor
from mobilerun_core.resources import Resource
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_sdk import APIError
from mobilerun_sdk import AsyncMobilerun as SDK
from mobilerun_sdk.resources.tasks import AsyncTasksResource
from mobilerun_sdk.types import TaskGetStatusResponse, TaskRunResponse, TaskStopResponse
from pydantic import BaseModel

from mobilerun_agents import CloudAgentOperator, UnsupportedResourceError
from mobilerun_agents.agent.operators import CloudTasks
from mobilerun_agents.errors import (
    ExpectationFailed,
    ExpectationInconclusive,
    OperatorNotSupported,
)
from mobilerun_agents.models.cloud.tasks import OperatorTaskOptions


class Output(BaseModel):
    count: int


def test_hosted_task_options_are_accepted_by_sdk_run():
    accepted = {
        name
        for name, param in signature(AsyncTasksResource.run).parameters.items()
        if param.kind is Parameter.KEYWORD_ONLY
    }
    unsupported = OperatorTaskOptions.__annotations__.keys() - accepted
    assert not unsupported


class LocalResource(Resource):
    @property
    def id(self):
        return None


class Device:
    device_id = "cloud-phone"

    def __init__(self, backend="cloud"):
        self.backend = backend

    def info(self):
        return DeviceDescriptor(self.device_id, backend=self.backend)

    def supports(self, verb):
        return False


class TaskAPI:
    def __init__(self):
        self.with_streaming_response = self
        self.calls = []
        self.started = asyncio.Event()
        self.stop_started = asyncio.Event()
        self.release_stop = asyncio.Event()
        self.release_stop.set()
        self.block_at = None
        self.stream_error = False
        self.submit_error = False
        self.stop_error = False
        self.output = {"count": 2}
        self.succeeded = True

    async def run(self, **params):
        self.calls.append(("run", params))
        if self.block_at == "submit":
            self.started.set()
            await asyncio.Event().wait()
        if self.submit_error:
            raise RuntimeError("secret transport payload")
        return TaskRunResponse(id="task-1", status="queued")

    @asynccontextmanager
    async def attach(self, task_id, *, timeout):
        self.calls.append(("progress", task_id))
        try:
            yield self
        finally:
            self.calls.append(("closed", task_id))

    async def iter_lines(self):
        yield "data: secret progress payload"
        if self.block_at == "progress":
            self.started.set()
            await asyncio.Event().wait()
        if self.stream_error:
            raise RuntimeError("secret stream error")

    async def get_status(self, task_id):
        self.calls.append(("status", task_id))
        if self.block_at == "status":
            self.started.set()
            await asyncio.Event().wait()
        return TaskGetStatusResponse(
            status="completed",
            terminal=True,
            succeeded=self.succeeded,
            message="finished" if self.succeeded else "Button not found",
            output=self.output,
            steps=3,
        )

    async def stop(self, task_id):
        self.calls.append(("stop", task_id))
        self.stop_started.set()
        await self.release_stop.wait()
        if self.stop_error:
            raise RuntimeError("secret stop payload")
        return TaskStopResponse(cancelled=True)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def run_and_api():
    api = TaskAPI()
    sdk = SimpleNamespace(tasks=api)
    sdk.with_options = lambda **_: sdk
    run = AsyncMobilerun(client=sdk)
    return run, api


@pytest.mark.anyio
async def test_submit_returns_an_id_without_waiting(run_and_api):
    run, api = run_and_api
    async with run:
        agent = CloudAgentOperator(run)
        task_id = await agent.submit(
            "cloud-phone", "count items", llm_model="override", max_steps=8, vision=False
        )

    assert task_id == "task-1"
    assert api.calls == [
        (
            "run",
            {
                "device_id": "cloud-phone",
                "task": "count items",
                "llm_model": "override",
                "vision": False,
                "max_steps": 8,
            },
        )
    ]


@pytest.mark.anyio
async def test_cancelled_progress_start_stops_the_submitted_task(run_and_api):
    run, api = run_and_api

    @asynccontextmanager
    async def cancel_on_enter(task_id, *, timeout):
        raise asyncio.CancelledError("secret startup reason")
        yield

    api.attach = cancel_on_enter
    async with run:
        with pytest.raises(asyncio.CancelledError) as caught:
            await CloudAgentOperator(run).do("cloud-phone", "work")
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "task-1" in diagnostic
    assert [call for call in api.calls if call[0] == "stop"] == [("stop", "task-1")]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"vision": "yes"}, "vision must be a boolean"),
        ({"max_steps": True}, "max_steps must be an integer"),
        ({"apps": "app"}, "apps must be a sequence of strings"),
        ({"temperature": True}, "temperature must be a number"),
        ({"llm_model": 123}, "llm_model must be a string"),
        ({"output_schema": []}, "output_schema has an invalid value"),
        ({"unknown_option": 1}, "unsupported operator run option"),
        ({"internal": True}, "unsupported operator run option"),
        ({"credentials": "secret"}, "credentials must be a sequence of vault references"),
        (
            {"credentials": [{"package_name": "app"}]},
            "credentials must contain only vault references",
        ),
        (
            {
                "credentials": [
                    {"package_name": "app", "credential_names": ["login"], "value": "secret"}
                ]
            },
            "credentials must contain only vault references",
        ),
        (
            {"credentials": [{"package_name": "app", "credential_names": [" \t"]}]},
            "invalid vault reference",
        ),
    ],
)
async def test_submit_rejects_bad_options_before_sdk_access(run_and_api, options, message):
    run, api = run_and_api
    async with run:
        with pytest.raises(ValueError, match=message) as caught:
            await CloudAgentOperator(run).submit("cloud-phone", "work", **options)
    assert "secret" not in "".join(traceback.format_exception(caught.value))
    assert api.calls == []


@pytest.mark.anyio
async def test_submit_rejects_credentials_and_resources_together(run_and_api):
    run, api = run_and_api
    vault = CloudCredentials._from_api(run._run_context, "app", [VaultEntry("app", "login", {})])
    async with run:
        with pytest.raises(ValueError, match="credentials.*resources"):
            await CloudAgentOperator(run, resources=[vault]).submit(
                "cloud-phone", "work", credentials=[]
            )
    assert api.calls == []


@pytest.mark.anyio
async def test_validated_result_uses_vault_refs(run_and_api, caplog):
    run, api = run_and_api
    entries = [
        VaultEntry("app", "login", {"password": "literal vault secret"}),
        VaultEntry("app", "backup", {"password": "another vault secret"}),
    ]
    vaults = [
        CloudCredentials._from_api(run._run_context, "app", rows) for rows in (entries, entries[:1])
    ]
    async with run:
        result = await CloudAgentOperator(
            run, resources={"primary": vaults[0], "secondary": vaults[1]}
        ).do(
            "cloud-phone",
            "count items",
            output=Output,
            max_steps=4,
            llm_model="chosen-model",
            vision=False,
        )
        assert result.success and result.output == Output(count=2)
        assert type(result).model_validate(result.model_dump()).output == Output(count=2)
        assert result.answer == "finished" and result.steps == 3 and result.task_id == "task-1"
        assert api.calls == [
            (
                "run",
                {
                    "task": "count items",
                    "device_id": "cloud-phone",
                    "max_steps": 4,
                    "output_schema": Output.model_json_schema(),
                    "llm_model": "chosen-model",
                    "vision": False,
                    "credentials": [
                        {"package_name": "app", "credential_names": ["backup", "login"]}
                    ],
                },
            ),
            ("progress", "task-1"),
            ("closed", "task-1"),
            ("status", "task-1"),
        ]
        for vault in vaults:
            vault.check_bind(Device(), native=False)
    assert "secret" not in caplog.text


def test_operator_requires_the_run_factory(run_and_api):
    run, _ = run_and_api
    operator_type = type(CloudAgentOperator(run))
    with pytest.raises(TypeError):
        operator_type()


@pytest.mark.anyio
async def test_cloud_operator_accepts_an_unattached_cloud_handle(run_and_api):
    run, api = run_and_api
    async with run:
        operator: Operator = CloudAgentOperator(run)
        assert isinstance(operator, Operator)
        handle = AsyncDevice._from_metadata(
            DeviceDescriptor("known-cloud-device", backend=BACKEND_CLOUD)
        )
        result = await operator.do(handle, "work", vision=False)
    assert result.device == "known-cloud-device"
    assert api.calls[0][1]["device_id"] == "known-cloud-device"


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["do", "expect", "submit"])
async def test_cloud_operator_rejects_non_cloud_handles_before_io(run_and_api, method):
    run, api = run_and_api
    async with run:
        handle = AsyncDevice._from_metadata(DeviceDescriptor("local-device"))
        with pytest.raises(OperatorNotSupported, match="cloud device"):
            await getattr(CloudAgentOperator(run), method)(handle, "work")
    assert api.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", ["local-resource", "other-run", "closed-vault"])
async def test_rejects_invalid_resources_at_construction(run_and_api, invalid):
    run, api = run_and_api
    resources = []
    if invalid == "local-resource":
        resources = [LocalResource()]
    elif invalid in {"other-run", "closed-vault"}:
        other = AsyncMobilerun(client=SimpleNamespace(tasks=api)) if invalid == "other-run" else run
        vault = CloudCredentials._from_api(other._run_context, "app", [])
        if invalid == "closed-vault":
            await vault.aclose()
        resources = [vault]
    async with run:
        with pytest.raises(
            ResourceClosed
            if invalid == "closed-vault"
            else (UnsupportedResourceError if invalid == "local-resource" else ValueError)
        ):
            CloudAgentOperator(run, resources=resources)
    assert api.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["do", "expect", "submit"])
async def test_rejects_blank_device_ids_before_submission(run_and_api, method):
    run, api = run_and_api
    async with run:
        with pytest.raises(ValueError, match="device_id"):
            await getattr(CloudAgentOperator(run), method)("  ", "do not submit")
    assert api.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [None, {"count": "secret invalid integer"}])
async def test_missing_or_invalid_output_is_a_sanitized_failure(run_and_api, payload):
    run, api = run_and_api
    api.output = payload
    async with run:
        result = await CloudAgentOperator(run).do("cloud-phone", "count items", output=Output)
    assert not result.success and result.output is None
    assert result.answer and "secret" not in result.answer


@pytest.mark.anyio
async def test_expect_preserves_false_and_inconclusive(run_and_api):
    run, api = run_and_api
    async with run:
        operator = CloudAgentOperator(run)
        api.output = {"passed": False, "reason": "not visible"}
        with pytest.raises(ExpectationFailed) as failure:
            await operator.expect("cloud-phone", "button is visible")
        assert failure.value.reason == "not visible"
        assert "reasoning" not in api.calls[0][1]
        assert "execution_timeout" not in api.calls[0][1]
        api.succeeded = False
        with pytest.raises(ExpectationInconclusive) as unknown:
            await operator.expect("cloud-phone", "button is visible")
        assert unknown.value.execution.answer == "Button not found"


@pytest.mark.anyio
async def test_expect_forwards_per_call_options(run_and_api):
    run, api = run_and_api
    vault = CloudCredentials._from_api(run._run_context, "app", [VaultEntry("app", "login", {})])
    api.output = {"passed": True, "reason": "visible"}
    async with run:
        result = await CloudAgentOperator(run, resources={"login_vault": vault}).expect(
            "cloud-phone",
            "visible",
            llm_model="chosen",
            vision=False,
            reasoning=True,
            execution_timeout=20,
            timeout=1,
        )
    assert result.passed
    request = api.calls[0][1]
    assert {
        k: request[k]
        for k in ("credentials", "llm_model", "vision", "reasoning", "execution_timeout")
    } == {
        "credentials": [{"package_name": "app", "credential_names": ["login"]}],
        "llm_model": "chosen",
        "vision": False,
        "reasoning": True,
        "execution_timeout": 20,
    }


@pytest.mark.anyio
async def test_status_failure_keeps_the_submitted_task_id(run_and_api):
    run, api = run_and_api

    async def broken_status(task_id):
        raise RuntimeError("secret status response")

    api.get_status = broken_status
    async with run:
        with pytest.raises(RuntimeError, match="secret status response") as caught:
            await CloudAgentOperator(run).do("cloud-phone", "work")
    diagnostic = "".join(traceback.format_exception(caught.value))
    assert "task-1" in diagnostic
    assert not any(action == "stop" for action, _ in api.calls)


@pytest.mark.anyio
async def test_real_sdk_serializes_task_and_vault_refs_and_decodes_progress():
    requests = []

    def respond(request):
        requests.append(request)
        if request.method == "POST":
            response = TaskRunResponse(id="task-1", status="queued")
        elif request.url.path.endswith("/attach"):
            return httpx.Response(
                200,
                text='event: progress\ndata: {"step":1}\n\nevent: progress\ndata: {"step":2}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        else:
            response = TaskGetStatusResponse(
                status="completed",
                terminal=True,
                succeeded=True,
                message="done",
                output={"count": 2},
                steps=1,
            )
        return httpx.Response(200, json=response.model_dump(mode="json", by_alias=True))

    async with (
        SDK(
            api_key="fake",
            base_url="https://sdk.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
    ):
        vault = CloudCredentials._from_api(
            run._run_context, "app", [VaultEntry("app", "login", {"password": "never sent"})]
        )
        result = await CloudAgentOperator(run, resources=[vault]).do(
            "cloud-phone",
            "count items",
            llm_model="chosen",
            vision=False,
            output=Output,
            max_steps=4,
            execution_timeout=20,
            timeout=2,
        )
        lines = [line async for line in CloudTasks(run).progress("task-1")]
    assert result.success and result.output == Output(count=2)
    assert result.steps == 1 and result.task_id == "task-1"
    assert lines == [
        "event: progress",
        'data: {"step":1}',
        "",
        "event: progress",
        'data: {"step":2}',
        "",
    ]
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", "/v1/tasks"),
        ("GET", "/v1/tasks/task-1/attach"),
        ("GET", "/v1/tasks/task-1/status"),
        ("GET", "/v1/tasks/task-1/attach"),
    ]
    assert json.loads(requests[0].content) == {
        "deviceId": "cloud-phone",
        "task": "count items",
        "vision": False,
        "llmModel": "chosen",
        "maxSteps": 4,
        "executionTimeout": 20,
        "outputSchema": Output.model_json_schema(),
        "credentials": [{"packageName": "app", "credentialNames": ["login"]}],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize("submit_error", [True, False])
async def test_operator_never_closes_the_sessions_sdk(monkeypatch, owned, submit_error):
    api = TaskAPI()
    closed = []

    async def close():
        closed.append("closed")

    sdk = SimpleNamespace(tasks=api, close=close)
    sdk.with_options = lambda **_: sdk
    if owned:
        monkeypatch.setattr("mobilerun_core.run.async_mobilerun.new_sdk_client", lambda *_: sdk)
    async with AsyncMobilerun(client=None if owned else sdk) as run:
        api.submit_error = submit_error
        agent = CloudAgentOperator(run)
        if submit_error:
            with pytest.raises(RuntimeError):
                await agent.do("cloud-phone", "work")
        else:
            assert (await agent.do("cloud-phone", "work")).success
        assert closed == []
        api.submit_error = False
        assert await agent.submit("cloud-phone", "more work") == "task-1"
        assert closed == []
    assert closed == (["closed"] if owned else [])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stage, cancel",
    [
        ("submit", False),
        ("submit", True),
        ("progress", False),
        ("progress", True),
        ("status", False),
    ],
)
async def test_timeout_and_cancellation_stop_only_confirmed_run(
    run_and_api, stage, cancel, caplog, monkeypatch
):
    run, api = run_and_api
    api.block_at = stage
    timeout = asyncio.timeout
    deadline = None

    def manual_timeout(seconds):
        nonlocal deadline
        if seconds == 90:
            deadline = timeout(None)
            return deadline
        return timeout(seconds)

    monkeypatch.setattr(asyncio, "timeout", manual_timeout)
    async with run:
        task = asyncio.create_task(CloudAgentOperator(run).do("cloud-phone", "work", timeout=90))
        await asyncio.wait_for(api.started.wait(), 2)
        if cancel:
            task.cancel("secret cancellation reason")
        else:
            assert deadline is not None
            deadline.reschedule(asyncio.get_running_loop().time())
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError) as failure:
            await asyncio.wait_for(task, 2)
    diagnostic = "".join(traceback.format_exception(failure.value))
    assert "secret" not in diagnostic
    assert [call for call in api.calls if call[0] == "stop"] == (
        [("stop", "task-1")] if stage != "submit" else []
    )
    if stage != "submit":
        assert ("closed", "task-1") in api.calls
        assert "may have started" not in caplog.text
    else:
        assert "may have started" in caplog.text
    if stage == "status":
        assert "task-1" in diagnostic and "deadline" in str(failure.value)
        assert api.calls[-3:] == [("closed", "task-1"), ("status", "task-1"), ("stop", "task-1")]


@pytest.mark.anyio
async def test_second_cancellation_cannot_interrupt_the_remote_stop(run_and_api):
    run, api = run_and_api
    api.block_at = "progress"
    api.release_stop.clear()
    async with run:
        pending = asyncio.create_task(CloudAgentOperator(run).do("cloud-phone", "work"))
        await asyncio.wait_for(api.started.wait(), 2)
        pending.cancel()
        await asyncio.wait_for(api.stop_started.wait(), 2)
        pending.cancel()
        await asyncio.sleep(0)
        assert not pending.done()
        api.release_stop.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert api.calls[-1] == ("stop", "task-1")


@pytest.mark.anyio
async def test_submit_error_keeps_safe_transport_diagnostic(run_and_api):
    run, api = run_and_api
    api.submit_error = True
    async with run:
        with pytest.raises(RuntimeError):
            await CloudAgentOperator(run).do("cloud-phone", "work")
    assert [name for name, _ in api.calls] == ["run"]


@pytest.mark.anyio
async def test_deadline_survives_sdk_stop_failure(run_and_api, monkeypatch, caplog):
    run, api = run_and_api
    api.block_at = "progress"

    async def stop(task_id):
        raise APIError(
            "private stop details", httpx.Request("POST", "https://example.test"), body=None
        )

    monkeypatch.setattr(api, "stop", stop)
    async with run:
        with pytest.raises(TimeoutError, match="deadline") as caught:
            await CloudAgentOperator(run).do("cloud-phone", "work", timeout=0.01)
    assert caught.value.__notes__ == ["Cloud operator task ID: task-1"]
    assert "task-1" in caplog.text
    assert "private stop details" not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_interruption_survives_malformed_stop_response(cancel, caplog, monkeypatch):
    attached = asyncio.Event()
    requests = []
    deadline = asyncio.timeout(None)
    timeout = asyncio.timeout
    monkeypatch.setattr(
        asyncio, "timeout", lambda seconds: deadline if seconds == 90 else timeout(seconds)
    )

    async def respond(request):
        path = request.url.path
        requests.append(path)
        if path == "/v1/tasks":
            return httpx.Response(200, json={"id": "task-1", "status": "queued"})
        if path == "/v1/tasks/task-1/attach":
            attached.set()
            await asyncio.Event().wait()
        assert path == "/v1/tasks/task-1/cancel"
        return httpx.Response(
            200, content=b'{"cancelled":', headers={"content-type": "application/json"}
        )

    async with (
        SDK(
            api_key="fake",
            base_url="https://sdk.test/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ) as sdk,
        AsyncMobilerun(client=sdk) as run,
    ):
        pending = asyncio.create_task(CloudAgentOperator(run).do("cloud-phone", "work", timeout=90))
        await asyncio.wait_for(attached.wait(), 2)
        if cancel:
            pending.cancel()
        else:
            deadline.reschedule(asyncio.get_running_loop().time())
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError) as caught:
            await asyncio.wait_for(pending, 2)
    assert caught.value.__notes__ == ["Cloud operator task ID: task-1"]
    assert requests == ["/v1/tasks", "/v1/tasks/task-1/attach", "/v1/tasks/task-1/cancel"]
    assert "Could not confirm the cloud operator task task-1 stopped" in caplog.text


@pytest.mark.anyio
async def test_failed_cleanup_warns_without_disclosing_the_stop_error(run_and_api, caplog):
    run, api = run_and_api
    api.block_at = "progress"
    api.stop_error = True
    async with run:
        operator = CloudAgentOperator(run)
        pending = asyncio.create_task(operator.do("cloud-phone", "work"))
        await asyncio.wait_for(api.started.wait(), 2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert api.calls[-1] == ("stop", "task-1")
    assert "Could not confirm" in caplog.text
    assert "task-1" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["submit", "do", "expect"])
async def test_accepts_cloud_management_handle_without_attaching(run_and_api, method):
    run, api = run_and_api
    api.output = {"passed": True, "reason": "visible"}
    async with run:
        handle = run.devices.get_cloud("phone-id")
        operator = CloudAgentOperator(run)
        await getattr(operator, method)(handle, "Open settings")
    assert api.calls[0][1]["device_id"] == "phone-id"
