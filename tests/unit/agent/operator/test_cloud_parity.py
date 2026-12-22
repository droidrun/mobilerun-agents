"""Parity checks for hosted operator submission errors and vault references."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from mobilerun_core import AsyncMobilerun, Operator
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_sdk.types import (
    TaskGetStatusResponse,
    TaskRetrieveResponse,
    TaskRunResponse,
    TaskStopResponse,
)
from mobilerun_sdk.types.task_retrieve_response import Task

from mobilerun_agents import CloudAgentOperator, config
from mobilerun_agents.agent.operators import CloudTasks


def _task_sdk(*, tasks):
    sdk = SimpleNamespace(tasks=tasks)
    sdk.with_options = lambda **_: sdk
    return sdk


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_hosted_operator_implements_operator():
    assert issubclass(CloudAgentOperator, Operator)
    assert not hasattr(Operator, "submit")


@pytest.mark.anyio
async def test_get_forwards_exact_id():
    calls = []

    class API:
        async def retrieve(self, task_id):
            calls.append(("retrieve", task_id))
            return TaskRetrieveResponse(
                task=Task.model_construct(id=task_id, status="running", terminal=False)
            )

    async with AsyncMobilerun(client=_task_sdk(tasks=API())) as run:
        assert (await CloudTasks(run).get("task-123")).status == "running"
    assert calls == [("retrieve", "task-123")]


@pytest.mark.anyio
async def test_rejected_credential_iterator_is_not_consumed():
    refs = iter([{"package_name": "app", "credential_names": ["login"]}])
    async with AsyncMobilerun(client=SimpleNamespace()) as run:
        with pytest.raises(ValueError):
            await CloudAgentOperator(run).submit("phone", "work", credentials=refs)
    assert next(refs) == {"package_name": "app", "credential_names": ["login"]}


@pytest.mark.anyio
async def test_do_forwards_hosted_execution_options():
    calls = []

    class API:
        @property
        def with_streaming_response(self):
            return self

        async def run(self, **params):
            calls.append(params)
            return TaskRunResponse(id="task-1", status="queued")

        @asynccontextmanager
        async def attach(self, task_id, *, timeout):
            yield self

        async def iter_lines(self):
            yield "progress"

        async def get_status(self, task_id):
            return TaskGetStatusResponse(status="completed", terminal=True, succeeded=True)

    async with AsyncMobilerun(client=_task_sdk(tasks=API())) as run:
        await CloudAgentOperator(run).do(
            "phone",
            "work",
            llm_model="chosen",
            vision=False,
            reasoning=True,
            execution_timeout=20,
            max_steps=9,
        )
    assert calls == [
        {
            "device_id": "phone",
            "task": "work",
            "llm_model": "chosen",
            "vision": False,
            "reasoning": True,
            "execution_timeout": 20,
            "max_steps": 9,
        }
    ]


@pytest.mark.anyio
async def test_expect_accepts_empty_construction_resources():
    class API:
        @property
        def with_streaming_response(self):
            return self

        async def run(self, **params):
            return TaskRunResponse(id="task-1", status="queued")

        @asynccontextmanager
        async def attach(self, task_id, *, timeout):
            yield self

        async def iter_lines(self):
            yield "progress"

        async def get_status(self, task_id):
            return TaskGetStatusResponse(
                status="completed",
                terminal=True,
                succeeded=True,
                output={"passed": True, "reason": "visible"},
            )

    async with AsyncMobilerun(client=_task_sdk(tasks=API())) as run:
        result = await CloudAgentOperator(run, resources=[]).expect("phone", "visible")
    assert result.passed


@pytest.fixture
def task_api():
    class API:
        def __init__(self):
            self.with_streaming_response = self
            self.requests = []
            self.status_ids = []
            self.stop_ids = []
            self.statuses = ["completed"]
            self.stream_error = None

        async def run(self, **params):
            self.requests.append(params)
            return TaskRunResponse(id="task-1", status="queued")

        @asynccontextmanager
        async def attach(self, task_id, *, timeout):
            yield self

        async def iter_lines(self):
            yield 'data: {"step":3,"action":{"name":"click","args":{"index":10,"text":"private-canary"}}}'
            if self.stream_error is not None:
                raise self.stream_error

        async def get_status(self, task_id):
            self.status_ids.append(task_id)
            state = self.statuses.pop(0)
            finished = state == "completed"
            return TaskGetStatusResponse(
                status=state,
                terminal=finished,
                succeeded=finished,
                output={"passed": True, "reason": "visible"} if finished else None,
            )

        async def stop(self, task_id):
            self.stop_ids.append(task_id)
            return TaskStopResponse(cancelled=True)

    return API()


@pytest.mark.anyio
async def test_defaults_leave_model_and_options_to_server(task_api):
    async with AsyncMobilerun(client=_task_sdk(tasks=task_api)) as run:
        assert await CloudAgentOperator(run).submit("phone-1", "work") == "task-1"
    assert task_api.requests == [{"device_id": "phone-1", "task": "work"}]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("instruction", "options", "error"),
    [
        (None, {}, TypeError),
        ("work", {"execution_timeout": True}, ValueError),
        ("work", {"accessibility": "yes"}, ValueError),
        (
            "work",
            {"credentials": [{"package_name": "app", "credential_names": "login"}]},
            ValueError,
        ),
    ],
)
async def test_remaining_legacy_invalid_options_never_open_sdk(
    monkeypatch, instruction, options, error
):
    def forbidden(*args):
        pytest.fail("invalid input opened the SDK")

    monkeypatch.setattr("mobilerun_core.run.async_mobilerun.new_sdk_client", forbidden)
    async with AsyncMobilerun() as run:
        with pytest.raises(error):
            await CloudAgentOperator(run).submit("phone-1", instruction, **options)


@pytest.mark.anyio
async def test_execution_timeout_extends_only_the_default_wait(task_api, monkeypatch):
    monkeypatch.setattr(config, "CLOUD_TASK_DEFAULT_WAIT_S", 2)
    monkeypatch.setattr(config, "CLOUD_TASK_RESPONSE_MARGIN_S", 3)
    timeout = asyncio.timeout
    deadlines = []

    def track_timeout(seconds):
        deadlines.append(seconds)
        return timeout(None)

    monkeypatch.setattr(asyncio, "timeout", track_timeout)
    async with AsyncMobilerun(client=_task_sdk(tasks=task_api)) as run:
        agent = CloudAgentOperator(run)
        assert (await agent.do("phone-1", "work", execution_timeout=5)).success
        task_api.statuses = ["completed"]
        assert (await agent.do("phone-1", "work", execution_timeout=5, timeout=1)).success
    assert deadlines == [8, 1]


@pytest.mark.anyio
async def test_expectation_result_keeps_task_id_without_transport(task_api):
    async with AsyncMobilerun(client=_task_sdk(tasks=task_api)) as run:
        result = await CloudAgentOperator(run).expect("phone-1", "visible")
    data = result.model_dump()
    assert data["execution"]["task_id"] == "task-1"
    assert not {"client", "sdk", "transport"} & result.execution.__dict__.keys()
    assert type(result).model_validate(data) == result


@pytest.mark.anyio
async def test_keyboard_interrupt_stops_only_the_submitted_task(task_api):
    task_api.stream_error = KeyboardInterrupt("private interrupt reason")
    async with AsyncMobilerun(client=_task_sdk(tasks=task_api)) as run:
        with pytest.raises(KeyboardInterrupt) as caught:
            await CloudAgentOperator(run).do("phone-1", "work")
    assert not str(caught.value)
    assert task_api.stop_ids == ["task-1"]


@pytest.mark.anyio
async def test_bound_task_can_be_polled_without_submission():
    calls = []

    async def retrieve(task_id):
        calls.append(task_id)
        return TaskRetrieveResponse(
            task=Task.model_construct(
                id=task_id,
                status="running" if len(calls) == 1 else "completed",
                terminal=len(calls) != 1,
            )
        )

    async with AsyncMobilerun(client=_task_sdk(tasks=SimpleNamespace(retrieve=retrieve))) as run:
        first = await CloudTasks(run).get("existing-task")
        last = await CloudTasks(run).get(first.id)
    assert (first.status, first.terminal, last.status, last.terminal) == (
        "running",
        False,
        "completed",
        True,
    )
    assert calls == ["existing-task", "existing-task"]


@pytest.mark.anyio
async def test_cross_session_credentials_rejected_before_reading_vault_facts():
    class UnreadableVault(CloudCredentials):
        @property
        def package_name(self):
            raise AssertionError("foreign vault was read")

    async with (
        AsyncMobilerun(client=SimpleNamespace()) as source,
        AsyncMobilerun(client=SimpleNamespace()) as destination,
    ):
        vault = UnreadableVault._from_api(source._run_context, "app", [])
        with pytest.raises(ValueError, match="same session"):
            CloudAgentOperator(destination, resources=[vault])
