"""Submit, inspect and manage hosted tasks over a borrowed run."""

from collections.abc import AsyncGenerator, AsyncIterator
from json import JSONDecodeError
from typing import Any, Unpack, cast

from mobilerun_core import AsyncMobilerun
from mobilerun_sdk import APIConnectionError, APIResponseValidationError
from mobilerun_sdk import AsyncMobilerun as SDK
from mobilerun_sdk.types import TaskGetTrajectoryResponse, TaskStopResponse
from mobilerun_sdk.types.task_list_params import TaskListParams
from mobilerun_sdk.types.task_list_response import Item
from mobilerun_sdk.types.task_retrieve_response import Task
from mobilerun_sdk.types.tasks.screenshot_list_response import ScreenshotListResponse
from pydantic import TypeAdapter, ValidationError

from mobilerun_agents.config.settings import CLOUD_OPTION_ERRORS
from mobilerun_agents.errors.task_request import TaskSubmissionOutcomeUnknown
from mobilerun_agents.models.cloud.tasks import OperatorTaskOptions

_TASK_OPTIONS = TypeAdapter(OperatorTaskOptions)


class CloudTasks:
    """Submit, inspect and manage hosted tasks without owning the run."""

    def __init__(self, run: AsyncMobilerun) -> None:
        self._run = run

    async def submit(
        self, device_id: str, instruction: str, **options: Unpack[OperatorTaskOptions]
    ) -> str:
        """Start a billable hosted task and return its ID without waiting for completion."""
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("device_id must be a nonempty string")
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        message: str | None = None
        try:
            options = _TASK_OPTIONS.validate_python(options, strict=True)
        except ValidationError as error:
            errors = error.errors(include_input=False, include_context=False)
            if any(e["type"] == "extra_forbidden" and len(e["loc"]) == 1 for e in errors):
                message = "unsupported operator run option"
            else:
                first = errors[0]
                key, *path = first["loc"]
                kind = first["type"]
                if key == "credentials":
                    if not path:
                        message = "credentials must be a sequence of vault references"
                    elif len(path) == 1 or any(
                        e["type"] in {"extra_forbidden", "missing"}
                        for e in errors
                        if e["loc"][:2] == first["loc"][:2]
                    ):
                        message = "credentials must contain only vault references"
                    else:
                        message = "invalid vault reference"
                elif key in {"apps", "files"}:
                    message = f"{key} must be a sequence of strings"
                elif key in {"system_prompt", "output_schema", "vpn_country"}:
                    message = f"{key} has an invalid value"
                else:
                    message = f"{key} {CLOUD_OPTION_ERRORS.get(kind, 'has an invalid value')}"
        if message is not None:
            raise ValueError(message)

        params: dict[str, Any] = dict(options)
        try:
            result = await self._single_attempt().tasks.run(
                device_id=device_id, task=instruction, **params
            )
        except (
            APIConnectionError,
            APIResponseValidationError,
            JSONDecodeError,
            UnicodeDecodeError,
        ):
            result = None
        task_id = getattr(result, "id", None)
        if not isinstance(task_id, str) or not task_id.strip():
            raise TaskSubmissionOutcomeUnknown()
        return task_id

    async def list(self, *, status: str | None = None, limit: int = 50) -> AsyncIterator[Item]:
        """Yield up to limit account tasks, fetching SDK pages as needed."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        # The SDK returns individual pages, not an async paginator.
        params = cast(TaskListParams, {"page": 1, "page_size": min(limit, 100), "status": status})
        client = self._run.client
        while True:
            result = await client.tasks.list(**params)
            for item in result.items:
                yield item
                limit -= 1
                if limit == 0:
                    return
            if not result.pagination.has_next or not result.items:
                return
            params["page"] += 1

    async def get(self, task_id: str) -> Task:
        """Retrieve an existing task without changing it."""
        self._validate_task_id(task_id)
        return (await self._run.client.tasks.retrieve(task_id)).task

    async def stop(self, task_id: str) -> TaskStopResponse:
        """Request that an account task stop."""
        self._validate_task_id(task_id)
        return await self._single_attempt().tasks.stop(task_id)

    async def trajectory(self, task_id: str) -> TaskGetTrajectoryResponse:
        """Retrieve a task's trajectory."""
        self._validate_task_id(task_id)
        return await self._run.client.tasks.get_trajectory(task_id)

    async def screenshots(self, task_id: str) -> ScreenshotListResponse:
        """Retrieve a task's screenshot URLs."""
        self._validate_task_id(task_id)
        return await self._run.client.tasks.screenshots.list(task_id)

    async def progress(self, task_id: str) -> AsyncGenerator[str, None]:
        """Stream progress and close the stream on exit."""
        self._validate_task_id(task_id)
        async with self._run.client.tasks.with_streaming_response.attach(
            task_id, timeout=None
        ) as stream:
            async for line in stream.iter_lines():
                yield line

    def _single_attempt(self) -> SDK:
        return self._run.client.with_options(max_retries=0)

    @staticmethod
    def _validate_task_id(task_id: str) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
