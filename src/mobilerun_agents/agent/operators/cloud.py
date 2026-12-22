"""Hosted execution and history over the session's cloud connection."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping
from contextlib import aclosing
from inspect import ismethod
from typing import Any, Unpack, cast

from mobilerun_core import AsyncDevice, AsyncMobilerun, CloudDeviceHandle
from mobilerun_core.models.results import ExecutionResult, ExpectationResult, T
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_sdk import APIError
from pydantic import ValidationError

from mobilerun_agents import config
from mobilerun_agents.agent.operators.agent import AgentOperator
from mobilerun_agents.agent.operators.cloud_tasks import CloudTasks
from mobilerun_agents.agent.tools.registry import ToolRegistry
from mobilerun_agents.errors import (
    OperatorNotSupported,
    UnsupportedResourceError,
)
from mobilerun_agents.models.cloud.tasks import OperatorTaskOptions, VaultReference
from mobilerun_agents.models.tools.bindings import ResourceBindings

logger = logging.getLogger(__name__)


class CloudAgentOperator(AgentOperator):
    """Execute instructions on a cloud phone using borrowed resources."""

    def __init__(
        self,
        run: AsyncMobilerun,
        *,
        resources: ResourceBindings = (),
        registry: ToolRegistry | None = None,
    ) -> None:
        vaults: list[CloudCredentials] = []
        for resource in resources.values() if isinstance(resources, Mapping) else resources:
            if ismethod(resource):
                raise UnsupportedResourceError(
                    "Bound resource methods are local-only; hosted tasks use vault references."
                )
            if not isinstance(resource, CloudCredentials):
                raise UnsupportedResourceError(
                    "Hosted tasks support only CloudCredentials; use a local agent for local resources."
                )
            resource.check_session(run)
            vaults.append(resource)
        super().__init__(registry=registry)
        self._vaults = tuple(vaults)
        self._run = run
        self._tasks = CloudTasks(run)

    async def submit(
        self,
        device_id: str | AsyncDevice | CloudDeviceHandle,
        instruction: str,
        **options: Unpack[OperatorTaskOptions],
    ) -> str:
        """Submit a hosted task for a cloud device and return the task ID immediately."""
        if isinstance(device_id, AsyncDevice):
            if device_id.info().backend != "cloud":
                raise OperatorNotSupported("Hosted tasks require a cloud device handle or ID")
        if isinstance(device_id, (AsyncDevice, CloudDeviceHandle)):
            device_id = device_id.device_id
        if self._vaults and "credentials" in options:
            raise ValueError("Pass credentials or resources, not both")
        references: dict[str, set[str]] = {}
        for resource in self._vaults:
            resource.check_session(self._run)
            references.setdefault(resource.package_name, set()).update(resource.credential_names)
        if references:
            options["credentials"] = [
                VaultReference(package_name=package, credential_names=sorted(names))
                for package, names in references.items()
            ]
        return await self._tasks.submit(device_id, instruction, **options)

    async def do(
        self,
        device: str | AsyncDevice | CloudDeviceHandle,
        instruction: str,
        *,
        llm_model: str | None = None,
        vision: bool | None = None,
        reasoning: bool | None = None,
        execution_timeout: int | None = None,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        **options: Any,
    ) -> ExecutionResult[T]:
        """Submit an instruction and wait for its result."""
        if timeout is None:
            timeout = config.CLOUD_TASK_DEFAULT_WAIT_S
            if type(execution_timeout) is int:
                timeout = max(timeout, execution_timeout + config.CLOUD_TASK_RESPONSE_MARGIN_S)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError("timeout must be a non-negative finite number")

        if output is not None:
            options["output_schema"] = output.model_json_schema()
        if max_steps is not None:
            options["max_steps"] = max_steps
        if llm_model is not None:
            options["llm_model"] = llm_model
        if vision is not None:
            options["vision"] = vision
        if reasoning is not None:
            options["reasoning"] = reasoning
        if execution_timeout is not None:
            options["execution_timeout"] = execution_timeout

        task_id = None
        try:
            deadline = asyncio.timeout(timeout)
            try:
                async with deadline:
                    task_id = await self.submit(device, instruction, **options)

                    async with aclosing(self._tasks.progress(task_id)) as progress:
                        async for _ in progress:
                            pass

                    sdk_tasks = self._run.client.tasks
                    state = await sdk_tasks.get_status(task_id)
                    while not state.terminal:
                        await asyncio.sleep(config.CLOUD_TASK_POLL_INTERVAL_S)
                        state = await sdk_tasks.get_status(task_id)
            except (TimeoutError, asyncio.CancelledError, KeyboardInterrupt) as error:
                if isinstance(error, TimeoutError) and not deadline.expired():
                    raise
                interrupted = type(error)
            else:
                success = state.succeeded is True
                answer = state.message or (
                    None if success else "Cloud operator task did not succeed"
                )
                parsed_output = None
                if success and output is not None:
                    try:
                        if state.output is not None:
                            parsed_output = output.model_validate(state.output)
                    except ValidationError:
                        parsed_output = None
                    if parsed_output is None:
                        success = False
                        answer = "Cloud operator task did not return valid structured output"
                result_type = (
                    cast(type[ExecutionResult[T]], ExecutionResult.__class_getitem__(output))
                    if output is not None
                    else ExecutionResult[T]
                )
                return result_type(
                    success=success,
                    answer=answer,
                    output=parsed_output,
                    steps=state.steps,
                    task_id=task_id,
                    device=(
                        device.device_id
                        if isinstance(device, (AsyncDevice, CloudDeviceHandle))
                        else device
                    ),
                )

            # Stop only the task submitted by this invocation, never an inferred ID.
            if task_id is None:
                logger.warning(
                    "A cloud operator task may have started; check the Mobilerun dashboard"
                )
            else:
                cleanup = asyncio.create_task(self._stop_owned(task_id))
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        interrupted = asyncio.CancelledError
            if interrupted is TimeoutError:
                raise TimeoutError(
                    "Cloud operator task did not finish before the deadline"
                ) from None
            raise interrupted() from None
        except APIError:
            raise
        except BaseException as error:
            if task_id is not None:
                error.add_note(f"Cloud operator task ID: {task_id}")
            raise

    async def expect(
        self,
        device: str | AsyncDevice | CloudDeviceHandle,
        condition: str,
        *,
        timeout: float | None = None,
        **options: Any,
    ) -> ExpectationResult:
        """Verify a condition on an attached cloud device, management handle or ID."""
        target = device.device_id if isinstance(device, CloudDeviceHandle) else device
        return await super().expect(target, condition, timeout=timeout, **options)

    async def _stop_owned(self, task_id: str) -> None:
        try:
            async with asyncio.timeout(config.CLOUD_TASK_STOP_TIMEOUT_S):
                stopped = (await self._tasks.stop(task_id)).cancelled
        except (Exception, asyncio.CancelledError):
            stopped = False
        if not stopped:
            logger.warning(
                "Could not confirm the cloud operator task %s stopped; check the Mobilerun dashboard",
                task_id,
            )
