"""Core operator contract shared by the bundled on-device workflows."""

from abc import abstractmethod
from typing import Any

from mobilerun.core.credentials import DictCredentials, EnvCredentials, FileCredentials
from mobilerun_core import AsyncDevice
from mobilerun_core.models.results import ExecutionResult, T
from mobilerun_core.resources.credentials import CloudCredentials
from mobilerun_core.resources.mailbox import CloudMailbox
from mobilerun_core.resources.phone_number import CloudPhoneNumber
from mobilerun_core.resources.proxy import CloudConnectProxy, CloudSocks5Proxy

from mobilerun_agents.errors import ToolCompilationError

from .agent import AgentOperator


class LocalOperator(AgentOperator):
    async def do(
        self,
        device: str | AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None = None,
        max_steps: int | None = None,
        timeout: float | None = None,
        **options: Any,
    ) -> ExecutionResult[T]:
        if options:
            raise TypeError(f"Unsupported operator options: {', '.join(sorted(options))}")
        if isinstance(device, str):
            raise TypeError("Local operators require an AsyncDevice handle, not a device ID")
        for binding in self._toolset.bindings:
            resource = binding.resource
            try:
                resource.check_bind(device)
            except Exception:
                if type(resource) in (
                    CloudCredentials,
                    CloudMailbox,
                    CloudPhoneNumber,
                    CloudConnectProxy,
                    CloudSocks5Proxy,
                    DictCredentials,
                    EnvCredentials,
                    FileCredentials,
                ):
                    raise
            else:
                continue
            raise ToolCompilationError(f"Resource family '{binding.family}' check_bind() failed")
        return await self._execute(
            device,
            instruction,
            output=output,
            max_steps=max_steps,
            timeout=timeout,
        )

    @abstractmethod
    async def _execute(
        self,
        device: AsyncDevice,
        instruction: str,
        *,
        output: type[T] | None,
        max_steps: int | None,
        timeout: float | None,
    ) -> ExecutionResult[T]: ...
