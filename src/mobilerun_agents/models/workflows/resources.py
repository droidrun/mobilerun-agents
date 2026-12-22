"""Resource types for workflow injection."""

from typing import Annotated

from llama_index.core.memory import Memory
from mobilerun_core import AsyncDevice
from workflows.resource import Resource

from mobilerun_agents.models.workflows.session import RunSession


def _device() -> AsyncDevice:
    raise RuntimeError("Bind the run's device with run_resources()")


def _memory() -> Memory:
    raise RuntimeError("Bind the run's memory with run_resources()")


def _session() -> RunSession:
    raise RuntimeError("Bind the run session with run_resources()")


_device_resource = Resource(_device)
_memory_resource = Resource(_memory)
_session_resource = Resource(_session)

DeviceResource = Annotated[AsyncDevice, _device_resource]
MemoryResource = Annotated[Memory, _memory_resource]
SessionResource = Annotated[RunSession, _session_resource]
