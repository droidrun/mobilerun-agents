"""Bind live run resources for workflow injection."""

from llama_index.core.memory import Memory
from workflows.resource import ResourceManager

from mobilerun_agents.models.workflows.resources import (
    _device_resource,
    _memory_resource,
    _session_resource,
)
from mobilerun_agents.models.workflows.session import RunSession


async def run_resources(session: RunSession, memory: Memory) -> ResourceManager:
    manager = ResourceManager()
    await manager.set(_device_resource.name, session.device)
    await manager.set(_memory_resource.name, memory)
    await manager.set(_session_resource.name, session)
    return manager
