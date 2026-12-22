"""Workflow factory contract."""

from typing import Protocol

from workflows import Workflow
from workflows.resource import ResourceManager


class WorkflowFactory(Protocol):
    def __call__(self, timeout: float | None, resource_manager: ResourceManager) -> Workflow: ...
