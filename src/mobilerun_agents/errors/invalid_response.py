from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mobilerun_agents.models.selection.usage import Usage


class InvalidResponse(ValueError):
    """A model-correctable problem. Its message must be safe to send to the model."""

    usage: Usage | None = None
