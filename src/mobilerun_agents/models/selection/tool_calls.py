"""Parsed tool calls and markup status."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from mobilerun_core import Action


class ToolCallParseStatus(str, Enum):
    """Classification of tool-call markup in an LLM response."""

    VALID = "valid"
    NO_MARKUP = "no_markup"
    MALFORMED = "malformed"


@dataclass(frozen=True)
class ToolCall:
    """A parsed tool invocation from the LLM response."""

    action: Action
    error: Optional[str] = None
    # Native tool calls carry the provider's id for matching results.
    call_id: Optional[str] = None


@dataclass(frozen=True)
class ToolCallParseResult:
    """Distinguish missing and invalid markup from a valid tool-call block."""

    thought: str
    calls: List[ToolCall]
    status: ToolCallParseStatus
