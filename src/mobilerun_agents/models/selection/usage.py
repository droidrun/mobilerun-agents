"""Normalized token usage from an LLM reply."""

from pydantic import BaseModel


class Usage(BaseModel):
    """Counts per received reply. None means unreported, not zero."""

    request_tokens: int | None = None
    response_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    requests: int = 1
