"""Provider adapter."""

from typing import Any

from llama_index.llms.openrouter import OpenRouter
from pydantic import Field


class _Router(OpenRouter):
    api_key: str | None = Field(default=None, repr=False, exclude=True)

    def _get_credential_kwargs(self, is_async: bool = False) -> dict[str, Any]:
        return super()._get_credential_kwargs(is_async) | {"max_retries": 0}
