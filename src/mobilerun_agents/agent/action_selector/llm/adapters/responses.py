"""Provider adapter."""

from typing import Any

from llama_index.llms.openai.responses import OpenAIResponses
from pydantic import Field


class _Responses(OpenAIResponses):
    api_key: str | None = Field(default=None, repr=False, exclude=True)

    def _get_credential_kwargs(self, is_async: bool = False) -> dict[str, Any]:
        return super()._get_credential_kwargs(is_async) | {"max_retries": 0}
