"""Adapter routing and capabilities not supplied by LlamaIndex."""

from dataclasses import dataclass, field
from typing import Literal

from llama_index.core.llms import LLM

NativeToolAPI = Literal["responses", "chat_completions", "anthropic", "gemini"]


@dataclass(frozen=True)
class Capabilities:
    tool_call_format: Literal["responses", "chat_completions"] | None = None
    max_image_side: int | None = None
    normalized_coords: bool = False
    vision: bool = False
    image_token_limit: int | None = None
    grounding_max_side: int | None = None


@dataclass(frozen=True)
class ModelEntry:
    adapter: type[LLM]
    capabilities: Capabilities = Capabilities()
    kwargs: dict[str, object] = field(default_factory=dict)
    vision_default: bool = False
