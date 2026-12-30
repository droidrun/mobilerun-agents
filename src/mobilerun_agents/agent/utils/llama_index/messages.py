"""Build LlamaIndex chat messages from shared provider-neutral prompt data."""

import json
from collections.abc import Iterable
from typing import Any

from llama_index.core.base.llms.types import ContentBlock
from llama_index.core.llms import ChatMessage, ImageBlock, MessageRole, TextBlock
from pydantic import TypeAdapter

from mobilerun_agents.agent.models.turn import PromptAttachment, PromptImage, PromptMessage

NATIVE_BLOCK_FORMAT = "llama-index/content-block"
_NATIVE_BLOCK: TypeAdapter[ContentBlock] = TypeAdapter(ContentBlock)


def format_tool_call(name: str, arguments: dict[str, Any] | str) -> str:
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return f"{name}({payload})"


def chat_messages(messages: Iterable[PromptMessage]) -> list[ChatMessage]:
    result = []
    for message in messages:
        native = ChatMessage(role=MessageRole(message.role))
        if message.tool_call_id is not None:
            native.additional_kwargs["tool_call_id"] = message.tool_call_id
        for block in message.blocks:
            match block:
                case str() as text:
                    native.blocks.append(TextBlock(text=text))
                case PromptImage():
                    native.blocks.append(
                        ImageBlock(
                            image=block.data,
                            path=block.path,
                            url=block.url,
                            image_mimetype=block.mime_type,
                            detail=block.detail,
                        )
                    )
                case PromptAttachment(format=format, payload=payload) if (
                    format == NATIVE_BLOCK_FORMAT
                ):
                    native.blocks.append(_NATIVE_BLOCK.validate_python(payload))
        result.append(native)
    return result
