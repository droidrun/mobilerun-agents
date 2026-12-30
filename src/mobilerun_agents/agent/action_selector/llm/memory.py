"""Translate run memory at the LlamaIndex boundary."""

from typing import Literal
from uuid import uuid4

from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index.core.memory import Memory

from mobilerun_agents.agent.logs.memory import report_memory
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.models.selection import ChatTurn
from mobilerun_agents.agent.models.turn import (
    PromptAttachment,
    PromptImage,
    PromptMessage,
    TurnContext,
)
from mobilerun_agents.agent.utils.llama_index.messages import NATIVE_BLOCK_FORMAT
from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState


class LlamaIndexPromptMemory:
    def __init__(self, source: Memory) -> None:
        self._source = source

    async def read(
        self,
        ctx: TurnContext[AgentState | PlanningState],
        *,
        vision: bool = True,
        selector: Literal["jev", "llm"] | None = None,
    ) -> list[PromptMessage]:
        messages = await read_memory(self._source, ctx)
        if not vision and selector == "llm":
            stripped = []
            for message in messages:
                text_message = ChatMessage(
                    role=message.role,
                    content=message.content,
                    additional_kwargs=message.additional_kwargs if message.role == "tool" else {},
                )
                if message.role == "assistant":
                    for block in message.blocks:
                        match block:
                            case ToolCallBlock():
                                text_message.blocks.append(block)
                stripped.append(text_message)
            messages = stripped
        if selector is not None:
            report_memory(ctx, self._source, messages, selector=selector)
        prompt = []
        for message in messages:
            blocks: list[str | PromptImage | PromptAttachment] = []
            for block in message.blocks:
                match block:
                    case TextBlock(text=text):
                        blocks.append(text)
                    case ImageBlock() if vision:
                        blocks.append(
                            PromptImage(
                                data=block.model_dump()["image"],
                                path=block.path,
                                url=str(block.url) if block.url is not None else None,
                                mime_type=block.image_mimetype,
                                detail=block.detail,
                            )
                        )
                    case ToolCallBlock() if selector == "llm":
                        blocks.append(PromptAttachment(NATIVE_BLOCK_FORMAT, block.model_dump()))
                    case _ if vision:
                        blocks.append(PromptAttachment(NATIVE_BLOCK_FORMAT, block.model_dump()))
            call_id = (
                message.additional_kwargs.get("tool_call_id") if message.role == "tool" else None
            )
            prompt.append(PromptMessage(message.role.value, tuple(blocks), tool_call_id=call_id))
        return prompt

    async def commit(self, turn: ChatTurn, *, enforce_budget: bool) -> None:
        # LlamaIndex retains a single oversized turn by design. Don't admit
        # one when the model has a known context limit.
        source = self._source
        assistant = ChatMessage(role="assistant", content=turn.assistant)
        messages = [ChatMessage(role="user", content=turn.user), assistant]
        call_tokens = 0
        for call in turn.calls:
            call_id = f"call_{uuid4().hex}"
            block = ToolCallBlock(
                tool_call_id=call_id, tool_name=call.tool_name, tool_kwargs=call.tool_kwargs
            )
            assistant.blocks.append(block)
            messages.append(
                ChatMessage(
                    role="tool",
                    content="The next message shows the result.",
                    additional_kwargs={"tool_call_id": call_id},
                )
            )
            if enforce_budget:
                # LlamaIndex's estimate skips ToolCallBlock.
                call_tokens += len(source.tokenizer_fn(block.model_dump_json()))
        if enforce_budget:
            tokens = source._estimate_token_count(messages) + call_tokens
            if tokens > source.token_limit * source.chat_history_token_ratio:
                return
        await source.aput_messages(messages)
