"""Translate run memory at the LlamaIndex boundary."""

from typing import Literal
from uuid import uuid4

from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index.core.memory import InsertMethod, Memory
from llama_index.core.storage.chat_store.sql import MessageStatus

from mobilerun_agents.agent.logs.memory import report_memory
from mobilerun_agents.agent.memory import read_memory
from mobilerun_agents.agent.models.selection import ChatTurn
from mobilerun_agents.agent.models.turn import (
    PromptAttachment,
    PromptImage,
    PromptMessage,
    TurnContext,
)
from mobilerun_agents.agent.utils.llama_index.messages import NATIVE_BLOCK_FORMAT, format_tool_call
from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState
from mobilerun_agents.config.prompts import render_prompt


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
        source = self._source
        match source:
            case Memory() if selector is not None:
                # Render live blocks separately without changing the shared memory.
                # Stored turns contain only user, assistant and tool messages.
                view = source.model_copy(update={"insert_method": InsertMethod.SYSTEM})
                messages = await read_memory(view, ctx)
                if selector == "jev":
                    for message in messages:
                        text = message.content or ""
                        if message.role == "user" and text.startswith("<memory>\n"):
                            _, end, screen = text.partition("\n</memory>\n")
                            if end:
                                message.blocks = [TextBlock(text=screen)]
                if messages and messages[0].role == "system":
                    messages.append(ChatMessage(role="user", blocks=messages.pop(0).blocks))
            case _:
                messages = await read_memory(source, ctx)
        if selector == "jev":
            messages = [message for message in messages if message.role != "tool"]
            for index, message in enumerate(messages):
                text_blocks = [
                    (
                        TextBlock(text=format_tool_call(block.tool_name, block.tool_kwargs))
                        if block.block_type == "tool_call"
                        else block
                    )
                    for block in message.blocks
                ]
                messages[index] = message.model_copy(update={"blocks": text_blocks})
        elif not vision and selector == "llm":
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
        assistant_text = None if turn.calls and not turn.assistant else turn.assistant
        assistant = ChatMessage(role="assistant", content=assistant_text)
        messages = [ChatMessage(role="user", content=turn.user), assistant]
        for call in turn.calls:
            call_id = f"call_{uuid4().hex}"
            block = ToolCallBlock(
                tool_call_id=call_id, tool_name=call.tool_name, tool_kwargs=call.tool_kwargs
            )
            assistant.blocks.append(block)
            messages.append(
                ChatMessage(
                    role="tool",
                    content=render_prompt("assets/prompts/llm/tool_call_receipt.jinja2"),
                    additional_kwargs={"tool_call_id": call_id},
                )
            )
        history_limit = source.token_limit * source.chat_history_token_ratio
        tokens = source._estimate_token_count(messages)
        omitted = render_prompt("assets/prompts/llm/earlier_screen.jinja2")
        if enforce_budget and tokens > history_limit:
            messages[0].blocks = [TextBlock(text=omitted)]
            tokens = source._estimate_token_count(messages)
            if tokens > history_limit:
                return

        # Compact before aput_messages can evict whole turns. Keep the two
        # most recent stored screens only while the remaining history fits.
        history = await source.aget_all(status=MessageStatus.ACTIVE)
        total = tokens + source._estimate_token_count(history)
        if total > history_limit:
            screens = [message for message in history if message.role == "user"]
            replacement = source._estimate_token_count(omitted)
            changed = False
            for index, screen in enumerate(screens):
                if index >= len(screens) - 2 and total <= history_limit:
                    break
                saved = source._estimate_token_count(screen) - replacement
                if saved <= 0:
                    continue
                screen.blocks = [TextBlock(text=omitted)]
                changed = True
                total -= saved
                if total <= history_limit / 2:
                    break
            if changed:
                await source.aset(history)
        await source.aput_messages(messages)
