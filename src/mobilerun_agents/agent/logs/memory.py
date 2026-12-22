"""Summarize the exact LlamaIndex memory read, without reading any block twice."""

import logging
import re

from llama_index.core.llms import ChatMessage, TextBlock
from llama_index.core.memory import Memory

from mobilerun_agents.models.agent.turn import TurnContext
from mobilerun_agents.models.events import MemoryDetail
from mobilerun_agents.models.workflows.state import AgentState, PlanningState

_log = logging.getLogger("mobilerun_agents.agent.logs.console")


def _count(value: int) -> str:
    return str(value) if value < 1000 else f"{value / 1000:.1f}".removesuffix(".0") + "k"


def report_memory(
    ctx: TurnContext[AgentState | PlanningState],
    memory: Memory,
    messages: list[ChatMessage],
    selector: str = "jev",
) -> None:
    if not _log.isEnabledFor(logging.DEBUG):
        return

    blocks = dict.fromkeys((block.name for block in memory.memory_blocks), "")
    text = "\n".join(
        f"{message.role.value}: {message.content}" for message in messages if message.content
    )
    estimate = memory._estimate_token_count(
        "\n".join(message.content or "" for message in messages) if selector == "jev" else messages
    )
    counts = f"{_count(estimate)}/{_count(memory.token_limit)} tokens"
    lines = [counts]
    for message in messages:
        # The default LlamaIndex template labels the final (possibly truncated)
        # blocks in one text block, whether inserted under the system or user role.
        for block in message.blocks:
            match block:
                case TextBlock(text=rendered) if rendered.startswith(
                    "<memory>\n"
                ) and rendered.endswith("\n</memory>"):
                    for name in blocks:
                        found = re.search(
                            rf"^<{re.escape(name)}>\n(.*?)\n</{re.escape(name)}>$",
                            rendered,
                            re.M | re.S,
                        )
                        if found is not None:
                            blocks[name] = found[1]
    if text:
        lines.append(text)
    ctx.write_event_to_stream(
        MemoryDetail(
            section="memory",
            text="\n".join(lines),
            counts=counts,
            blocks=blocks,
            last_steps=[
                line
                for line in blocks.get("history", "").splitlines()
                if re.match(r"^\d+ · ", line)
            ][-3:],
            selector=selector,
        )
    )
