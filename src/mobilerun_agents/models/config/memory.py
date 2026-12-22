from typing import Any

from llama_index.core.memory import InsertMethod
from pydantic import Field, PositiveInt, ValidationInfo, field_validator

from mobilerun_agents.config.settings import DEFAULT_TOKEN_LIMIT, MEMORY_BLOCKS

from .section import Section


class AgentMemoryConfig(Section):
    blocks: list[str] = Field(default_factory=list)
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MemoryConfig(Section):
    token_limit: PositiveInt = DEFAULT_TOKEN_LIMIT
    chat_history_ratio: float = Field(default=0.7, gt=0, lt=1)
    insert_method: InsertMethod = InsertMethod.USER
    executor: AgentMemoryConfig = Field(
        default_factory=lambda: AgentMemoryConfig(blocks=list(MEMORY_BLOCKS["executor"]))
    )
    planner: AgentMemoryConfig = Field(
        default_factory=lambda: AgentMemoryConfig(blocks=list(MEMORY_BLOCKS["planner"]))
    )

    @field_validator("executor", "planner", mode="before")
    @classmethod
    def _default_blocks(cls, value: object, info: ValidationInfo) -> object:
        match value:
            case dict() if "blocks" not in value:
                return {"blocks": list(MEMORY_BLOCKS[info.field_name or ""]), **value}
            case _:
                return value
