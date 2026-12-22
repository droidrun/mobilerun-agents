"""Tool metadata that identifies UI-indexed actions."""

from dataclasses import dataclass

from llama_index.core.tools import ToolMetadata


@dataclass
class IndexedToolMetadata(ToolMetadata):
    ui_indexed: bool = False
