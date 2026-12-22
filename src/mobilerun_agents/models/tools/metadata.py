import json
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mobilerun_agents.models.tools.indexed_metadata import IndexedToolMetadata


class Source(Enum):
    DEVICE = "device"
    AGENT = "agent"
    RESOURCE = "resource"


@dataclass
class ActionMetadata(IndexedToolMetadata):
    source: Source = Source.AGENT
    canonical_name: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict, repr=False)

    def get_parameters_dict(self) -> dict[str, Any]:
        return deepcopy(self.input_schema)

    @property
    def fn_schema_str(self) -> str:
        return json.dumps(self.input_schema, ensure_ascii=False)
