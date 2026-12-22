from __future__ import annotations

import inspect
import json
from collections.abc import Collection, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any

from mobilerun_core import AsyncDevice
from pydantic import BaseModel

from mobilerun_agents.agent.tools.declarations.tool import Tool
from mobilerun_agents.agent.tools.projections.registry_tool import RegistryTool
from mobilerun_agents.agent.tools.resources import Tool as ResourceTool
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.config.settings import NATIVE_DESCRIPTIONS, NATIVE_FIELDS, NATIVE_NAMES
from mobilerun_agents.models.tools.metadata import ActionMetadata, Source
from mobilerun_agents.utils.prompts.rendering import render_prompt
from mobilerun_agents.utils.tools.alias import model_name
from mobilerun_agents.utils.tools.arguments import argument_model


@dataclass(frozen=True)
class ToolEntry:
    tool: RegistryTool
    arguments: type[BaseModel] | None = None
    local: Tool | None = None
    resource_tool: ResourceTool | None = None

    def validate(self, arguments: dict[str, Any]) -> BaseModel:
        if self.resource_tool is not None:
            return self.resource_tool.validate(arguments)
        assert self.arguments is not None
        return self.arguments.model_validate_json(
            json.dumps(arguments, allow_nan=False), strict=True
        )

    @property
    def excluded_names(self) -> frozenset[str]:
        metadata = self.tool.metadata
        canonical = metadata.canonical_name
        return frozenset(
            {
                metadata.get_name(),
                canonical,
                model_name(canonical),
            }
        )

    @classmethod
    def native(
        cls, device: AsyncDevice, screen: StepScreen | None, names: Collection[str] | None
    ) -> Iterator[ToolEntry]:
        specs = AsyncDevice.native_actions()
        for name in NATIVE_NAMES:
            if (names is not None and name not in names) or not device.supports(name):
                continue
            if name == "tap_element" and screen is None:
                continue
            spec = specs[name]
            if name == "tap_element":
                arguments = argument_model(name, {"index": (int, ...)})
            elif name == "wait":
                arguments = argument_model(name, {})
            elif name in NATIVE_FIELDS:
                fields = spec.arguments.model_fields
                arguments = argument_model(
                    name,
                    {
                        "include_system" if parameter == "include_system_apps" else parameter: (
                            fields[parameter].annotation,
                            copy(fields[parameter]),
                        )
                        for parameter in NATIVE_FIELDS[name]
                    },
                )
            else:
                arguments = spec.arguments
            yield cls(
                RegistryTool(
                    ActionMetadata(
                        name=name,
                        canonical_name=name,
                        description=NATIVE_DESCRIPTIONS.get(name, spec.description),
                        fn_schema=arguments,
                        input_schema=arguments.model_json_schema(),
                        source=Source.DEVICE,
                        ui_indexed=name == "tap_element",
                    )
                ),
                arguments,
            )

    @classmethod
    def from_local(cls, member: Tool, output: type[BaseModel] | None = None) -> ToolEntry:
        name = member.function.__name__
        arguments = member.arguments
        description = inspect.getdoc(member.function) or name
        schema = arguments.model_json_schema()
        if name == "complete":
            result_schema = output.model_json_schema() if output is not None else None
            description = render_prompt(
                "assets/prompts/complete/description.jinja2", output_schema=result_schema
            )
            # Completion output is validated by the workflow under its distinct retry budget.
            properties = schema["properties"]
            if result_schema is None:
                properties.pop("output", None)
            else:
                properties["output"] = {k: v for k, v in result_schema.items() if k != "$defs"}
                if "$defs" in result_schema:
                    schema["$defs"] = result_schema["$defs"]
        return cls(
            RegistryTool(
                ActionMetadata(
                    name=model_name(name),
                    canonical_name=name,
                    description=description,
                    fn_schema=arguments,
                    input_schema=schema,
                )
            ),
            arguments,
            local=member,
        )

    @classmethod
    def from_resource(cls, member: ResourceTool) -> ToolEntry:
        return cls(
            RegistryTool(
                ActionMetadata(
                    name=model_name(member.name),
                    canonical_name=member.name,
                    description=member.description,
                    fn_schema=member.arguments,
                    input_schema=member.input_schema,
                    source=Source.RESOURCE,
                )
            ),
            member.arguments,
            resource_tool=member,
        )
