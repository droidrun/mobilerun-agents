from __future__ import annotations

import inspect
import json
from collections.abc import Collection, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any

from mobilerun.core.extensions import Tool as FrameworkTool
from mobilerun.core.operator.bindings import BoundAction
from pydantic import BaseModel

from mobilerun_agents.agent.workflows.core.snapshot import StepScreen
from mobilerun_agents.config.prompts import render_prompt

from ..declarations.tool import Tool
from ..models.metadata import ActionMetadata, Source
from ..utils.naming.alias import model_name
from ..utils.schema.arguments import argument_model
from .registry_tool import RegistryTool

# The model sees a closed subset with stricter options than the Python facade.
_NATIVE_FIELDS = {
    "swipe": ("x1", "y1", "x2", "y2", "ms"),
    "type": ("text", "clear"),
    "stop_app": ("app_id",),
    "list_apps": ("include_system_apps",),
    "open_deep_link": ("deep_link",),
}
_NATIVE_DESCRIPTIONS = {
    "tap_element": "Tap an element by its displayed index.",
    "swipe": "Swipe between two screen points.",
    "wait": "Wait for the screen to finish loading or changing.",
    "stop_app": "Stop a running app without clearing its data.",
    "open_deep_link": "Open an HTTP or HTTPS URL on the phone.",
}


@dataclass(frozen=True)
class ToolEntry:
    tool: RegistryTool
    arguments: type[BaseModel] | None = None
    local: Tool | None = None
    extension: FrameworkTool | None = None
    action: BoundAction | None = None

    def validate(self, arguments: dict[str, Any]) -> BaseModel:
        if self.extension is not None:
            return self.extension.validate_arguments(arguments)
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
                *(
                    {"vault__type_secret", "vault.type_secret", "type_secret"}
                    if canonical == "extensions.credential_type_field"
                    else ()
                ),
                model_name(canonical),
                self.extension.name if self.extension else canonical,
            }
        )

    @classmethod
    def native(
        cls, actions: Collection[BoundAction], screen: StepScreen | None
    ) -> Iterator[ToolEntry]:
        for spec in actions:
            name = spec.name
            if name == "tap_element" and screen is None:
                continue
            if name == "tap_element":
                arguments = argument_model(name, {"index": (int, ...)})
            elif name == "wait":
                arguments = argument_model(name, {})
            elif name in _NATIVE_FIELDS:
                fields = spec.arguments.model_fields
                arguments = argument_model(
                    name,
                    {
                        "include_system" if parameter == "include_system_apps" else parameter: (
                            fields[parameter].annotation,
                            copy(fields[parameter]),
                        )
                        for parameter in _NATIVE_FIELDS[name]
                    },
                )
            else:
                arguments = spec.arguments
            yield cls(
                RegistryTool(
                    ActionMetadata(
                        name=name,
                        canonical_name=name,
                        description=_NATIVE_DESCRIPTIONS.get(name, spec.description),
                        fn_schema=arguments,
                        input_schema=arguments.model_json_schema(),
                        source=Source.DEVICE,
                        ui_indexed=name == "tap_element",
                    )
                ),
                arguments,
                action=spec,
            )

    @classmethod
    def from_local(cls, member: Tool, output: type[BaseModel] | None = None) -> ToolEntry:
        if "device" in member.injected.values():
            raise ValueError("Tools must be bound before registration")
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
    def from_extension(cls, member: FrameworkTool) -> ToolEntry:
        return cls(
            RegistryTool(
                ActionMetadata(
                    name=model_name(member.name),
                    canonical_name=member.canonical_name,
                    description=member.description,
                    fn_schema=None,
                    input_schema=member.input_schema,
                    source=f"extension:{member.canonical_name.partition('.')[0]}",
                )
            ),
            extension=member,
        )
