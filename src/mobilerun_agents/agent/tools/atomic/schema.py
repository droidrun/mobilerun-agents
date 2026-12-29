"""Expand finite parameter schemas and report skipped tools."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

from llama_index.core.tools import BaseTool
from mobilerun.models.context import JSONValue

from mobilerun_agents.agent.workflows.core.state import Action
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import DecisionConfig, ToolsConfig

from ..helpers import coordinate_pairs
from .scope import action_scope


@dataclass(frozen=True)
class AtomicTool:
    action: Action
    label: str = ""
    context: str = ""


def _display_value(value: JSONValue) -> str:
    return value if type(value) is str else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _resolve_ref(field: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    ref = field.get("$ref", "")
    if ref.startswith("#/$defs/"):
        return definitions.get(ref.removeprefix("#/$defs/"), {}) | field
    return field


def _finite_values(
    field: dict[str, Any],
    definitions: dict[str, Any],
    refs: frozenset[str] = frozenset(),
) -> list[JSONValue] | None:
    ref = field.get("$ref")
    if ref in refs:
        return None
    if ref:
        refs = refs | {ref}
    field = _resolve_ref(field, definitions)
    if "enum" in field:
        return field["enum"]
    if "const" in field:
        return [field["const"]]
    if "anyOf" in field:
        combined: dict[str, JSONValue] = {}
        for branch in field["anyOf"]:
            values = _finite_values(branch, definitions, refs)
            if values is None:
                return None
            for value in values:
                combined[json.dumps(value, sort_keys=True)] = value
        return list(combined.values())
    match field.get("type"):
        case "boolean":
            return [False, True]
        case "null":
            return [None]
        case _:
            return None


def from_schema(
    member: BaseTool,
    tools: ToolsConfig,
    decision: DecisionConfig,
    accepts: Callable[[str, dict[str, JSONValue]], bool],
    *,
    zero_args_only: bool = False,
) -> list[AtomicTool]:
    metadata = member.metadata
    name = metadata.get_name()
    schema = metadata.get_parameters_dict()
    properties = schema.get("properties", {})
    if properties and (zero_args_only or coordinate_pairs(properties)):
        return []
    required = frozenset(schema.get("required", ()))
    definitions = schema.get("$defs", {})
    domains: dict[str, list[JSONValue]] = {}
    for key, field in sorted(properties.items()):
        values = _finite_values(field, definitions)
        if values is None and key not in required:
            continue
        if not values:
            return []
        domains[key] = sorted(values, key=lambda value: json.dumps(value, sort_keys=True))
    limit = tools.max_schema_combinations
    accepted: list[dict[str, JSONValue]] = []
    for combination in product(*domains.values()):
        arguments = dict(zip(domains, combination, strict=True))
        if not accepts(name, arguments):
            continue
        if len(accepted) == limit:
            return []
        accepted.append(arguments)
    scope = action_scope(member)
    return [
        AtomicTool(
            Action(name, arguments, scope),
            render_prompt(
                decision.candidate_prompt,
                kind="schema",
                name=name,
                arguments=[_display_value(value) for value in arguments.values()],
            ),
            metadata.description,
        )
        for arguments in accepted
    ]
