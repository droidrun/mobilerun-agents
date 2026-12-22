"""Decisions a planner can return to the workflow."""

from dataclasses import dataclass

from pydantic import JsonValue


@dataclass(frozen=True)
class Plan:
    subgoals: tuple[str, ...]
    findings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finish:
    success: bool
    message: str
    output: dict[str, JsonValue] | None = None
