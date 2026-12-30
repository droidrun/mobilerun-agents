"""Allowlisted product events from a single workflow stream."""

import asyncio
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager, suppress
from importlib.metadata import version
from time import monotonic
from typing import Any

from mobilerun import telemetry
from mobilerun.core.operator.bindings import NATIVE_NAMES

from mobilerun_agents.config.settings import get_agent_settings
from mobilerun_agents.config.user_config import AgentConfig, MobileConfig

_AGENTS_VERSION = version("mobilerun-agents")
_PUBLIC_TOOLS = frozenset((*NATIVE_NAMES, "complete"))

_TERMINAL_REASONS: frozenset[str] = frozenset(
    {
        "complete",
        "max_steps",
        "stuck",
        "cycle",
        "abstained",
        "repair_attempts",
        "output_attempts",
        "output_validation",
        "error",
    }
)


class RunAnalytics:
    def __init__(
        self,
        run_id: str,
        *,
        goal: str,
        planner_llm: str,
        selector_llm: str,
        tools: Collection[str],
        max_steps: int,
        timeout: float | None,
        planner_vision: bool,
        selector_vision: bool,
        planning: bool,
        config: MobileConfig,
        platform: str,
        backend: str | None,
    ) -> None:
        self._started_at = monotonic()
        self._run_id = run_id
        self._packages: set[str] = set()
        self._activities: set[tuple[str, str]] = set()
        self._previous: tuple[str, str | None] | None = None
        self._finished = False
        defaults = AgentConfig()
        custom_prompts = (
            {"system_prompt": "custom"}
            if config.agent.system_prompt != defaults.system_prompt
            else {}
        )
        custom_prompts.update(
            {
                name: "custom"
                for name in type(config.agent.decision).model_fields
                if name.endswith("_prompt")
                and getattr(config.agent.decision, name) != getattr(defaults.decision, name)
            }
        )
        platform = str(platform).lower()
        public_tools = [name for name in tools if name in _PUBLIC_TOOLS]
        properties: dict[str, Any] = {
            "run_id": run_id,
            "agents_version": _AGENTS_VERSION,
            "goal_length": len(goal),
            "platform": platform if platform in ("android", "ios") else "unknown",
            "backend": backend,
            "llms": {
                "manager": planner_llm,
                "executor": selector_llm if planning else "None",
                "fast_agent": "None" if planning else selector_llm,
                "app_opener": "None",
            },
            "tools": ",".join(sorted(public_tools)),
            "other_tools_count": len(tools) - len(public_tools),
            "max_steps": max_steps,
            "timeout": timeout,
            "vision": {
                "manager": planner_vision,
                "executor": selector_vision if planning else False,
                "fast_agent": False if planning else selector_vision,
            },
            "reasoning": planning,
            "enable_tracing": config.tracing.enabled,
            "custom_prompts": custom_prompts,
        }
        telemetry.capture("run_started", properties)

    def on_observe(self, package: str | None, activity: str | None, step: int) -> None:
        if self._finished or not package or (package, activity) == self._previous:
            return
        self._previous = package, activity
        self._packages.add(package)
        if activity:
            self._activities.add((package, activity))
        telemetry.capture(
            "app_visited",
            {
                "run_id": self._run_id,
                "agents_version": _AGENTS_VERSION,
                "package_name": package,
                "activity_name": activity,
                "step_number": step,
            },
        )

    async def finish(
        self, success: bool, steps: int, reason: str, error: str | None = None
    ) -> None:
        if self._finished:
            return
        self._finished = True
        telemetry.capture(
            "run_finished",
            {
                "run_id": self._run_id,
                "agents_version": _AGENTS_VERSION,
                "duration_seconds": round(monotonic() - self._started_at, 3),
                "success": success,
                "steps": steps,
                "reason": reason if reason in _TERMINAL_REASONS else "unknown",
                "error": error,
                "unique_packages_count": len(self._packages),
                "unique_activities_count": len(self._activities),
            },
        )
        await self._flush()

    @classmethod
    @asynccontextmanager
    async def report_setup_failure(cls) -> AsyncIterator[asyncio.Event]:
        run_started = asyncio.Event()
        try:
            yield run_started
        except Exception as error:
            if not run_started.is_set():
                telemetry.capture(
                    "run_setup_failed",
                    {"agents_version": _AGENTS_VERSION, "error": type(error).__name__},
                )
                await cls._flush()
            raise

    @staticmethod
    async def _flush() -> None:
        with suppress(Exception):
            await asyncio.to_thread(
                telemetry.flush, get_agent_settings().MOBILERUN_FINALIZE_TELEMETRY_SECONDS
            )
