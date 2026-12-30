from importlib.metadata import version
from threading import get_ident

import pytest
from mobilerun import telemetry

from mobilerun_agents.agent.analytics import consumer
from mobilerun_agents.agent.analytics.consumer import RunAnalytics
from mobilerun_agents.config.user_config import MobileConfig


def test_agents_version_is_from_installed_distribution():
    assert consumer._AGENTS_VERSION == version("mobilerun-agents")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reason",
    [
        "complete",
        "max_steps",
        "stuck",
        "cycle",
        "abstained",
        "repair_attempts",
        "output_attempts",
        "output_validation",
        "error",
    ],
)
async def test_finish_preserves_known_reasons(monkeypatch, reason):
    events = []
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))
    monkeypatch.setattr(telemetry, "flush", lambda timeout: None)
    analytics = RunAnalytics(
        "fixture-run",
        goal="",
        planner_llm="None",
        selector_llm="None",
        tools=[],
        max_steps=1,
        timeout=None,
        planner_vision=False,
        selector_vision=False,
        planning=False,
        config=MobileConfig(),
        platform="unknown",
        backend=None,
    )
    await analytics.finish(False, 0, reason)
    assert events[-1][1]["reason"] == reason


@pytest.mark.anyio
async def test_visit_and_finish_events_keep_run_id_and_flush_off_loop(monkeypatch):
    events = []
    flushes = []
    loop_thread = get_ident()
    now = 100.0
    monkeypatch.setattr(consumer, "monotonic", lambda: now)
    monkeypatch.setattr(consumer, "_AGENTS_VERSION", "1.2.3")
    monkeypatch.setattr(telemetry, "capture", lambda name, props: events.append((name, props)))

    def flush(timeout):
        nonlocal now
        now = 500.0
        flushes.append((timeout, get_ident()))

    monkeypatch.setattr(telemetry, "flush", flush)
    monkeypatch.setenv("MOBILERUN_FINALIZE_TELEMETRY_SECONDS", "1.25")
    properties = {
        "agents_version": "1.2.3",
        "goal": "Find réglages 🔎",
        "platform": "unknown",
        "backend": None,
        "llms": {
            "manager": "None",
            "executor": "None",
            "fast_agent": "FakeLLM",
            "app_opener": "None",
        },
        "tools": "complete,local_lookup,note,sample__status,tap,wait",
        "max_steps": 10,
        "timeout": 30.0,
        "vision": {"manager": False, "executor": False, "fast_agent": True},
        "reasoning": False,
        "enable_tracing": True,
        "custom_prompts": {"system_prompt": "custom"},
    }
    analytics = RunAnalytics(
        "fixture-run",
        goal="Find réglages 🔎",
        planner_llm="None",
        selector_llm="FakeLLM",
        tools=["wait", "tap", "complete", "local_lookup", "sample__status", "note"],
        max_steps=10,
        timeout=30.0,
        planner_vision=False,
        selector_vision=True,
        planning=False,
        config=MobileConfig(agent={"system_prompt": "custom"}, tracing={"enabled": True}),
        platform="fixture-platform",
        backend=None,
    )
    now = 110.0
    analytics.on_observe("app", "Home", 1)
    analytics.on_observe("app", "Home", 2)
    analytics.on_observe("app", "Settings", 3)
    analytics.on_observe("app", "Home", 4)
    now = 112.34567
    await analytics.finish(True, 4, "complete")
    await analytics.finish(False, 99, "max_steps")
    assert events == [
        ("run_started", {"run_id": "fixture-run", **properties}),
        (
            "app_visited",
            {
                "run_id": "fixture-run",
                "agents_version": "1.2.3",
                "package_name": "app",
                "activity_name": "Home",
                "step_number": 1,
            },
        ),
        (
            "app_visited",
            {
                "run_id": "fixture-run",
                "agents_version": "1.2.3",
                "package_name": "app",
                "activity_name": "Settings",
                "step_number": 3,
            },
        ),
        (
            "app_visited",
            {
                "run_id": "fixture-run",
                "agents_version": "1.2.3",
                "package_name": "app",
                "activity_name": "Home",
                "step_number": 4,
            },
        ),
        (
            "run_finished",
            {
                "run_id": "fixture-run",
                "agents_version": "1.2.3",
                "duration_seconds": 12.346,
                "success": True,
                "steps": 4,
                "reason": "complete",
                "error": None,
                "unique_packages_count": 1,
                "unique_activities_count": 2,
            },
        ),
    ]
    [(timeout, worker_thread)] = flushes
    assert timeout == 1.25
    assert worker_thread != loop_thread
