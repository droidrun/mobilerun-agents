import asyncio
from dataclasses import replace
from importlib import metadata
from unittest.mock import patch

import pytest
from mobilerun import Tasks
from mobilerun.core.operator import load_operator
from mobilerun_core.domains import wait_or_stop
from mobilerun_core.testing import FakeDevice

from tests.demo.foreground_operator import ForegroundOperator


def test_plugin_entry() -> None:
    entry = metadata.EntryPoint(
        name="foreground",
        value="tests.demo.foreground_operator:ForegroundOperator",
        group="mobilerun.operators",
    )
    with patch.object(metadata, "entry_points", return_value=[entry]):
        assert load_operator("foreground") is ForegroundOperator


def test_runs_only_selected_action_and_checks_focus() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            operator = ForegroundOperator(tools=[phone.start_app])
            tasks = Tasks(device=phone, agent=operator)
            for steps in (1, 0):
                task = await tasks.run(task="com.example.notes", max_steps=1)
                result = await wait_or_stop(task)
                assert result.succeeded
                assert result.steps == steps
            assert phone.calls == [("start_app", "com.example.notes")]

    asyncio.run(run())


def test_explicit_tap_selection_denies_launch() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            tasks = Tasks(device=phone, agent=ForegroundOperator(tools=[phone.tap]))
            result = await wait_or_stop(await tasks.run(task="com.example.notes"))
            assert not result.succeeded
            assert result.message == "start_app unavailable"
            assert phone.calls == []

    asyncio.run(run())


def test_missing_focus_prevents_launch() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            screen = await phone.observe(screenshot=False)
            with patch.object(phone, "observe", return_value=replace(screen, focused_app=None)):
                operator = ForegroundOperator(tools=[phone.start_app])
                result = await operator.do(phone, "com.example.notes", timeout=0.01)
            assert not result.success
            assert result.answer == "Foreground app unavailable"
            assert phone.calls == []

    asyncio.run(run())


def test_missing_focus_after_launch_recovers_without_relaunching() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            screen = await phone.observe(screenshot=False)
            observations = [
                screen,
                replace(screen, focused_app=None),
                replace(screen, focused_app="com.example.notes"),
            ]
            operator = ForegroundOperator(tools=[phone.start_app])
            with patch.object(phone, "observe", side_effect=observations):
                result = await operator.do(phone, "com.example.notes", max_steps=1)

            assert result.success
            assert result.steps == 1
            assert phone.calls == [("start_app", "com.example.notes")]

    asyncio.run(run())


def test_unchanged_focus_exhausts_budget() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            initial = await phone.observe(screenshot=False)
            with patch.object(phone, "observe", return_value=initial):
                tasks = Tasks(device=phone, agent=ForegroundOperator(tools=[phone.start_app]))
                result = await wait_or_stop(await tasks.run(task="com.example.notes", max_steps=1))
            assert not result.succeeded
            assert result.message == "Step limit reached"
            assert phone.calls == [("start_app", "com.example.notes")]

    asyncio.run(run())


def test_deadline_interrupts_observation_before_launch() -> None:
    async def run() -> None:
        async with FakeDevice.build() as phone:
            operator = ForegroundOperator(tools=[phone.start_app])

            async def blocked(*, screenshot: bool) -> None:
                await asyncio.sleep(0.1)
                raise AssertionError("Observation exceeded the deadline")

            with patch.object(phone, "observe", blocked), pytest.raises(TimeoutError):
                await operator.do(phone, "com.example.notes", timeout=0.01)
            assert phone.calls == []

    asyncio.run(run())
