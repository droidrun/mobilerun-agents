import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import httpx
import pytest
from click.testing import CliRunner
from mobilerun.cli.app import cli as root_cli
from mobilerun.cli.base import menu, prompts, safety
from mobilerun.models.billing import Billing
from mobilerun_core import DeviceDescriptor
from mobilerun_core.errors import CloudCredentialsRequired
from mobilerun_sdk import NotFoundError
from mobilerun_sdk.types import TaskStopResponse
from mobilerun_sdk.types.task_list_response import Item
from mobilerun_sdk.types.task_retrieve_response import Task

from mobilerun_agents.cli.agent import list as list_cli
from mobilerun_agents.cli.agent import run as cli
from mobilerun_agents.cli.agent import status as status_cli
from mobilerun_agents.cli.agent import stop as stop_cli
from mobilerun_agents.cli.agent.group import agent

TASK_FIELDS = {
    "id": "task-1",
    "deviceId": "phone-1",
    "displayId": 0,
    "llmModel": "fixture-model",
    "ownerId": "owner",
    "status": "running",
    "terminal": False,
    "task": "Open settings",
    "tmpDevice": False,
    "userId": "user",
}


@pytest.fixture(autouse=True)
def noninteractive(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: False)


@pytest.fixture
def remote(monkeypatch):
    service = Mock(
        list=Mock(),
        get=AsyncMock(return_value=Task(**TASK_FIELDS, steps=3, message="Opening Settings")),
        stop=AsyncMock(return_value=TaskStopResponse(cancelled=True)),
    )
    opened = []

    @asynccontextmanager
    async def client(**kwargs):
        opened.append(True)
        yield object()

    for command in (list_cli, status_cli, stop_cli):
        monkeypatch.setattr(command, "open_client", client)
        monkeypatch.setattr(command, "CloudTasks", lambda _: service)
    return service, opened


def test_status_shows_available_results(remote):
    result = CliRunner().invoke(agent, ["status", "abc"])
    assert result.exit_code == 0, result.output
    assert "running" in result.output
    assert "Opening Settings" in result.output
    remote[0].get.assert_awaited_once_with("abc")


def test_submission_unknown_shows_retry_guidance(monkeypatch):
    import httpx
    from mobilerun_core import AsyncMobilerun
    from mobilerun_sdk import AsyncMobilerun as SDK

    def respond(request):
        raise httpx.ReadTimeout("response lost", request=request)

    @asynccontextmanager
    async def open_client(**kwargs):
        async with (
            SDK(
                api_key="fake",
                max_retries=0,
                base_url="https://sdk.test/v1",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            ) as sdk,
            AsyncMobilerun(client=sdk) as run,
        ):
            yield run

    monkeypatch.setattr(cli, "open_client", open_client)
    result = CliRunner().invoke(root_cli, ["agent", "run", "goal", "phone", "--yes"])
    assert result.exit_code == 1
    assert "check `mobilerun agent list` before retrying" in result.output


def test_sdk_error_is_printed_with_type_status_and_message(remote):
    import httpx
    from mobilerun_sdk import APIStatusError

    request = httpx.Request("GET", "https://sdk.test/v1/tasks/abc")
    remote[0].get.side_effect = APIStatusError(
        "Cloud returned an error", response=httpx.Response(402, request=request), body={}
    )
    result = CliRunner().invoke(root_cli, ["agent", "status", "abc"])
    assert result.exit_code == 1
    assert "APIStatusError" in result.output
    assert "402" in result.output
    assert "Cloud returned an error" in result.output
    assert "Traceback" not in result.output


def test_status_json_preserves_result_fields(remote):
    remote[0].get.return_value = Task(
        **(TASK_FIELDS | {"status": "completed", "terminal": True}), steps=3, output={"ok": True}
    )
    result = CliRunner().invoke(agent, ["status", "abc", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "id": "task-1",
        "device_id": "phone-1",
        "display_id": 0,
        "llm_model": "fixture-model",
        "owner_id": "owner",
        "state": "completed",
        "instruction": "Open settings",
        "terminal": True,
        "tmp_device": False,
        "user_id": "user",
        "steps": 3,
        "output": {"ok": True},
    }


def test_status_prompts_for_missing_task_id(remote, monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(menu, "text_prompt", lambda label: "prompted-id")
    result = CliRunner().invoke(agent, ["status"])
    assert result.exit_code == 0, result.output
    remote[0].get.assert_awaited_once_with("prompted-id")


def test_run_json_missing_instruction_prompt_does_not_write_stdout(monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)

    def prompt(label):
        assert label == "Goal"
        print("instruction prompt")
        return ""

    monkeypatch.setattr(prompts, "text_prompt", prompt)
    result = CliRunner().invoke(agent, ["run", "--model", "x", "--json"])
    assert result.stdout == ""
    assert "instruction prompt" in result.stderr


def test_status_requires_cloud_login(monkeypatch):
    def missing(*args, **kwargs):
        raise CloudCredentialsRequired()

    monkeypatch.setattr(status_cli, "open_client", missing)
    result = CliRunner().invoke(agent, ["status", "abc"])
    assert result.exit_code == 1
    assert "Not logged in" in result.stderr
    assert "mobilerun account login" in result.stderr


@pytest.mark.parametrize(
    "interactive,answer,yes,allowed,exit_code",
    [
        (True, True, False, True, 0),
        (True, False, False, False, 0),
        (True, False, True, True, 0),
        (False, False, True, True, 0),
        (False, False, False, False, 1),
    ],
)
def test_stop_requires_consent_before_opening_client(
    remote, monkeypatch, interactive, answer, yes, allowed, exit_code
):
    service, opened = remote
    monkeypatch.setattr(menu, "is_interactive", lambda: interactive)
    prompt = AsyncMock(return_value=answer)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    args = ["stop", "abc"] + (["--yes"] if yes else [])
    result = CliRunner().invoke(agent, args)
    assert result.exit_code == exit_code, result.output
    assert prompt.await_count == int(interactive and not yes)
    if allowed:
        service.get.assert_awaited_once_with("abc")
        service.stop.assert_awaited_once_with("abc")
        assert "Stop requested for task abc" in result.output
    else:
        assert not opened
        service.get.assert_not_awaited()
        service.stop.assert_not_awaited()
    if exit_code:
        assert "pass --yes" in result.stderr


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_stop_skips_finished_tasks(remote, state):
    service, _ = remote
    service.get.return_value = Task(**(TASK_FIELDS | {"status": state, "terminal": True}))
    result = CliRunner().invoke(agent, ["stop", "abc", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "abc", "state": state}
    service.stop.assert_not_awaited()


def test_stop_uses_api_terminal_flag(remote):
    service, _ = remote
    service.get.return_value = Task(**(TASK_FIELDS | {"terminal": True}))
    result = CliRunner().invoke(agent, ["stop", "abc", "--yes"])
    assert result.exit_code == 0, result.output
    service.stop.assert_not_awaited()


def test_stop_json_sends_confirmation_to_stderr(remote, monkeypatch):
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))
    result = CliRunner().invoke(agent, ["stop", "abc", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "abc", "cancelled": True}
    assert "This stops the task." in result.stderr


def test_stop_reports_rejected_cancellation(remote):
    remote[0].stop.return_value = TaskStopResponse(cancelled=False)
    result = CliRunner().invoke(agent, ["stop", "abc", "--yes"])
    assert result.exit_code == 1
    assert "Task abc was not stopped" in result.stderr


def test_run_declares_task_credit_billing_without_checkout_options():
    with click.Context(agent) as context:
        command = agent.get_command(context, "run")
    assert command is not None
    assert getattr(command, "billing", None) == Billing("cloud runs: cloud task credits")
    option_names = [parameter.name for parameter in command.params]
    assert option_names.count("yes") == option_names.count("as_json") == 1
    assert "plan" not in option_names and "payment_timeout" not in option_names

    result = CliRunner().invoke(root_cli, ["billing", "commands", "--json"])
    assert result.exit_code == 0, result.output
    agent_rows = [row for row in json.loads(result.stdout) if row["command"].startswith("agent ")]
    assert agent_rows == [
        {
            "command": "agent run",
            "charges": "cloud runs: cloud task credits",
            "plans": [],
            "checkout": False,
        }
    ]


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--setup", "named"], "--setup requires --local"),
        (["--agent-config", "missing-agents.yaml"], "--agent-config requires --local"),
        (["--mask"], "--mask requires --local"),
        (["--operator", "custom"], "--operator requires --local"),
        (["--local", "--model", "x"], "--model is only for cloud runs"),
        (["--local", "--no-reasoning"], "--reasoning/--no-reasoning is only for cloud runs"),
        (["--local", "--timeout", "10"], "--timeout is only for cloud runs"),
        (["--local", "--base-url", "https://example.test"], "--base-url is only for cloud runs"),
        (["--device", "different"], "DEVICE and --device refer to different devices"),
    ],
)
def test_run_rejects_conflicting_options_before_billing(flags, message):
    result = CliRunner().invoke(agent, ["run", "goal", "phone", *flags])
    assert result.exit_code == 2, result.output
    assert message in result.stderr


def test_run_forwards_options_and_keeps_json_stdout_clean(monkeypatch):
    calls = []

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
        )

    class Operator:
        def __init__(self):
            pass

        async def submit(self, device, instruction, **kwargs):
            calls.append(
                (
                    device,
                    instruction,
                    {
                        **kwargs,
                    },
                )
            )
            return "task-1"

    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: Operator())
    monkeypatch.setattr(cli, "open_client", open_client)
    result = CliRunner().invoke(
        agent,
        [
            "run",
            "--device",
            "phone",
            "go",
            "--model",
            "x",
            "--vision",
            "off",
            "--reasoning",
            "--timeout",
            "15",
            "--steps",
            "3",
            "-y",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "phone",
            "go",
            {
                "llm_model": "x",
                "vision": False,
                "reasoning": True,
                "execution_timeout": 15,
                "max_steps": 3,
            },
        )
    ]
    assert json.loads(result.stdout) == {"task_id": "task-1"}


def test_run_omitted_options_and_picker(monkeypatch):
    calls = []

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
        )

    class Operator:
        def __init__(self):
            pass

        async def submit(self, device, instruction, **kwargs):
            calls.append(
                (
                    device,
                    instruction,
                    {
                        **kwargs,
                    },
                )
            )
            return "task-1"

    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: Operator())
    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "select_prompt", lambda *args: "cloud")
    monkeypatch.setattr(
        cli, "pick_device", AsyncMock(return_value=DeviceDescriptor(id="picked", backend="cloud"))
    )
    result = CliRunner().invoke(agent, ["run", "open settings", "--yes"])
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "picked",
            "open settings",
            {},
        )
    ]


def test_run_requires_confirmation_noninteractively(monkeypatch):
    monkeypatch.setattr(safety, "can_prompt", lambda stream: False)
    submit = AsyncMock()
    open_client = AsyncMock()
    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: SimpleNamespace(submit=submit))
    monkeypatch.setattr(cli, "open_client", open_client)
    result = CliRunner().invoke(agent, ["run", "--device", "phone", "go"])
    assert result.exit_code != 0
    assert "pass --yes" in str(result.exception) or "pass --yes" in result.output
    open_client.assert_not_called()
    submit.assert_not_called()


@pytest.mark.parametrize("goal", ["", "   "])
def test_blank_hosted_goal_rejected_before_billing(monkeypatch, goal):
    prompt = AsyncMock()
    client = Mock()
    monkeypatch.setattr(safety, "can_prompt", lambda _: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    monkeypatch.setattr(cli, "open_client", client)
    result = CliRunner().invoke(agent, ["run", goal, "phone"])
    assert result.exit_code != 0
    prompt.assert_not_awaited()
    client.assert_not_called()


@pytest.mark.parametrize("as_json", [False, True])
def test_run_response_is_returned_after_start(monkeypatch, as_json):
    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
        )

    class Operator:
        def __init__(self):
            pass

        async def submit(self, *args, **kwargs):
            return "task-1"

    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: Operator())
    monkeypatch.setattr(cli, "open_client", open_client)
    args = ["run", "--device", "phone", "go", "--yes"]
    if as_json:
        args.append("--json")
    result = CliRunner().invoke(agent, args)
    assert result.exit_code == 0
    assert "task-1" in result.stdout


def test_run_confirms_before_start(monkeypatch):
    prompt = AsyncMock(return_value=False)
    monkeypatch.setattr(safety, "can_prompt", lambda stream: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", prompt)
    result = CliRunner().invoke(agent, ["run", "--device", "phone", "go"])
    assert result.exit_code != 0
    prompt.assert_awaited_once_with(
        "May be charged: cloud runs: cloud task credits. Continue?",
        default=False,
    )


def test_json_picker_uses_stderr_for_interactivity_and_prompt(monkeypatch):
    import sys

    import click

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
        )

    async def picker(*args):
        click.echo("Pick a phone")
        return DeviceDescriptor(id="picked", backend="cloud")

    class Operator:
        def __init__(self):
            pass

        async def submit(self, *args, **kwargs):
            return "task-1"

    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: Operator())
    monkeypatch.setattr(cli, "open_client", open_client)
    monkeypatch.setattr(menu, "is_interactive", lambda: sys.stdout is sys.stderr)
    monkeypatch.setattr(prompts, "select_prompt", lambda *args: "cloud")
    monkeypatch.setattr(cli, "pick_device", picker)
    result = CliRunner().invoke(agent, ["run", "go", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"task_id": "task-1"}
    assert "Pick a phone" in result.stderr


def test_operator_list_table_and_json(remote):
    async def items(**kwargs):
        yield Item(**TASK_FIELDS)

    remote[0].list.side_effect = items
    result = CliRunner().invoke(agent, ["list", "--status", "running", "--limit", "3"])
    assert result.exit_code == 0, result.output
    for text in ("task-1", "phone-1", "running", "Open settings", "cloud"):
        assert text in result.output
    remote[0].list.assert_called_once_with(status="running", limit=3)
    result = CliRunner().invoke(agent, ["list", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {
            "id": "task-1",
            "state": "running",
            "instruction": "Open settings",
            "device_id": "phone-1",
            "created_at": None,
            "source": "cloud",
        }
    ]


def test_operator_list_empty(remote):
    async def empty(**kwargs):
        for item in ():
            yield item

    remote[0].list.side_effect = empty
    result = CliRunner().invoke(agent, ["list"])
    assert result.exit_code == 0, result.output
    assert "No tasks" in result.output


@pytest.mark.parametrize("args", [["run"], []])
def test_run_prompts_for_instruction_once(monkeypatch, args):
    from unittest.mock import Mock

    prompt = Mock(side_effect=["Open settings and turn on dark mode", ""])
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "select_prompt", lambda *args: "cloud")
    monkeypatch.setattr(prompts, "text_prompt", prompt)
    monkeypatch.setattr(menu, "select_prompt", lambda *a, **k: "run")
    monkeypatch.setattr(safety, "can_prompt", lambda _: True)
    monkeypatch.setattr(safety, "confirm_prompt_async", AsyncMock(return_value=True))
    monkeypatch.setattr(
        cli, "pick_device", AsyncMock(return_value=DeviceDescriptor(id="phone", backend="cloud"))
    )
    submit = AsyncMock(return_value="task-1")

    def Operator():
        return SimpleNamespace(submit=submit)

    @asynccontextmanager
    async def open_client(**kwargs):
        yield SimpleNamespace(
            connect=AsyncMock(side_effect=AssertionError("device connection forbidden")),
        )

    monkeypatch.setattr(cli, "CloudAgentOperator", lambda _: Operator())
    monkeypatch.setattr(cli, "open_client", open_client)
    result = CliRunner().invoke(agent, args)
    assert result.exit_code == 0, result.output
    prompt.assert_called_once_with("Goal")
    assert submit.await_args.args[1] == "Open settings and turn on dark mode"


def test_run_empty_instruction_cancels_once(monkeypatch):
    from unittest.mock import Mock

    prompt = Mock(return_value="  ")
    monkeypatch.setattr(menu, "is_interactive", lambda: True)
    monkeypatch.setattr(prompts, "text_prompt", prompt)
    result = CliRunner().invoke(agent, ["run", "--model", "x"])
    assert result.exit_code == 0
    assert "Cancelled." in result.stderr
    prompt.assert_called_once_with("Goal")


def test_list_not_found_error_has_no_empty_task_id(remote):
    remote[0].list = Mock(
        side_effect=NotFoundError(
            "Not found",
            response=httpx.Response(404, request=httpx.Request("GET", "https://sdk.test")),
            body={},
        )
    )
    result = CliRunner().invoke(agent, ["list"])
    assert result.exit_code == 1
    assert "404" in result.stderr
    assert "Task not found: " not in result.stderr
