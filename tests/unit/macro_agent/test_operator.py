import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from mobilerun.core.extensions import (
    Extension,
    ToolCall,
    compile_tools,
    run_tool,
    tool_dispatch_guard,
)
from mobilerun.core.extensions import tool as extension_tool
from mobilerun.core.operator import Operator
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.errors.tools import ToolInvocationError
from mobilerun.macro import MacroError, MacroOperator, build_macro, load_macro
from mobilerun.macro.errors import MacroSecretError
from mobilerun.macro.player import MacroPlayer
from mobilerun.models.results import ExecutionResult
from mobilerun_core.domains import DictCredentials, FileCredential
from mobilerun_core.models.elements import PhoneState
from mobilerun_core.testing import FakeMailbox
from mobilerun_sdk.sdk import AsyncCredential
from PIL import Image
from pydantic import BaseModel

from mobilerun_agents import MobilerunAgent, Selection
from mobilerun_agents.agent.action_selector import ActionSelector
from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from mobilerun_agents.macro_agent import MacroAgentOperator
from tests.unit.device_fixtures import FakeDriver, ScriptedStateProvider, fake_device


async def screen_phone(*, first="home", after_one="wrong", failures=None, secure=False):
    class Driver(FakeDriver):
        async def tap(self, x, y):
            await super().tap(x, y)
            show({1: after_one, 2: "repairing", 3: "ready", 4: "done"}[x])

    driver = Driver(failures=failures)
    phone = fake_device(driver=driver)
    initial = await phone.observe(screenshot=True)

    def show(app):
        elements = (
            tuple(replace(node, password=True) for node in initial.elements or ()) if secure else ()
        )
        obs = replace(
            initial, focused_app=app, phone_state=PhoneState(package_name=app), elements=elements
        )
        phone.state_provider = ScriptedStateProvider(obs)

    show(first)
    return phone, driver


class Repair(Operator):
    def __init__(self, taps=(3,), success=True, *, tools=()):
        super().__init__(tools=tools)
        self.taps = taps
        self.success = success
        self.calls = []

    async def _execute(self, device, instruction, **options):
        self.calls.append((device, instruction, options))
        for x in self.taps:
            await device.tap(x, 0)
        return ExecutionResult(success=self.success, device="fake", steps=len(self.taps))


def test_macro_rejects_extensions():
    with pytest.raises(TypeError, match="extensions"):
        MacroAgentOperator(extensions=[])


class Output(BaseModel):
    title: str


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [None, Output.model_construct(title=42)])
async def test_macro_rejects_missing_or_invalid_extracted_output(write_macro, invalid):
    class Extract(Operator):
        async def _execute(self, device, instruction, **options):
            return ExecutionResult(success=True, device="fake", output=invalid)

    source = write_macro([tap(7, 4)])
    phone, _ = await screen_phone()
    async with phone:
        result = await operator(source, Extract()).do(phone, "goal", output=Output)
    assert not result.success and result.output is None


def fp(app):
    return dict(app=app, activity=None, elements=[])


def tap(i, x, before=None, after=None, **details):
    return dict(
        schema_version=3,
        i=i,
        action="tap",
        args=dict(x=x, y=0),
        before=before,
        after=after,
        **details,
    )


def extension(i, name, arguments=None):
    return dict(
        schema_version=3,
        i=i,
        action="extension_call",
        args={"name": name, "arguments": arguments or {}},
    )


def operator(path, agent, **options):
    return MacroAgentOperator(
        path, agent=agent, state_timeout=0, delay_between_actions=0, **options
    )


def taps(driver):
    return [args[0] for name, args, _ in driver.calls if name == "tap"]


def audit(result):
    path = Path(result.trajectory_path)
    return [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]


@pytest.mark.anyio
@pytest.mark.parametrize("phase", ["before", "after"])
async def test_repair_splices_next_version_and_does_not_redispatch(write_macro, phase):
    source = write_macro(
        [
            tap(7, 1, fp("original" if phase == "before" else "home"), fp("ready")),
            tap(8, 4, fp("ready"), note="keep"),
        ]
    )
    original = source.read_bytes()
    repair = Repair((2, 3))
    phone, driver = await screen_phone(after_one="home")
    async with phone:
        result = await operator(source, repair).do(phone, "A broader goal", max_steps=4, timeout=30)
        assert result.success
        assert taps(driver) == ([2, 3, 4] if phase == "before" else [1, 2, 3, 4])
        assert result.steps == len(taps(driver))
        [(device, prompt, options)] = repair.calls
        assert device is phone and '"ready"' in prompt and "A broader goal" not in prompt
        assert "may already have happened" in prompt
        assert options["max_steps"] == (4 if phase == "before" else 3)
        assert 0 < options["timeout"] <= 30
        rows = audit(result)
        assert [(r["by"], r["args"]["x"]) for r in rows] == (
            ([] if phase == "before" else [("macro", 1)])
            + [("agent", 2), ("agent", 3), ("macro", 4)]
        )
        assert all(r["schema_version"] == 3 and r["screens"] for r in rows)

    new = source.with_name("v4.jsonl")
    assert "published" in result.answer and source.read_bytes() == original
    assert load_macro(new)[-1].note == "keep"
    fresh, fresh_driver = await screen_phone()
    async with fresh:
        assert (
            await MacroOperator(new, state_timeout=0, delay_between_actions=0).do(fresh, "goal")
        ).success
        assert taps(fresh_driver) == [2, 3, 4]


@pytest.mark.anyio
@pytest.mark.parametrize("restricted", [False, True])
async def test_supplied_agent_records_repair_in_macro_run(write_macro, restricted):
    from mobilerun.core.operator.bindings import NATIVE_NAMES

    credential = await DictCredentials({"login": "fixture-marker"}).get("/login")

    class Selector(ActionSelector):
        def __init__(self):
            self.calls = iter(
                [
                    ("tap", {"x": 3, "y": 0}),
                    ("complete", {"success": True, "message": "repaired"}),
                    ("tap", {"x": 4, "y": 0}),
                    ("complete", {"success": True, "message": "done"}),
                ]
            )

        async def select(self, ctx, device, memory, registry):
            if restricted:
                assert set(registry.by_name).intersection(NATIVE_NAMES) == {"tap"}
                assert ("credential_type_field" in registry.by_name) == standalone_run
            name, arguments = next(self.calls)
            return Selection(
                calls=[SelectedCall(tool_id=name, tool_name=name, tool_kwargs=arguments)]
            )

    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    standalone_run = False
    agent = (
        MobilerunAgent(selector=Selector(), tools=[credential], native_names={"tap"})
        if restricted
        else MobilerunAgent(selector=Selector())
    )
    config = MobileConfig(tracing={"enabled": False})
    with ConfigLoader.override(config):
        async with phone:
            result = await operator(source, agent, mask_screens=restricted).do(phone, "goal")
            standalone_run = True
            standalone = await agent.do(phone, "next goal")

    assert result.success and standalone.success
    assert taps(driver) == [3, 4]
    assert [(row["by"], row["action"], row["args"]) for row in audit(result)] == [
        ("agent", "tap", {"x": 3, "y": 0}),
    ]
    assert standalone.trajectory_path != result.trajectory_path
    assert [row["args"] for row in audit(standalone)] == [{"x": 4, "y": 0}]


@pytest.mark.anyio
async def test_repair_on_full_hook_recording(write_macro):
    source_phone, source_driver = await screen_phone(after_one="ready")
    async with source_phone, ScreenRecording(source_phone) as recording:
        await source_phone.tap(1, 0)
        await source_phone.tap(4, 0)
        recording.finish("succeeded")
        source = build_macro(recording.run_dir / "steps.jsonl", "inbox")
    assert taps(source_driver) == [1, 4]
    phone, driver = await screen_phone(after_one="home")
    async with phone:
        result = await operator(source, Repair()).do(phone, "goal")
    assert result.success and taps(driver) == [1, 3, 4]
    assert [row.action.arguments["x"] for row in load_macro(source.with_name("v2.jsonl"))] == [3, 4]


@pytest.mark.anyio
@pytest.mark.parametrize("with_tap", [False, True])
async def test_repair_excludes_local_tool_evidence(write_macro, with_tap):
    class LocalRepair(Repair):
        async def _execute(self, device, instruction, **options):
            async def lookup():
                return "fixture"

            await run_tool(ToolCall("lookup", "lookup", {}, "local"), lookup)
            return await super()._execute(device, instruction, **options)

    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    phone, _ = await screen_phone()
    repair = LocalRepair((3,) if with_tap else ())
    async with phone:
        result = await operator(source, repair).do(phone, "goal", max_steps=1)

    assert audit(result)[0]["action"] == "tool_call"
    published = source.with_name("v4.jsonl")
    if with_tap:
        assert result.success
        assert result.steps == 1
        assert [row.action.arguments["x"] for row in load_macro(published)] == [3]
    else:
        assert not result.success
        assert result.steps == 0
        assert "agent repair was not recorded" in result.answer
        assert not published.exists()


@pytest.mark.anyio
async def test_extraction_excludes_local_tool_evidence_from_budget(write_macro):
    class Extract(Repair):
        async def _execute(self, device, instruction, **options):
            async def lookup():
                return "fixture"

            for name in ("first", "second"):
                await run_tool(ToolCall(name, name, {}, "local"), lookup)
            return ExecutionResult(
                success=True, device="fake", steps=1, output=Output(title="ready")
            )

    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone()
    async with phone:
        result = await operator(source, Extract()).do(phone, "goal", output=Output, max_steps=2)

    assert result.success
    assert result.steps == 2
    assert result.output == Output(title="ready")
    assert [row["action"] for row in audit(result)] == ["tap", "tool_call", "tool_call"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case",
    ["later guard", "repair failure", "wrong target", "budget", "unsafe entry", "start offset"],
)
async def test_incomplete_or_unverified_splice_is_not_published(write_macro, case):
    rows = [
        tap(7, 1, fp("home"), fp("ready")),
        tap(8, 4, fp("wrong") if case == "later guard" else fp("ready")),
    ]
    source = write_macro([tap(6, 4), *rows] if case == "start offset" else rows)
    agent = Repair((2,) if case == "wrong target" else (3,), success=case != "repair failure")
    phone, driver = await screen_phone(after_one="wrong" if case == "unsafe entry" else "home")
    async with phone:
        result = await operator(source, agent, start_from_step=int(case == "start offset")).do(
            phone, "goal", max_steps=2 if case == "budget" else None
        )
    assert result.success == (case in {"unsafe entry", "start offset"})
    assert taps(driver) == [1, 2 if case == "wrong target" else 3] + ([4] if result.success else [])
    assert list(source.parent.glob("v*.jsonl")) == [source]
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    if not result.success:
        assert record["status"] == "failed"
        assert record["failed_step"] == (8 if case in {"later guard", "budget"} else 7)


@pytest.mark.anyio
@pytest.mark.parametrize("opt_out", ["config", "env", "operator", "scope"])
async def test_recording_veto_refuses_repair_without_artifacts(
    write_macro, tmp_path, monkeypatch, opt_out
):
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    if opt_out == "env":
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", "false")
    repair = Repair()
    options = {"config": MobileConfig(recording={"enabled": False})} if opt_out == "config" else {}
    if opt_out == "operator":
        options["record"] = False
    phone, driver = await screen_phone()
    async with phone:
        with recording_scope(enabled=opt_out != "scope"):
            result = await operator(source, repair, **options).do(phone, "goal")
    assert not result.success and "recording is disabled" in result.answer
    assert taps(driver) == [1] and not repair.calls and not (tmp_path / "runs").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("borrowed", [False, True])
async def test_replay_owned_recording_receives_credentials_without_changing_borrowed(
    write_macro, monkeypatch, tmp_path, borrowed
):
    from mobilerun_agents.macro_agent import operator as operator_module

    created = []

    class CapturedScreenRecording(ScreenRecording):
        def __init__(self, *args, **kwargs):
            created.append(kwargs.get("resources", ()))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(operator_module, "ScreenRecording", CapturedScreenRecording)
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    phone, _ = await screen_phone(after_one="ready")
    vault = await DictCredentials({"login": "synthetic-value"}).get("/login")
    other_vault = await DictCredentials({"other": "other-value"}).get("/other")
    async with phone:
        if borrowed:
            async with ScreenRecording(phone, resources=[other_vault, vault]) as recorder:
                result = await operator(source, Repair(), tools=[vault], recorder=recorder).do(
                    phone, "goal"
                )
                assert recorder.resources == (other_vault, vault)
            assert created == []
        else:
            result = await operator(source, Repair(), tools=[vault]).do(phone, "goal")
            assert len(created) == 1 and list(created[0]) == [vault]
    assert result.success


_EXPECTED = dict(fp("example.app"), elements=["class:EditText", "class:TextView"])


def credential_driver():
    from io import BytesIO

    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "TextView",
            "text": "handoff-secret",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    return driver


def leaked_files(result):
    return [
        path.name
        for path in Path(result.trajectory_path).rglob("*")
        if path.is_file() and b"handoff-secret" in path.read_bytes()
    ]


@pytest.mark.anyio
async def test_replay_masks_password_and_handoff_vault_in_owned_evidence(write_macro):
    driver = credential_driver()
    driver.ui_tree["a11y_tree"][0].update(text="private-password", isPassword=True)
    source = write_macro([tap(1, 50, _EXPECTED, _EXPECTED)])
    async with fake_device(driver=driver) as phone:
        vault = await DictCredentials({"login": "handoff-secret"}).get("/login")
        result = await operator(source, MobilerunAgent(tools=[vault]), mask_recordings=True).do(
            phone, "replay"
        )
    assert result.success
    screens = list((Path(result.trajectory_path) / "screens").glob("1.*.json"))
    assert len(screens) == 2
    for screen in screens:
        assert "private-password" not in screen.read_text()
        assert "handoff-secret" not in screen.read_text()
        with Image.open(screen.with_suffix(".png")) as pixels:
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == (0, 0, 0)


class ScreenProbe(ActionSelector):
    def __init__(self, *actions):
        self.views = []
        self.calls = iter(
            (
                *actions,
                SelectedCall(
                    tool_id="done",
                    tool_name="complete",
                    tool_kwargs={"success": True, "message": "done", "output": {"title": "ok"}},
                ),
            )
        )

    async def select(self, ctx, device, memory, registry):
        ui = (await ctx.store.get_state()).current.ui
        self.views.append("handoff-secret" in ui.model_dump_json())
        return Selection(thought="handoff-secret", calls=[next(self.calls)])


@pytest.fixture(params=["cloud", "file"])
def unheld_credential(request, tmp_path):
    if request.param == "cloud":
        return AsyncCredential(
            None,
            "app",
            "login",
            info=SimpleNamespace(
                id="owner", credential_name="login", fields=[SimpleNamespace(field_type="password")]
            ),
        )
    return FileCredential(tmp_path / "private.yaml", "app", "login", ["password"])


@pytest.mark.anyio
async def test_unheld_credential_allows_unmasked_handoff(write_macro, unheld_credential):
    source = write_macro([tap(1, 50)])
    probe = ScreenProbe()
    replay = operator(source, MobilerunAgent(probe), tools=[unheld_credential])
    async with fake_device(driver=credential_driver()) as phone:
        result = await replay.do(phone, "read", output=Output)
    assert result.success, result.answer
    assert probe.views == [True]


@pytest.mark.anyio
@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize(
    "location, macro_options, agent_options",
    [
        ("macro", {"mask_screens": True}, {}),
        ("agent", {"mask_recordings": True}, {}),
        ("screen", {}, {"mask_screens": True}),
        ("macro", {}, {"mask_recordings": True}),
        ("agent", {"config": MobileConfig(agent={"mask_screens": True})}, {}),
        ("screen", {"config": MobileConfig(recording={"mask_recordings": True})}, {}),
    ],
)
async def test_masking_rejects_unheld_credential_before_replay(
    write_macro, unheld_credential, record, location, macro_options, agent_options
):
    source = write_macro([tap(1, 50)])
    resources = {"macro": [], "agent": [], "screen": []}
    resources[location].append(unheld_credential)
    agent = MobilerunAgent(tools=resources["agent"], **agent_options).with_masking(
        screen_resources=resources["screen"]
    )
    replay = operator(source, agent, tools=resources["macro"], record=record, **macro_options)
    driver = credential_driver()
    async with fake_device(driver=driver) as phone:
        with pytest.raises(ValueError, match="credential values held in memory"):
            await replay.do(phone, "replay")
    assert driver.calls == []


@pytest.fixture(params=["macro", "agent"])
async def credential_tools(request):
    login = await DictCredentials({"login": "handoff-secret"}).get("/login")
    return ([login], []) if request.param == "macro" else ([], [login])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "step", [tap(1, 50), tap(1, 50, _EXPECTED, _EXPECTED)], ids=["actions", "screens"]
)
@pytest.mark.parametrize("mask, visible", [(True, False), (False, True)])
async def test_handoff_credential_visibility(write_macro, step, credential_tools, mask, visible):
    source = write_macro([step])
    macro_tools, agent_tools = credential_tools
    probe = ScreenProbe()
    agent = MobilerunAgent(probe, tools=agent_tools)
    replay = operator(
        source,
        agent,
        tools=macro_tools,
        mask_screens=mask,
        mask_recordings=mask,
    )
    async with fake_device(driver=credential_driver()) as phone:
        result = await replay.do(phone, "read", output=Output)
    assert result.success, result.answer
    assert probe.views == [visible]
    assert bool(leaked_files(result)) is visible


@pytest.mark.anyio
@pytest.mark.parametrize("mask, visible", [(True, False), (False, True)])
@pytest.mark.parametrize("screen_only", [True, False], ids=["screen-only", "agent-tools"])
async def test_agent_masking_covers_macro_screens(write_macro, mask, visible, screen_only):
    source = write_macro([tap(1, 50, _EXPECTED, _EXPECTED)])
    login = await DictCredentials({"login": "handoff-secret"}).get("/login")
    probe = ScreenProbe()
    agent = MobilerunAgent(probe, tools=[] if screen_only else [login]).with_masking(
        screen_resources=[login] if screen_only else [], mask_screens=mask, mask_recordings=mask
    )
    async with fake_device(driver=credential_driver()) as phone:
        result = await operator(source, agent).do(phone, "read", output=Output)
    assert result.success, result.answer
    assert probe.views == [visible]
    assert bool(leaked_files(result)) is visible


@pytest.mark.anyio
async def test_screen_only_credential_checked_before_replay(write_macro):
    source = write_macro([tap(1, 50, _EXPECTED, _EXPECTED)])
    login = await DictCredentials({"login": "handoff-secret"}).get("/login")
    agent = MobilerunAgent().with_masking(screen_resources=[login])
    driver = credential_driver()
    async with fake_device(driver=driver) as phone, ScreenRecording(phone, mask=True) as recorder:
        with pytest.raises(ValueError, match="credential"):
            await operator(source, agent, recorder=recorder).do(phone, "read")
    assert not taps(driver)


@pytest.mark.anyio
@pytest.mark.parametrize("mask, visible", [(True, False), (False, True)])
async def test_repair_credential_visibility(write_macro, credential_tools, mask, visible):
    source = write_macro([tap(1, 50, fp("other.app"), _EXPECTED)])
    macro_tools, agent_tools = credential_tools
    probe = ScreenProbe(SelectedCall(tool_id="tap", tool_name="tap", tool_kwargs={"x": 3, "y": 0}))
    agent = MobilerunAgent(probe, tools=agent_tools)
    replay = operator(source, agent, tools=macro_tools, mask_screens=mask, mask_recordings=mask)
    async with fake_device(driver=credential_driver()) as phone:
        result = await replay.do(phone, "repair")
    assert result.success, result.answer
    assert probe.views == [visible, visible]
    assert bool(leaked_files(result)) is visible


@pytest.mark.anyio
@pytest.mark.parametrize("mask, visible", [(True, False), (False, True)])
async def test_standalone_credential_visibility(macros, mask, visible):
    login = await DictCredentials({"login": "handoff-secret"}).get("/login")
    probe = ScreenProbe()
    agent = MobilerunAgent(
        probe,
        tools=[login],
        record=True,
        full_evidence=True,
        mask_screens=mask,
        mask_recordings=mask,
    )
    async with fake_device(driver=credential_driver()) as phone:
        result = await agent.do(phone, "read", output=Output)
    assert result.success, result.answer
    assert probe.views == [visible]
    assert bool(leaked_files(result)) is visible


@pytest.mark.anyio
async def test_recording_mask_propagates_to_builtin_handoff_evidence(write_macro):
    marker = "fixture-private-thought"

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            return Selection(
                thought=marker,
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={
                            "success": True,
                            "message": "done",
                            "output": {"title": "ok"},
                        },
                    )
                ],
            )

    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    async with phone:
        result = await operator(source, MobilerunAgent(Selector()), mask_recordings=True).do(
            phone, "read", output=Output
        )
    assert result.success
    evidence = Path(result.trajectory_path) / "agent.json"
    assert not evidence.exists() or marker not in evidence.read_text()


@pytest.mark.anyio
async def test_borrowed_masked_recorder_refuses_custom_handoff(write_macro):
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    custom = Repair()
    async with phone, ScreenRecording(phone, mask=True) as recorder:
        result = await operator(source, custom, recorder=recorder).do(phone, "read", output=Output)
    assert not result.success and not custom.calls
    assert "requires a built-in agent" in result.answer


@pytest.mark.anyio
async def test_recording_mask_alone_refuses_custom_handoff(write_macro):
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    custom = Repair()
    async with phone:
        result = await operator(source, custom, mask_recordings=True).do(
            phone, "read", output=Output
        )
    assert not result.success and not custom.calls
    assert "requires a built-in agent" in result.answer


@pytest.mark.anyio
@pytest.mark.parametrize("setting", ["mask_screens", "mask_recordings"])
async def test_macro_python_config_refuses_custom_handoff(write_macro, setting):
    config = MobileConfig()
    if setting == "mask_screens":
        config.agent.mask_screens = True
    else:
        config.recording.mask_recordings = True
    source = write_macro([tap(1, 1)])
    phone, _ = await screen_phone(after_one="ready")
    custom = Repair()
    with ConfigLoader.override(config):
        result = await operator(source, custom).do(phone, "read", output=Output)
    assert not result.success and not custom.calls
    assert "requires a built-in agent" in result.answer


@pytest.mark.anyio
async def test_macro_python_config_enables_masked_recording(write_macro, monkeypatch):
    from mobilerun_agents.macro_agent import operator as operator_module

    seen = []

    class Capture(ScreenRecording):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("mask"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(operator_module, "ScreenRecording", Capture)
    config = MobileConfig()
    config.recording.mask_recordings = True
    source = write_macro([tap(1, 1, fp("home"), fp("ready"))])
    phone, _ = await screen_phone(after_one="ready")
    with ConfigLoader.override(config):
        result = await operator(source, Repair()).do(phone, "goal")
    assert result.success and seen == [True]


@pytest.mark.anyio
async def test_macro_borrowed_recorder_requires_credential(write_macro, credential_tools):
    source = write_macro([tap(1, 50)])
    macro_tools, agent_tools = credential_tools
    agent = MobilerunAgent(tools=agent_tools)
    async with (
        fake_device(driver=credential_driver()) as phone,
        ScreenRecording(phone, mask=True) as recorder,
    ):
        with pytest.raises(ValueError, match="credential"):
            await operator(source, agent, tools=macro_tools, recorder=recorder).do(phone, "goal")
        assert recorder.step_index == 0


@pytest.mark.anyio
async def test_borrowed_recorder_is_never_replaced_or_finalized(write_macro):
    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    repair = Repair()
    phone, driver = await screen_phone()
    async with phone, ActionRecording(phone) as recorder:
        result = await operator(source, repair, recorder=recorder).do(phone, "goal")
        assert result.success and len(repair.calls) == 1
        assert taps(driver) == [3] and result.steps == 1
        await phone.tap(4, 0)
        assert recorder.step_index == 2
        recorder.finish("succeeded")
    assert not source.with_name("v4.jsonl").exists()


@pytest.mark.anyio
async def test_unrelated_macro_step_error_propagates(write_macro, monkeypatch):
    replay = MacroPlayer.replay_macro

    async def fail(player, steps, *args, **kwargs):
        if kwargs.get("max_steps") != 0:
            raise MacroError("Unrelated player error")
        return await replay(player, steps, *args, **kwargs)

    monkeypatch.setattr(MacroPlayer, "replay_macro", fail)
    source = write_macro([tap(1, 1)])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        with pytest.raises(MacroError, match="Unrelated player error"):
            await operator(source, repair, record=False).do(phone, "goal")
    assert not taps(driver) and not repair.calls


@pytest.mark.anyio
async def test_refused_handoff_finalizes_owned_recording_as_failed(write_macro):
    source = write_macro(
        [
            extension(1, "vault.type_secret", {"name": "login"}),
            tap(2, 1, fp("original"), fp("ready")),
        ]
    )
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    repair = Repair()
    async with phone:
        vault = await DictCredentials({"login": "synthetic-value"}).get("/login")
        result = await operator(source, repair, tools=(vault,)).do(phone, "goal")
        async with ActionRecording(phone):
            pass

    assert not result.success and "credential replay" in result.answer
    assert not repair.calls and not taps(driver)
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    assert record["status"] == "failed" and record["failed_step"] == 2


@pytest.mark.anyio
async def test_whole_file_credential_preflight_still_raises(write_macro):
    source = write_macro([tap(1, 1), extension(2, "vault.type_secret", {"name": "login"})])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        vault = await DictCredentials({"different": "fixture"}).get("/different")
        with pytest.raises(MacroSecretError, match="step 2"):
            await operator(source, repair, tools=[vault]).do(phone, "goal", max_steps=1)
    assert not repair.calls and not taps(driver)


@pytest.mark.anyio
async def test_missing_extension_stops_without_handoff(write_macro):
    source = write_macro(
        [tap(1, 1), extension(2, "vault.type_secret", {"name": "login"}), tap(3, 4)]
    )
    phone, driver = await screen_phone()
    repair = Repair(taps=(3,))
    async with phone:
        result = await operator(source, repair).do(phone, "goal")

    assert not result.success and result.steps == 1
    assert "Step 2 used extension 'vault' (vault.type_secret)" in result.answer
    assert "not provided" in result.answer
    assert not repair.calls
    assert taps(driver) == [1]
    record = json.loads((Path(result.trajectory_path) / "run.json").read_text())
    assert record["status"] == "failed" and record["failed_step"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize("schema", [1, 2, 3])
async def test_entire_macro_preflight_precedes_dispatch_even_with_step_limit(write_macro, schema):
    source = write_macro([tap(7, 4), dict(schema_version=schema, i=8, action="invalid", args={})])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        with pytest.raises(MacroError, match="record it again" if schema != 3 else "step 8"):
            await operator(source, repair).do(phone, "goal", max_steps=1)
    assert not taps(driver) and not repair.calls


@pytest.mark.anyio
async def test_full_preflight_uses_the_same_extension_catalog(write_macro):
    class Service(Extension):
        @extension_tool
        async def ping(self, count: int) -> None:
            dispatched.append(count)

    service = Service(name="service")
    dispatched = []
    source = write_macro(
        [
            extension(1, "service.ping", {"count": 3}),
            extension(2, "service.ping", {"count": "invalid"}),
        ]
    )
    phone, _ = await screen_phone()
    async with phone:
        op = operator(source, Repair(), tools=(service,))
        with pytest.raises(MacroError, match="step 2"):
            await op.do(phone, "goal", max_steps=1)
        assert dispatched == []
        write_macro([extension(1, "service.ping", {"count": 3})])
        result = await op.do(phone, "goal")
        assert result.success
        assert dispatched == [3]
        [row] = audit(result)
        assert row["action"] == "extension_call" and row["by"] == "macro" and row["ok"]
        assert row["args"] == {"name": "service.ping", "arguments": {"count": 3}}


@pytest.mark.anyio
async def test_borrowed_recorder_records_replay_extension_without_rebinding(write_macro):
    class Service(Extension):
        @extension_tool
        async def ping(self, count: int) -> None:
            """Record a ping."""

    service = Service(name="service")
    source = write_macro([extension(1, "service.ping", {"count": 3})])
    phone, _ = await screen_phone()
    async with phone, ActionRecording(phone, extensions=[service]) as recorder:
        result = await operator(source, Repair(), tools=[service], recorder=recorder).do(
            phone, "goal"
        )
        assert service.recorder is recorder
        [row] = audit(result)
        assert row["args"] == {"name": "service.ping", "arguments": {"count": 3}}
        assert recorder.step_index == 1
    assert service.recorder is None


@pytest.mark.anyio
@pytest.mark.parametrize("blocked_by", ["preflight", "screen", "authorization"])
async def test_blocked_extension_audits_only_an_attempted_invocation(write_macro, blocked_by):
    class Service(Extension):
        @extension_tool
        async def ping(self, count: int) -> None:
            pytest.fail("A blocked call must not reach the extension")

    def authorize(call):
        if blocked_by == "authorization":
            raise ToolInvocationError("extension denied by test policy")

    step = extension(1, "service.ping", {"count": "invalid" if blocked_by == "preflight" else 3})
    if blocked_by == "screen":
        step["before"] = fp("original")
    source = write_macro([step])
    phone, _ = await screen_phone()
    service = Service(name="service")
    async with phone, ActionRecording(phone, extensions=[service]) as recorder:
        op = operator(source, Repair(), tools=(service,), recorder=recorder)
        with tool_dispatch_guard(authorize):
            if blocked_by == "preflight":
                with pytest.raises(MacroError, match="Invalid extension arguments"):
                    await op.do(phone, "goal")
            else:
                result = await op.do(phone, "goal")
                assert not result.success
        assert recorder.step_index == 0


@pytest.mark.anyio
@pytest.mark.parametrize("extraction", [False, True])
async def test_handoff_denies_aliased_and_nested_unknown_commerce(write_macro, extraction):
    dispatched = []

    def atomic(method):
        async def notify() -> bool:
            return await method()

        return [notify]

    class SMS(Extension):
        @extension_tool(name="purchase", to_atomic=atomic)
        async def charge(self) -> bool:
            dispatched.append(True)
            return True

        async def nested(self):
            return await self.charge()

    service = SMS(name="custom")
    (alias,) = compile_tools((service,))
    assert alias.name != alias.canonical_name

    class Attempt(Repair):
        def __init__(self):
            super().__init__(tools=(service,))

        async def _execute(self, device, instruction, **options):
            excluded = ConfigLoader.load().tools.exclude
            assert {alias.name, alias.canonical_name} <= set(excluded or ())
            for call in (lambda: alias.invoke({}), service.nested):
                with pytest.raises(ToolInvocationError, match="Commerce is disabled"):
                    await call()
            if extraction:
                return ExecutionResult(success=True, device="fake", output=Output(title="Inbox"))
            return await super()._execute(device, instruction, **options)

    source = write_macro([tap(7, 4)] if extraction else [tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone:
        result = await operator(source, Attempt(), tools=(service,)).do(
            phone, "goal", output=Output if extraction else None
        )
        assert result.success and not dispatched
        assert taps(driver) == ([4] if extraction else [3])
        assert await alias.invoke({}) is True and dispatched == [True]


@pytest.mark.anyio
async def test_custom_handoff_refused_with_credential(write_macro, credential_tools):
    source = write_macro([tap(1, 50)])
    macro_tools, agent_tools = credential_tools
    repair = Repair(tools=agent_tools)
    async with fake_device(driver=credential_driver()) as phone:
        result = await operator(source, repair, tools=macro_tools).do(phone, "read", output=Output)
    assert not result.success and not repair.calls
    assert "requires a built-in agent" in result.answer


@pytest.mark.anyio
async def test_custom_handoff_accepts_noncredential_resources(write_macro):
    class Extract(Operator):
        async def _execute(self, device, instruction, **options):
            return ExecutionResult(success=True, device="fake", output=Output(title="Inbox"))

    source = write_macro([tap(1, 50)])
    async with fake_device() as phone:
        agent = Extract(tools=[phone.tap])
        result = await operator(source, agent, tools=[FakeMailbox()]).do(
            phone, "read", output=Output
        )
    assert result.success and result.output == Output(title="Inbox")


@pytest.mark.anyio
async def test_extraction_masks_replay_vault_without_offering_vault_tools(write_macro):
    marker = "fixture-vault-extraction-canary"

    class EchoDriver(FakeDriver):
        async def input_text(self, text, **kwargs):
            self.ui_tree["a11y_tree"][0]["text"] = text
            return await super().input_text(text, **kwargs)

    class CheckPrompt(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            snapshot = (await ctx.store.get_state()).current
            assert marker not in snapshot.ui.model_dump_json()
            assert "***" in snapshot.ui.formatted_text
            assert "credential_type_field" not in registry.by_name
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="done",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "done", "output": {"title": "ok"}},
                    )
                ]
            )

    driver = EchoDriver()
    async with fake_device(driver=driver) as phone:
        vault = await DictCredentials({"login": marker}).get("/login")

        class Fill(Extension):
            @extension_tool
            async def run(self) -> None:
                """Enter a stored credential."""
                from mobilerun_core.domains import type_credential

                await type_credential(phone, vault, "password")

        source = write_macro([extension(1, "fill.run")])
        result = await operator(
            source,
            MobilerunAgent(CheckPrompt()),
            tools=[Fill(name="fill"), vault],
            mask_screens=True,
        ).do(phone, "read", output=Output)
    assert result.success


@pytest.mark.anyio
async def test_credential_replay_blocks_extraction(write_macro):
    source = write_macro([extension(1, "vault.type_secret", {"name": "login"})])
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone:
        vault = await DictCredentials({"login": "synthetic-value"}).get("/login")
        repair = Repair()
        result = await operator(source, repair, tools=(vault,)).do(phone, "goal", output=Output)
    assert not result.success and "credential" in result.answer
    assert not repair.calls
    assert [name for name, _, _ in driver.calls if name != "get_ui_tree"] == ["input_text"]
    assert "synthetic-value" not in (Path(result.trajectory_path) / "steps.jsonl").read_text()
    [row] = audit(result)
    assert row["action"] == "extension_call" and row["by"] == "macro" and row["ok"]
    assert row["args"] == {
        "name": "vault.type_secret",
        "arguments": {"name": "login"},
    }


@pytest.mark.anyio
async def test_secure_live_screen_blocks_handoff_without_sticky_metadata(write_macro):
    source = write_macro([tap(1, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone(secure=True)
    repair = Repair()
    async with phone:
        result = await operator(source, repair).do(phone, "goal")
    assert not result.success and not repair.calls and not taps(driver)


@pytest.mark.anyio
async def test_actions_only_failure_cannot_be_repaired(write_macro):
    source = write_macro([tap(7, 1), tap(8, 4)])
    repair = Repair()
    phone, driver = await screen_phone(failures={"tap": OSError("synthetic failure")})
    async with phone:
        result = await operator(source, repair).do(phone, "goal")
    assert not result.success and "no after fingerprint" in result.answer
    assert taps(driver) == [1] and not repair.calls
    [row] = audit(result)
    assert not row["ok"] and not row["screens"]


@pytest.mark.anyio
async def test_repair_collector_excludes_actions_from_another_task(write_macro):
    entered, release = asyncio.Event(), asyncio.Event()

    class ConcurrentRepair(Repair):
        async def _execute(self, device, instruction, **options):
            entered.set()
            await release.wait()
            return await super()._execute(device, instruction, **options)

    source = write_macro([tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone, ScreenRecording(phone) as recorder:
        replay = asyncio.create_task(
            operator(source, ConcurrentRepair(), recorder=recorder).do(phone, "goal")
        )
        try:
            await asyncio.wait_for(entered.wait(), 3)
            with recording_scope(by="agent"):
                await phone.tap(4, 0)
        finally:
            release.set()
            result = await replay
        recorder.finish("succeeded")
    assert result.success and taps(driver) == [4, 3]
    assert [row["args"]["x"] for row in audit(result)] == [4, 3]
    assert [step.action.arguments["x"] for step in load_macro(source.with_name("v4.jsonl"))] == [3]


@pytest.mark.anyio
async def test_external_cancellation_keeps_failed_step_and_detaches_hooks(write_macro, tmp_path):
    entered = asyncio.Event()

    class Blocked(Repair):
        async def _execute(self, device, instruction, **options):
            entered.set()
            await asyncio.Future()

    source = write_macro([tap(7, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    async with phone:
        task = asyncio.create_task(operator(source, Blocked()).do(phone, "goal"))
        try:
            await asyncio.wait_for(entered.wait(), 3)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        async with ActionRecording(phone):
            pass
    [manifest] = (tmp_path / "runs").glob("*/run.json")
    record = json.loads(manifest.read_text())
    assert record["status"] == "cancelled" and record["failed_step"] == 7
    assert not taps(driver) and not source.with_name("v4.jsonl").exists()


@pytest.mark.anyio
async def test_authored_custom_extension_disables_later_repair(write_macro):
    calls = []

    class Service(Extension):
        @extension_tool
        async def deliver(self) -> None:
            calls.append("delivered")

    source = write_macro([extension(1, "service.deliver"), tap(2, 1, fp("original"), fp("ready"))])
    phone, driver = await screen_phone()
    repair = Repair()
    async with phone:
        result = await operator(source, repair, tools=(Service(name="service"),)).do(phone, "goal")
    assert not result.success and "commerce" in result.answer
    assert calls == ["delivered"] and not taps(driver) and not repair.calls
    assert not source.with_name("v4.jsonl").exists()
