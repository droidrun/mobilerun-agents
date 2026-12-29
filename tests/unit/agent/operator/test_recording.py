import asyncio
import json
from types import SimpleNamespace

import pytest
from mobilerun.core.operator.recording import recording_session
from mobilerun.core.runs import ActionRecording, ScreenRecording, recording_scope
from mobilerun.errors.operators import ExtensionBindError
from mobilerun.errors.tools import ToolArgumentsError
from mobilerun.models.results import ExecutionResult
from mobilerun_core import ActionHooksAlreadyInstalledError
from mobilerun_core.domains import DictCredentials
from workflows import Workflow, step
from workflows.events import StartEvent, StopEvent

from mobilerun_agents.agent.operators.consumers import execute_workflow
from mobilerun_agents.agent.operators.recording import RecordingOperator
from mobilerun_agents.agent.workflows.resources import SessionResource
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import MobileConfig
from tests.unit.device_fixtures import FakeDriver, fake_device


@pytest.mark.anyio
async def test_workflow_masks_credentials_and_password_fields(monkeypatch):
    from mobilerun_agents.agent.memory.memory import RunMemory
    from mobilerun_agents.agent.operators import consumers

    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "secret-value"
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "EditText",
            "isEditable": True,
            "isPassword": True,
            "text": "private-password",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    phone = fake_device(driver=driver)
    vault = await DictCredentials({"login": "secret-value"}).get("/login")
    config = MobileConfig()

    async def consume(config, workflow, folder, goal, output, max_steps, session, timeout, **_):
        snapshot = await session.observe()
        text = snapshot.ui.formatted_text
        assert "secret-value" not in text
        assert "private-password" not in text
        assert text.count("***") >= 2
        return ExecutionResult(success=True, device="fake")

    monkeypatch.setattr(consumers, "_consume", consume)
    await execute_workflow(
        lambda **kwargs: None,
        config,
        phone,
        "test",
        (),
        None,
        1,
        None,
        lambda: RunMemory.for_executor(config, "android"),
        record=False,
        resources=[vault],
        mask_screens=True,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "mask_screens,mask_recordings", [(False, False), (True, False), (False, True), (True, True)]
)
async def test_full_evidence_has_independent_masking(
    monkeypatch, tmp_path, mask_screens, mask_recordings
):
    from io import BytesIO

    from PIL import Image

    from mobilerun_agents.agent.memory.memory import RunMemory
    from mobilerun_agents.agent.operators import consumers

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")
    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0]["text"] = "secret-value"
    driver.ui_tree["a11y_tree"].append(
        {
            "className": "EditText",
            "isEditable": True,
            "isPassword": True,
            "text": "private-password",
            "boundsInScreen": {"left": 40, "top": 20, "right": 70, "bottom": 40},
        }
    )
    phone = fake_device(driver=driver)
    vault = await DictCredentials({"login": "secret-value"}).get("/login")
    config = MobileConfig()

    async def consume(config, workflow, folder, goal, output, max_steps, session, timeout, **_):
        step = await session.observe()
        step, live = await session.screen.with_image(step)
        assert live is not None and live.screenshot is not None
        for value in ("secret-value", "private-password"):
            assert (value in step.ui.formatted_text) is not mask_screens
        with Image.open(BytesIO(live.render_screenshot(normalized=True))) as pixels:
            expected = (0, 0, 0) if mask_screens else (255, 255, 255)
            pixels = pixels.convert("RGB")
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected
        await phone.tap(50, 50)
        return ExecutionResult(success=False, device="fake")

    monkeypatch.setattr(consumers, "_consume", consume)
    await execute_workflow(
        lambda **kwargs: None,
        config,
        phone,
        "test",
        (),
        None,
        1,
        None,
        lambda: RunMemory.for_executor(config, "android"),
        record=True,
        full_evidence=True,
        resources=[vault],
        **({"mask_screens": True} if mask_screens else {}),
        **({"mask_recordings": True} if mask_recordings else {}),
    )
    screens = list(tmp_path.glob("*/screens/1.*.json"))
    assert len(screens) == 2
    for screen in screens:
        for value in ("secret-value", "private-password"):
            assert (value in screen.read_text()) is not mask_recordings
        with Image.open(screen.with_suffix(".png")) as pixels:
            expected = (0, 0, 0) if mask_recordings else (255, 255, 255)
            assert pixels.getpixel((15, 25)) == pixels.getpixel((45, 25)) == expected


@pytest.mark.anyio
async def test_environment_enables_recording_with_configured_masking(monkeypatch, tmp_path):
    from io import BytesIO

    from PIL import Image

    from mobilerun_agents import MobilerunAgent, Selection
    from mobilerun_agents.agent.action_selector import ActionSelector
    from mobilerun_agents.agent.models.selection import SelectedCall

    path = ConfigLoader.get_user_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("recording: {enabled: false, mask_recordings: true}\n")
    runs = tmp_path / "runs"
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(runs))
    monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", "true")
    monkeypatch.setenv("MOBILERUN_RUN_SETTLE_SECONDS", "0")

    image = BytesIO()
    Image.new("RGB", (100, 200), "white").save(image, format="PNG")
    driver = FakeDriver(screenshot_bytes=image.getvalue())
    driver.ui_tree["a11y_tree"][0]["text"] = "fixture-secret"
    credential = await DictCredentials({"login": "fixture-secret"}).get("/login")
    calls = iter(
        [
            SelectedCall(tool_id="tap", tool_name="tap", tool_kwargs={"x": 50, "y": 50}),
            SelectedCall(
                tool_id="done",
                tool_name="complete",
                tool_kwargs={"success": True, "message": "done"},
            ),
        ]
    )

    class Selector(ActionSelector):
        async def select(self, ctx, device, memory, registry):
            return Selection(calls=[next(calls)])

    agent = MobilerunAgent(Selector(), tools=[credential], full_evidence=True)
    result = await agent.do(fake_device(driver=driver), "Record a tap")

    assert result.success
    screens = list(runs.glob("*/screens/1.*.json"))
    assert len(screens) == 2
    assert all(
        b"fixture-secret" not in artifact.read_bytes()
        for artifact in runs.rglob("*")
        if artifact.is_file()
    )
    for screen in screens:
        with Image.open(screen.with_suffix(".png")) as pixels:
            assert pixels.convert("RGB").getpixel((15, 25)) == (0, 0, 0)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_borrowed_unmasked_screen_recorder_still_masks_agent_evidence(monkeypatch, tmp_path):
    from mobilerun_agents.agent.memory.memory import RunMemory
    from mobilerun_agents.agent.operators import consumers

    phone = fake_device()
    config = MobileConfig()
    seen = []

    async def consume(*args, **kwargs):
        seen.append(kwargs["mask_recordings"])
        return ExecutionResult(success=False, device="fake")

    monkeypatch.setattr(consumers, "_consume", consume)
    async with ScreenRecording(phone, runs_dir=tmp_path, mask=False) as recorder:
        await execute_workflow(
            lambda **kwargs: None,
            config,
            phone,
            "test",
            (),
            None,
            1,
            None,
            lambda: RunMemory.for_executor(config, "android"),
            recorder=recorder,
            mask_recordings=True,
        )
    assert seen == [True]


@pytest.mark.anyio
async def test_borrowed_unmasked_recorder_omits_agent_thought(tmp_path):
    from mobilerun_agents import MobilerunAgent, Selection
    from mobilerun_agents.agent.action_selector import ActionSelector
    from mobilerun_agents.agent.models.selection import SelectedCall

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
                        },
                    )
                ],
            )

    phone = fake_device()
    async with ScreenRecording(phone, runs_dir=tmp_path, mask=False) as recorder:
        result = await MobilerunAgent(Selector(), recorder=recorder, mask_recordings=True).do(
            phone, "goal"
        )
        assert result.success
        evidence = recorder.run_dir / "agent.json"
        assert not evidence.exists() or marker not in evidence.read_text()


@pytest.mark.anyio
async def test_direct_vault_unknown_field_is_a_tool_arguments_error():
    phone = fake_device()
    from mobilerun.core.operator import Operator

    vault = await DictCredentials({"login": "fixture"}).get("/login")
    owner = Operator(tools=[vault])
    owner.preflight(phone)
    with pytest.raises(ToolArgumentsError):
        await owner.tools()[0].invoke({"id": vault.id, "field": "missing"})


@pytest.mark.anyio
async def test_recording_operator_rejects_vault_bound_to_another_device():
    driver = FakeDriver()
    async with fake_device(driver=driver) as phone_a, fake_device() as phone_b:
        vault = await DictCredentials({"login": "synthetic-value"}).get("/login")
        executions = []

        class VaultOperator(RecordingOperator):
            async def _execute(self, device, instruction, **kwargs):
                executions.append(device)
                pytest.fail("Unexpected dispatch")
                return ExecutionResult(success=True, device=device.device_id)

        operator = VaultOperator(tools=[vault])
        operator.preflight(phone_a)
        with pytest.raises(ExtensionBindError, match="bound to a different device"):
            await operator.do(phone_b, "Enter a saved credential")

        assert executions == []
        assert [verb for verb, _, _ in driver.calls] == []


@pytest.mark.parametrize(
    ("explicit", "env", "yaml", "expected"),
    [
        (True, "false", False, True),
        (False, "true", True, False),
        (None, "true", False, True),
        (None, "false", True, False),
        (None, None, True, True),
        (None, None, False, False),
    ],
)
@pytest.mark.anyio
async def test_recording_precedence(monkeypatch, tmp_path, explicit, env, yaml, expected):
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    if env is not None:
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", env)
    phone = fake_device()
    path = tmp_path / "agents.yaml"
    path.write_text(f"recording:\n  enabled: {str(yaml).lower()}\n")
    config = ConfigLoader.load(str(path))
    async with recording_session(phone, explicit, config) as (recorder, owned):
        assert owned is expected
        if expected:
            assert recorder.device is phone
        else:
            assert recorder is None


@pytest.mark.parametrize("stored", [True, False])
def test_saving_or_updating_config_does_not_persist_env_override(monkeypatch, tmp_path, stored):
    path = tmp_path / "agents.yaml"
    path.write_text(f"recording:\n  enabled: {str(stored).lower()}\n  mask_recordings: true\n")
    monkeypatch.setattr(ConfigLoader, "get_user_config_path", lambda: path)
    monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", str(not stored).lower())
    config = ConfigLoader.load()
    assert config.recording.enabled is not stored
    ConfigLoader.save(config)
    ConfigLoader.update(lambda value: setattr(value.agent, "max_steps", 9))
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED")
    reloaded = ConfigLoader.load()
    assert reloaded.recording.enabled is stored and reloaded.agent.max_steps == 9
    assert reloaded.recording.mask_recordings is True


@pytest.mark.anyio
async def test_explicit_borrowing_preserves_hooks_and_respects_parent_scope(tmp_path):
    phone = fake_device()
    recorder = ActionRecording(phone, runs_dir=tmp_path)
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recorder:
        with pytest.raises(ActionHooksAlreadyInstalledError):
            async with recording_session(phone, True, config):
                pytest.fail("An unannounced recorder must not be replaced")
        async with recording_session(phone, True, config, recorder=recorder) as session:
            assert session == (recorder, False)
            with recorder.collect_steps() as ids:
                await phone.tap(10, 20)
        assert ids == [1]
        with recording_scope(enabled=False):
            async with recording_session(phone, True, config, recorder=recorder) as session:
                assert session == (None, False)
                await phone.tap(10, 20)
        await phone.tap(10, 20)
        assert recorder.step_index == 2


@pytest.mark.anyio
async def test_borrowed_recorder_requires_operator_vault_extension(tmp_path):
    phone = fake_device()
    vault = await DictCredentials({"login": "synthetic-value"}).get("/login")
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with ScreenRecording(phone, runs_dir=tmp_path) as recorder:
        with pytest.raises(ValueError, match="credential"):
            async with recording_session(phone, True, config, recorder=recorder, resources=[vault]):
                pytest.fail("Borrowed a recorder without the vault")
        assert recorder.step_index == 0


@pytest.mark.anyio
async def test_wrong_handle_rejects_borrowed_recorder(tmp_path):
    phone = fake_device()
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with ActionRecording(fake_device(), runs_dir=tmp_path) as recorder:
        with pytest.raises(ValueError, match="same device"):
            async with recording_session(phone, True, config, recorder=recorder):
                pytest.fail("Borrowed a recorder from another phone")


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_auto_recorder_records_action_without_observing_device(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    driver = FakeDriver()
    phone = fake_device(driver=driver)
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recording_session(phone, None, config) as (recorder, owned):
        assert recorder is not None and recorder.device is phone and owned
        await phone.type("fixture")
        recorder.finish("succeeded")
    assert [name for name, _, _ in driver.calls] == ["input_text"]
    folder = recorder.run_dir
    assert folder is not None
    assert {path.name for path in folder.iterdir()} == {"run.json", "steps.jsonl"}
    step = json.loads((folder / "steps.jsonl").read_text())
    assert step["action"] == "type"
    assert step["args"]["text"] == "fixture"
    assert step["ok"] is True
    assert step["started_at"] <= step["finished_at"]
    assert not any(step.get(key) for key in ("before", "after", "screens"))


@pytest.mark.anyio
async def test_full_evidence_records_screen(monkeypatch, tmp_path):
    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    phone = fake_device()
    config = SimpleNamespace(recording=SimpleNamespace(enabled=True))
    async with recording_session(phone, True, config, full_evidence=True) as session:
        recorder, _ = session
        assert isinstance(recorder, ScreenRecording)
        await phone.tap(10, 20)
    row = json.loads((recorder.run_dir / "steps.jsonl").read_text())
    assert (recorder.run_dir / row["screens"]["after"]["png"]).is_file()


@pytest.mark.anyio
@pytest.mark.parametrize("end", ["cancelled", "failed", "borrowed"])
async def test_workflow_interruption_preserves_rows_and_respects_recorder_ownership(
    end, monkeypatch, tmp_path
):
    from mobilerun_agents.agent.memory.memory import RunMemory

    monkeypatch.setenv("MOBILERUN_RUNS_DIR", str(tmp_path))
    phone = fake_device()
    config = MobileConfig()
    config.tracing.enabled = False
    started = asyncio.Event()

    class BlockingWorkflow(Workflow):
        @step
        async def start(self, ev: StartEvent, session: SessionResource) -> StopEvent:
            assert session.facts.device_id == phone.info().id
            await phone.tap(10, 20)
            started.set()
            await asyncio.Future()
            return StopEvent()

    async def run(recorder=None):
        await execute_workflow(
            BlockingWorkflow,
            config,
            phone,
            "test",
            (),
            None,
            1,
            0.2 if end == "failed" else None,
            lambda: RunMemory.for_executor(config, "android"),
            recorder=recorder,
        )

    async def cancel(recorder=None):
        task = asyncio.create_task(run(recorder))
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    if end == "borrowed":
        async with ActionRecording(phone, runs_dir=tmp_path) as recorder:
            await cancel(recorder)
            await phone.tap(11, 21)
            assert recorder.step_index == 2
            recorder.finish("succeeded")
        expected = "succeeded"
    elif end == "cancelled":
        await cancel()
        expected = "cancelled"
    else:
        with pytest.raises(TimeoutError, match="Workflow timed out"):
            await run()
        expected = "failed"
    [manifest] = tmp_path.glob("*/run.json")
    assert json.loads(manifest.read_text())["status"] == expected
    rows = (manifest.parent / "steps.jsonl").read_text().splitlines()
    assert [json.loads(row)["i"] for row in rows] == ([1, 2] if end == "borrowed" else [1])


@pytest.mark.parametrize("initial_env", [None, "true", "false"])
def test_loader_does_not_reapply_env_to_context_override(monkeypatch, tmp_path, initial_env):
    path = tmp_path / "agents.yaml"
    path.write_text("recording:\n  enabled: true\n")
    monkeypatch.delenv("MOBILERUN_AGENT_RECORDING_ENABLED", raising=False)
    if initial_env is not None:
        monkeypatch.setenv("MOBILERUN_AGENT_RECORDING_ENABLED", initial_env)
    resolved = ConfigLoader.load(str(path))
    monkeypatch.setenv(
        "MOBILERUN_AGENT_RECORDING_ENABLED", str(not resolved.recording.enabled).lower()
    )
    with ConfigLoader.override(resolved):
        assert ConfigLoader.load() is resolved
        assert ConfigLoader.load(str(path)).recording.enabled is not resolved.recording.enabled


@pytest.mark.anyio
@pytest.mark.parametrize("bound", [False, True])
async def test_borrowed_screen_requires_only_masking_resources(tmp_path, bound):
    from mobilerun_core.testing import FakeMailbox

    from mobilerun_agents import MobilerunAgent, Selection
    from mobilerun_agents.agent.models.selection import SelectedCall

    mailbox = FakeMailbox()
    credential = await DictCredentials({"login": "fixture-marker"}).get("/login")
    driver = FakeDriver()
    driver.ui_tree["a11y_tree"][0]["text"] = "fixture-marker"

    class Finish:
        async def select(self, ctx, facts, memory, registry):
            state = await ctx.store.get_state()
            assert "fixture-marker" not in state.current.ui.formatted_text
            assert "***" in state.current.ui.formatted_text
            assert "mailbox_wait_for_otp" in registry.by_name
            assert ("mailbox_messages" in registry.by_name) is not bound
            assert "tap" in registry.by_name
            return Selection(
                calls=[
                    SelectedCall(
                        tool_id="finish",
                        tool_name="complete",
                        tool_kwargs={"success": True, "message": "ok"},
                    )
                ]
            )

    operator = MobilerunAgent(
        Finish(),
        tools=[credential, mailbox.wait_for_otp if bound else mailbox],
        mask_screens=True,
    )
    async with fake_device(driver=driver) as phone:
        async with ScreenRecording(
            phone,
            runs_dir=tmp_path,
            resources=[credential],
            extensions=operator.extensions,
            mask=True,
        ) as recorder:
            assert (await operator.do(phone, "finish", recorder=recorder)).success
            assert recorder.resources == (credential,)
        async with ScreenRecording(
            phone, runs_dir=tmp_path, resources=[mailbox], extensions=operator.extensions, mask=True
        ) as uncovered:
            with pytest.raises(ValueError, match="credential resources"):
                await operator.do(phone, "finish", recorder=uncovered)
            assert uncovered.step_index == 0
