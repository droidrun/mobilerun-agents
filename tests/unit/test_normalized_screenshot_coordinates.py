"""Screenshot-only agents map normalized model points once before native dispatch."""

import asyncio
from io import BytesIO

import pytest
from mobilerun.core.screen import ScreenOptions, ScreenProvider
from PIL import Image

from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.models.config import ToolsConfig
from mobilerun_agents.models.selection.image import ModelImage
from mobilerun_agents.models.selection.provider import Capabilities
from tests.unit.device_fixtures import FakeDriver, device_turn, execute_tool, fake_device


def screenshot_driver():
    output = BytesIO()
    Image.new("RGB", (1080, 2400)).save(output, format="PNG")
    return FakeDriver(supported={"tap", "swipe", "screenshot"}, screenshot_bytes=output.getvalue())


def test_normalized_model_endpoints_and_native_pixels():
    async def check():
        driver = screenshot_driver()
        async with fake_device(driver=driver) as device:
            opts = ScreenOptions(normalized=True)
            screen = StepScreen(ScreenProvider(device, options=opts))
            snapshot = await screen.observe()
            assert not snapshot.ui.elements
            image = ModelImage.from_screen(screen.current(snapshot), Capabilities())
            assert image.data is not None
            assert image.geometry.to_device(0, 0) == (0, 0)
            assert image.geometry.to_device(500, 500) == (540, 1200)
            assert image.geometry.to_device(1000, 1000) == (1079, 2399)
            assert image.geometry.to_device(1000, 999) == (1079, 2397)
            with pytest.raises(ValueError, match="outside"):
                image.geometry.to_device(1001, 500)

            registry = RunToolDispatcher.from_tools(
                device,
                (),
                ToolsConfig(),
                screen=screen,
                native_names={"tap", "swipe"},
            )
            turn = device_turn(device, snapshot, registry)
            x, y = image.geometry.to_device(500, 500)
            result = await execute_tool(turn, "tap", x=x, y=y)
            assert result.success and result.summary == "tap (540, 1200)"
            swipe = await execute_tool(turn, "swipe", x1=500, y1=800, x2=500, y2=200)
            assert swipe.success
            invalid = await execute_tool(turn, "tap", x=1080, y=200)
            assert not invalid.success and "1080x2400" in invalid.summary
            assert [(name, args) for name, args, _ in driver.calls if name in {"tap", "swipe"}] == [
                ("tap", (540, 1200)),
                ("swipe", (500, 800, 500, 200)),
            ]

    asyncio.run(check())
