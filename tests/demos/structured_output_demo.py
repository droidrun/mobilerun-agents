"""Ask a local agent for output validated by a Pydantic model.

Run: python tests/demos/structured_output_demo.py
Needs: an attached local device and a configured local agent model.
Cost: model calls may incur charges. The device screen will change.
"""

import asyncio

from mobilerun_core import AsyncMobilerun
from pydantic import BaseModel, Field

from mobilerun_agents import LocalAgentOperator

# --- Change these ---
DEVICE_ID = "emulator-5554"
GOAL = "Open battery settings and report the battery percentage and charging status"
MAX_STEPS = 20
CONFIRM_CHARGES = False


# 1. Define the expected fields and validation constraints.
class Battery(BaseModel):
    level: int = Field(ge=0, le=100)
    charging: bool


async def main():
    # 2. Confirm charges and connect to an existing device.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to allow model charges.")
    async with AsyncMobilerun() as run:
        device = await run.devices.connect(DEVICE_ID, backend="local-android-adb")
        try:
            # 3. Request validated output and handle an unsuccessful run.
            result = await LocalAgentOperator().do(
                device, GOAL, output=Battery, max_steps=MAX_STEPS
            )
            if result.success and result.output is not None:
                print(f"Battery: {result.output.level}%; charging: {result.output.charging}")
            else:
                print(f"No validated result; success: {result.success}; steps: {result.steps}")
        finally:
            await device.aclose()


asyncio.run(main())
