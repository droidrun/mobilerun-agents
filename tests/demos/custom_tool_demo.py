"""Give a local agent a tool that saves a note in its workflow context.

Run: python tests/demos/custom_tool_demo.py
Needs: an attached local device and a configured local agent model.
Cost: model calls may incur charges. The device screen will change.
"""

import asyncio

from mobilerun_core import AsyncMobilerun
from workflows import Context

from mobilerun_agents import AgentState, LocalAgentOperator, tool

# --- Change these ---
DEVICE_ID = "emulator-5554"
GOAL = "Open Settings and save a short note describing the first menu item"
MAX_STEPS = 20
CONFIRM_CHARGES = False


# 1. Context is injected by the workflow; only text is exposed to the model.
@tool
async def note(ctx: Context[AgentState], text: str) -> str:
    """Remember an observation for the rest of this agent run."""
    async with ctx.store.edit_state() as state:
        state.notes.append(text)
    return "Note saved."


async def main():
    # 2. Confirm model charges, then connect to an existing local device.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to allow model charges.")
    async with AsyncMobilerun() as run:
        device = await run.devices.connect(DEVICE_ID, backend="local-android-adb")
        try:
            # 3. Register the tool for this run and give the agent its goal.
            operator = LocalAgentOperator(tools=(note,))
            result = await operator.do(device, GOAL, max_steps=MAX_STEPS)
            print(f"Success: {result.success}; steps: {result.steps}")
        finally:
            # 4. Close the connection; the existing device remains yours.
            await device.aclose()


asyncio.run(main())
