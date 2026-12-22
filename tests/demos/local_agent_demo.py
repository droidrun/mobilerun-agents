"""Run and verify a local agent on an existing device.

Run: python tests/demos/local_agent_demo.py
Needs: an attached local device and OPENAI_API_KEY.
Cost: model calls may incur charges. The device screen will change.
"""

import asyncio

from llama_index.llms.openai import OpenAI
from mobilerun_core import AsyncMobilerun

from mobilerun_agents import LlamaIndexLLMSelector, LocalAgentOperator
from mobilerun_agents.errors import ExpectationFailed, ExpectationInconclusive

# --- Change these ---
DEVICE_ID = "emulator-5554"
MODEL = "gpt-4o-mini"
VISION = "on"  # "off" = tree, "on" = tree + screenshot, "only" = screenshot
GOAL = "Open Settings"
CONDITION = "The Settings app is open"
MAX_STEPS = 20
CONFIRM_CHARGES = False


async def main():
    # 1. Confirm model charges before connecting to your existing local device.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to allow model charges.")
    async with AsyncMobilerun() as run:
        device = await run.devices.connect(DEVICE_ID, backend="local-android-adb")
        try:
            # 2. Choose the vision mode and perform the instruction.
            selector = LlamaIndexLLMSelector(OpenAI(model=MODEL), vision=VISION)
            operator = LocalAgentOperator(selector=selector)
            result = await operator.do(device, GOAL, max_steps=MAX_STEPS)
            print(f"Success: {result.success}; steps: {result.steps}; answer: {result.answer}")

            # 3. Check a condition; a failed check differs from an inconclusive one.
            try:
                check = await operator.expect(device, CONDITION, max_steps=MAX_STEPS)
                print(f"Check passed: {check.passed}; reason: {check.reason}")
            except ExpectationFailed:
                print("The condition was not met.")
            except ExpectationInconclusive:
                print("The agent could not determine whether the condition was met.")
        finally:
            # 4. Close our connection, not the existing device.
            await device.aclose()


asyncio.run(main())
