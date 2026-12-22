"""Compare local selector and planner arrangements on one existing device.

Run: python tests/demos/setups_demo.py
Needs: a local device; OPENAI_API_KEY for LLM setups, TYPESAFE_API_KEY for Jev.
Cost: model calls may incur charges. The device screen will change.
"""

import asyncio

from llama_index.llms.openai import OpenAI
from mobilerun_core import AsyncMobilerun

from mobilerun_agents import (
    DecisionSelector,
    DelegatingSelector,
    LlamaIndexLLMSelector,
    LlamaIndexPlanner,
    LocalAgentOperator,
    PlanningOperator,
)
from mobilerun_agents.agent.action_selector.decision_model import TypeSafeDecisionModel

# --- Change these ---
DEVICE_ID = "emulator-5554"
MODEL = "gpt-4o-mini"
SETUP = "llm"  # "llm", "jev", "delegation", or "planning"
VISION = "on"  # "off", "on", or "only"
GOAL = "Open Settings and describe the first menu item"
MAX_STEPS = 20
CONFIRM_CHARGES = False


async def main():
    # 1. Confirm charges and build the requested setup.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to allow model charges.")
    jev = DecisionSelector(TypeSafeDecisionModel(), vision=VISION)
    if SETUP == "jev":
        operator = LocalAgentOperator(selector=jev)
    elif SETUP in {"llm", "delegation", "planning"}:
        llm = OpenAI(model=MODEL)
        llm_selector = LlamaIndexLLMSelector(llm, vision=VISION)
        if SETUP == "llm":
            operator = LocalAgentOperator(selector=llm_selector)
        elif SETUP == "delegation":
            operator = LocalAgentOperator(selector=DelegatingSelector(jev, llm_selector))
        else:
            operator = PlanningOperator(planner=LlamaIndexPlanner(llm), executor=jev)
    else:
        raise ValueError("SETUP must be llm, jev, delegation, or planning")

    # 2. Run the same instruction against the chosen arrangement.
    async with AsyncMobilerun() as run:
        device = await run.devices.connect(DEVICE_ID, backend="local-android-adb")
        try:
            result = await operator.do(device, GOAL, max_steps=MAX_STEPS)
            print(f"Setup: {SETUP}; success: {result.success}; steps: {result.steps}")
            print(f"Answer: {result.answer}")
        finally:
            await device.aclose()

    # 3. CLI profiles and named setups offer the same choices without Python:
    # mobilerun agent profiles list
    # mobilerun agent configure show
    # mobilerun agent run --local --setup YOUR_SETUP "Open Settings"


asyncio.run(main())
