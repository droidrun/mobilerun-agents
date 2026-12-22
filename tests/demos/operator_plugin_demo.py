"""Build an operator plugin that delegates to the local agent.

Run: python tests/demos/operator_plugin_demo.py
Needs: a connected device and configured local agent model.
Cost: local model tokens may cost money.
"""

import asyncio

from mobilerun_core import AsyncMobilerun, Operator

from mobilerun_agents import LocalAgentOperator

# --- Change these ---
DEVICE_ID = "your-device-id"
CONFIRM_CHARGES = False

# 1. The entry-point module must declare the supported plugin API version.
PLUGIN_API_VERSION = 1


class InventoryOperator(Operator):
    """An installable operator that accepts the standard plugin inputs."""

    def __init__(self, *, resources=(), registry=None):
        self.agent = LocalAgentOperator(resources=resources, registry=registry)

    async def do(self, device, instruction, **options):
        return await self.agent.do(device, instruction, **options)

    async def expect(self, device, condition, **options):
        return await self.agent.expect(device, condition, **options)


# 2. Package this class in an importable module and register it in pyproject.toml:
# [project.entry-points."mobilerun.operators"]
# inventory = "your_package.operator:InventoryOperator"
# After installing, `mobilerun agent plugins --check` validates it and
# `mobilerun agent run --local --operator inventory "Open inventory"` runs it.


async def main():
    # 3. You can also construct the same plugin directly from Python.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to run the paid model step.")
    async with AsyncMobilerun() as run:
        device = await run.devices.connect(DEVICE_ID)
        try:
            operator = InventoryOperator(resources=(), registry=None)
            result = await operator.do(device, "Open the inventory app")
            print(f"Completed: {result.success}; steps: {result.steps}")
        finally:
            await device.aclose()


if __name__ == "__main__":
    asyncio.run(main())
