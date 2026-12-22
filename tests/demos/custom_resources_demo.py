"""Give a local agent a custom resource tool family.

Run: python tests/demos/custom_resources_demo.py
Needs: a local UTF-8 inventory file, a connected device and local agent setup.
Cost: local model tokens may cost money.
"""

import asyncio
from pathlib import Path

from mobilerun_core import AsyncMobilerun, Resource

from mobilerun_agents import LocalAgentOperator, ToolRegistry
from mobilerun_agents.agent.tools.resources import ResourceTools

# --- Change these ---
DEVICE_ID = "your-device-id"
INVENTORY_FILE = "inventory.txt"
CONFIRM_CHARGES = False


# 1. A real resource reads the caller's file; it does not own or delete it.
class Inventory(Resource):
    def __init__(self, path):
        super().__init__()
        self.path = Path(path)

    @property
    def id(self):
        return str(self.path)

    async def read_inventory(self) -> str:
        """Read the inventory file."""
        return await asyncio.to_thread(self.path.read_text, encoding="utf-8")


# 2. Register the interface and its default tool prefix.
class InventoryTools(ResourceTools[Inventory]):
    family = "inventory"


async def main():
    # 3. Grant just the read operation.
    inventory = Inventory(INVENTORY_FILE)
    try:
        registry = ToolRegistry.default().with_tools(Inventory, InventoryTools)
        operator = LocalAgentOperator(resources=[inventory.read_inventory], registry=registry)
        if not CONFIRM_CHARGES:
            print("Set CONFIRM_CHARGES = True to run the paid model step.")
            return

        # 4. The operator borrows the resource and the device.
        async with AsyncMobilerun() as run:
            device = await run.devices.connect(DEVICE_ID)
            try:
                result = await operator.do(device, "Open the app and compare it with the inventory")
                print(f"Completed: {result.success}; steps: {result.steps}")
            finally:
                await device.aclose()
    finally:
        await inventory.aclose()


if __name__ == "__main__":
    asyncio.run(main())
