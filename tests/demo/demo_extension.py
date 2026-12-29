"""Give the agent a local inventory tool. Running this uses model tokens."""

import asyncio

from mobilerun.core.extensions import Extension
from mobilerun.core.extensions import tool as extension_tool
from mobilerun.models.results import ExecutionResult
from mobilerun_core import LocalDevices
from pydantic import BaseModel

from mobilerun_agents import MobilerunAgent

# --- edit me ---
DEVICE_ID = "emulator-5554"
LABEL = "QA bench 3"
GOAL = "Read the inventory label with the bench tool and report it."


class Bench(Extension):
    default_name = "bench"

    @extension_tool
    async def inventory_label(self) -> str:
        """Read the inventory label for this bench."""
        return LABEL


async def main() -> None:
    async with await LocalDevices().get(DEVICE_ID, backend="local-android-adb") as device:
        bench = Bench()
        try:
            result: ExecutionResult[BaseModel] = await MobilerunAgent(
                tools=(bench,), native_names=()
            ).do(device, GOAL)
            print(result.success, result.answer)
        finally:
            await bench.close()


if __name__ == "__main__":
    asyncio.run(main())
