"""Run hosted agents on an existing cloud phone.

Run: python tests/demos/cloud_agent_demo.py
Needs: Mobilerun login and an existing cloud phone ID.
Cost: three hosted tasks incur charges; set CONFIRM_CHARGES after reviewing costs.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun_agents import CloudAgentOperator, CloudTasks
from mobilerun_agents.errors import ExpectationFailed, ExpectationInconclusive

# --- Change these ---
DEVICE_ID = "your-cloud-device-id"
CONFIRM_CHARGES = False


async def main():
    # 1. Approve charges before submitting any hosted task.
    if not CONFIRM_CHARGES:
        raise SystemExit("Set CONFIRM_CHARGES = True to run paid hosted tasks.")

    async with AsyncMobilerun() as run:
        operator = CloudAgentOperator(run)
        tasks = CloudTasks(run)

        # 2. Submit without waiting. Stop only this task if it is still running.
        task_id = await operator.submit(DEVICE_ID, "Open the Settings app")
        print(f"Submitted task: {task_id}")
        record = None
        try:
            record = await tasks.get(task_id)
            print(f"Status: {record.status}; terminal: {record.terminal}")
        finally:
            if record is None or not record.terminal:
                stopped = await tasks.stop(task_id)
                print(f"Stop confirmed: {stopped.cancelled}")

        # 3. Submit another task and wait for its result.
        result = await operator.do(DEVICE_ID, "Open the Settings app", max_steps=10)
        print(f"Completed: {result.success}; steps: {result.steps}; task: {result.task_id}")

        # 4. A separate hosted task verifies a condition, like agent run.
        try:
            verdict = await operator.expect(DEVICE_ID, "The Settings app is open")
            print(f"Expectation passed: {verdict.passed}")
        except ExpectationFailed:
            print("Expectation failed.")
        except ExpectationInconclusive:
            print("Expectation was inconclusive.")


asyncio.run(main())
