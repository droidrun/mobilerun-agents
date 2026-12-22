"""Inspect hosted task history and stop a task created by this script.

Run: python tests/demos/cloud_tasks_demo.py
Needs: Mobilerun login, an existing task ID and cloud phone ID.
Cost: history reads are free; submitting the optional task incurs charges.
"""

import asyncio

from mobilerun_core import AsyncMobilerun

from mobilerun_agents import CloudTasks

# --- Change these ---
TASK_ID = "your-existing-task-id"
DEVICE_ID = "your-cloud-device-id"
CONFIRM_CHARGES = False


async def main():
    async with AsyncMobilerun() as run:
        tasks = CloudTasks(run)

        # 1. List recent tasks without printing instructions or output.
        async for task in tasks.list(limit=10):
            print(f"{task.id}: {task.status}")

        # 2. Inspect a task supplied by ID; the caller retains ownership.
        task = await tasks.get(TASK_ID)
        print(f"Status: {task.status}; terminal: {task.terminal}; steps: {task.steps}")
        trajectory = await tasks.trajectory(TASK_ID)
        print(f"Trajectory events: {len(trajectory.trajectory)}")
        # Trajectories and screenshot URLs may contain private data: do not print them.

        # 3. Optionally submit a paid task, then stop only the task created here.
        if CONFIRM_CHARGES:
            task_id = await tasks.submit(DEVICE_ID, "Open Settings")
            task = None
            try:
                task = await tasks.get(task_id)
                print(f"New task: {task_id}; status: {task.status}")
            finally:
                if task is None or not task.terminal:
                    stopped = await tasks.stop(task_id)
                    print(f"Stop confirmed: {stopped.cancelled}")
        else:
            print("Skipped paid task. Set CONFIRM_CHARGES = True to submit one.")


asyncio.run(main())
