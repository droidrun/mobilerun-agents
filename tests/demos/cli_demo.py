"""Inspect the agent CLI without submitting or modifying tasks.

Run: python tests/demos/cli_demo.py
Needs: the mobilerun CLI; cloud login for task list/status.
Cost: no task or model charges. Only read-only commands are run.
"""

import subprocess

# --- Change these ---
TASK_ID = "your-existing-task-id"
INCLUDE_CLOUD = False

# 1. Inspect commands, local profiles, provider sources, setups and plugins.
# Provider list reports the credential source, not its value.
for command in (
    ["mobilerun", "agent", "--help"],
    ["mobilerun", "agent", "providers", "list"],
    ["mobilerun", "agent", "profiles", "list"],
    ["mobilerun", "agent", "configure", "show"],
    ["mobilerun", "agent", "plugins", "--check"],
):
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL)

# 2. Optionally inspect existing hosted task history; never submit or stop a task.
# Task descriptions and results may contain secrets, so do not print their output.
if INCLUDE_CLOUD:
    for command in (
        ["mobilerun", "agent", "list"],
        ["mobilerun", "agent", "status", TASK_ID],
    ):
        print("\n$", " ".join(command), flush=True)
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, capture_output=True)
        print("Command succeeded; task details withheld.")
