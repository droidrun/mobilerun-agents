# cli/

**Purpose:** Register agent commands in the shared Mobilerun CLI.

**What belongs here / what doesn't:** Agent command adapters belong here; device operations and shared CLI rendering belong in base Mobilerun.

**Contents:**

- `__init__.py` — Package marker.
- [`agent/`](agent/README.md) — Hosted runs and task history, local runs and setup, and plugin checks.

**Examples:**

```sh
mobilerun agent profiles add local --provider ollama --model llama3.2:3b
mobilerun agent run "Open Settings" emulator-5554 --local --steps 10
mobilerun agent run "Open Settings" --device PHONE_ID --yes  # cloud task credits
mobilerun agent status TASK_ID
```

Agent runs may incur LLM charges. Cloud tasks and devices cost money.

**Depends on / used by:** Uses agent workflows through the runner and base CLI primitives. The shared CLI registers these commands.
