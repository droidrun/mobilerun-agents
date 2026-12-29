# cli/

**Purpose:** Register agent commands in the shared Mobilerun CLI.

**What belongs here / what doesn't:** Agent command adapters belong here; device operations and shared CLI rendering belong in base Mobilerun.

**Contents:**

- `__init__.py` — Package marker.
- [`agent/`](agent/README.md) — Provider credentials, model profiles, named setups, and the adapter for the Framework run command.

**Examples:**

With Ollama serving `llama3.2:3b`, a local Android emulator at `emulator-5554`, and a recorded macro named `my-macro`:

```sh
mobilerun agent profiles add local --provider ollama --model llama3.2:3b
mobilerun agent configure local --selector local
mobilerun agent run "Open Settings" emulator-5554 --setup local --steps 10
mobilerun macro list
mobilerun macro replay --on-mismatch agent my-macro emulator-5554
```

Agent runs may incur LLM charges. Cloud tasks and devices cost money.

**Depends on / used by:** The Framework provides run and replay. The add-on registers setup commands, agent run options, and a [macro handoff](../macro_agent/README.md).
