# Mobilerun Agents

**Purpose:** Run model-guided instructions on a Mobilerun device.

**What belongs here / what doesn't:** Agent composition and configuration live here. Core owns devices.

**Contents:**

- `__init__.py` — public operator, workflow, selector and tool imports.
- [agent/](agent/README.md) — select and execute actions for a goal.
- [`cli/`](cli/README.md) — agent and operator command groups.
- [`agent/operators/`](agent/operators/README.md) — local and hosted execution, task history and control.
- [`clients/`](clients/README.md) — outbound HTTP clients.
- [`config/`](config/README.md) — environment settings and protocol constants.
- [`models/`](models/README.md) — shared contracts, records and typed YAML configuration.
- [`storage/`](storage/README.md) — YAML config file persistence.
- `utils/` — shared functions by topic, including [config](utils/config/README.md), [prompts](utils/prompts/README.md), [tools](utils/tools/README.md), and [screens](utils/screen/README.md).
- `errors/`, `assets/` — exceptions, prompts and app cards.

**Examples:** `from mobilerun_agents import LocalAgentOperator`; pass `LocalAgentOperator()` to your device code. See the [quickstart](../../README.md).

**Depends on / used by:** Built on Mobilerun and Mobilerun Core; used by Python callers and the agent CLI.
