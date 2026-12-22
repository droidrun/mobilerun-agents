# Agent models

**Purpose:** Give shared records and contracts a single home.

**What belongs here / what doesn't:** Value types, wire shapes and shared events live here. Workflow steps, execution, clients and storage live elsewhere.

**Contents:**

- [`agent/`](agent/README.md) — selector and planner contracts.
- [`auth/`](auth/README.md) — credentials and saved records.
- [`cloud/`](cloud/README.md) — hosted task options and vault references.
- [`config/`](config/README.md) — typed YAML configuration.
- [`memory/`](memory/README.md) — memory extension contracts and options.
- [`operators/`](operators/README.md) — operator construction contracts.
- [`selection/`](selection/README.md) — model capabilities, decisions and parsed calls.
- [`tools/`](tools/README.md) — tool schemas, bindings and results.
- [`workflows/`](workflows/README.md) — step evidence, state and run resources.
- `events.py` — live workflow events shared with selectors and consumers.

**Examples:** `from mobilerun_agents.models.agent.selection import SelectedCall`.

**Depends on / used by:** Operators, workflows, services, clients and the CLI use the types for their own layers.
