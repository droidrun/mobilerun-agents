# Running an agent

**Purpose:** Combine device actions and run-local tools for one instruction, run a workflow and return an `ExecutionResult`.

**What belongs here / what doesn't:** The operator creates run resources and owns the stream consumers. The workflow, not the operator, decides when to observe or act.

**Contents:**

- `__init__.py` — package marker; import the public API from `mobilerun_agents`.
- [`models/events.py`](../models/events.py) — events shared by workflows, selectors and consumers.
- `operators/` — agent and external plugin operators.
- `workflows/` — observation, action and completion steps.
- `action_selector/`, `tools/` — choose an action and dispatch it through the run registry.
- `planner/` — the `Planner` contract and `LlamaIndexPlanner` implementation.
- `memory/` — live prompt context.
- `progress/` — executor stop policy and messages.
- `analytics/`, `logs/`, `auth/` — telemetry, console output and API keys.

**Examples:**

Run one instruction on a caller-owned `mobilerun_core.AsyncDevice`. This can use LLM tokens.

```python
from mobilerun_agents import LocalAgentOperator

result = await LocalAgentOperator().do(device, "Read the battery level", max_steps=10)
```

Pass resource handles explicitly with `LocalAgentOperator(resources=[vault])`. Use `mask_screens=True` to mask model input.

**Depends on / used by:** Built on Mobilerun Core; used by Python callers and the CLI.
