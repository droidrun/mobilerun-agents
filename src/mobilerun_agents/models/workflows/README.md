# Workflow models

**Purpose:** Describe workflow state, evidence and resource bindings.

**What belongs here / what doesn't:** Persisted state stores no live handles or screenshot pixels. Run bindings hold live resources separately. Private step events stay with their workflow.

**Contents:**

- `action_target.py` — action target and index or coordinate resolution.
- `agent_start.py` — local agent start event.
- `planning_start.py` — planning start event with a positive step budget.
- `resources.py` — bindable resource annotations.
- `session.py` — live resources borrowed for one run.
- `state.py` — workflow states, action history and terminal results.
- `step.py` — sanitized step snapshot and screen comparison.

**Examples:** `from mobilerun_agents.models.workflows.state import AgentState`; `AgentState(goal="Read the battery level")` starts with an empty action history.

**Depends on / used by:** Workflows, operators, selectors, memory blocks and run consumers.
