# Operator implementation helpers

**Purpose:** Run the workflows owned by the local operators.

**What belongs here / what doesn't:** Workflow execution and consumption for local operators, not plugin discovery or cloud task requests.

**Contents:**
- `execution.py` — build the run session, consume workflow events, and close owned resources.

**Examples:** `LocalAgentOperator` and `PlanningOperator` both use `execute_workflow` with their own workflow and initial state.

**Depends on / used by:** Used by the local operators. Calls the workflow, screen, and telemetry layers.
