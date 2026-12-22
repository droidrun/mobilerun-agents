# Workflow implementation helpers

**Purpose:** Prepare action records and failure evidence for the planning workflow.

**What belongs here / what doesn't:** Planning workflow implementation details; shared resource and screen functions live under root `utils/`.

**Contents:**
- `planning.py` — summarize a failed child run and offset child action steps.

**Examples:** `offset_action` keeps streamed subgoal actions numbered in the parent run.

**Depends on / used by:** Uses workflow records and is called by `PlanningWorkflow`.
