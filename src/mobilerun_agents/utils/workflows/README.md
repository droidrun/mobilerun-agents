# Workflow utilities

**Purpose:** Bind borrowed run resources to workflow contexts.

**What belongs here / what doesn't:** Shared runtime bindings; workflow steps and state are separate.

**Contents:**
- `resources.py` — bind the live device, memory, and run session without persisting them in workflow state.

**Examples:** `await run_resources(session, memory)` provides the resource manager for a workflow run.

**Depends on / used by:** Uses workflow resource and session types. Called by the local operators and planning workflow.
