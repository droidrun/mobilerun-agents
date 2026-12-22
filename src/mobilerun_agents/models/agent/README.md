# Agent contracts

**Purpose:** Share selector and planner contracts without using LlamaIndex types.

**What belongs here / what doesn't:** Records and interfaces only; not workflow steps, provider conversion or storage.

**Contents:**

- `context.py` — JSON-safe resource facts used in workflow snapshots.
- `plan.py` — subgoal plans and final outcomes.
- `selection.py` — selected calls, selector results and text-only chat turns awaiting validation.
- `turn.py` — turn state and read-only prompt memory interfaces.

**Examples:** `SelectedCall(tool_id="call-1", tool_name="wait", tool_kwargs={})` requests a tool without executing it.

**Depends on / used by:** Selectors, planners and workflows share these records.
