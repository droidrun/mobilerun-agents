# Selection utilities

**Purpose:** Identify the kind of executor used for planning.

**What belongs here / what doesn't:** Shared classification for planning, not the selectors themselves.

**Contents:**
- `kind.py` — map selectors to the executor labels stored in planning state.

**Examples:** `executor_kind(executor)` returns `decision_delegate` for a delegating selector.

**Depends on / used by:** Uses selector types. Called by the planning operator and workflow.
