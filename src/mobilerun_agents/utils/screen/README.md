# Screen utilities

**Purpose:** Describe projected elements, action targets, and app location.

**What belongs here / what doesn't:** Shared functions over observed screen data. `ActionTarget` owns coordinate hit resolution; screen acquisition stays with the screen provider.

**Contents:**
- `elements.py` — classify editable fields and describe elements without including editable values.
- `location.py` — extract package and activity from a snapshot.
- `targets.py` — label a recorded action against its pre-action UI.

**Examples:** `screen_location(snapshot)` returns the recorded package and activity, or `None` for each missing value.

**Depends on / used by:** Uses screen projection and workflow models. Used by tools, workflows, and memory blocks.
