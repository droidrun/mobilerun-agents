# Progress utilities

**Purpose:** Measure repeated actions and describe observed progress.

**What belongs here / what doesn't:** Progress counts and prompt rendering. The policy deciding when to stop lives in the agent progress guard.

**Contents:**
- `counts.py` — count repeated targets, unchanged steps, and revisited screens.
- `rendering.py` — render progress warnings for memory blocks.

**Examples:** `repeated_target(actions)` uses the target's class, resource ID, label and bounds, or a coarse coordinate cell, not a transient element index.

**Depends on / used by:** Uses workflow records and screen descriptions. Used by progress guards and memory blocks.
