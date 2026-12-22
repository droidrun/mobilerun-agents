# Memory utilities

**Purpose:** Extract tool declarations and format subgoal outcomes.

**What belongs here / what doesn't:** Functions shared across memory blocks and run setup, not block implementations or SQLite engine ownership.

**Contents:**
- `status.py` — human-readable subgoal outcomes.
- `tools.py` — collect tools declared by memory blocks.

**Examples:** `status_label(status)` renders `Unfinished` for an abstained subgoal.

**Depends on / used by:** Used by memory blocks, planning workflows, and local operator execution.
