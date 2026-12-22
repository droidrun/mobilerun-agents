# Memory implementation helpers

**Purpose:** Build the registry's built-in blocks and the run's private SQLite engine.

**What belongs here / what doesn't:** Implementation details of the memory registry and `RunMemory`, not shared memory rendering.

**Contents:**
- `builtin.py` — factories and role checks for built-in memory blocks.
- `engine.py` — owned SQLite engine creation with value-safe logging.

**Examples:** `RunMemory` creates an engine here only when it has not been given one.

**Depends on / used by:** Used by the memory module and registry; uses the memory connection and block implementations.
