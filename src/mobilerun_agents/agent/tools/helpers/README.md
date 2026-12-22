# Shared tool helpers

**Purpose:** Share UI element and coordinate helpers across the agent module.

**What belongs here / what doesn't:** Helpers may use run state and core contracts, but must not depend on the registry or atomic package.

**Contents:** `__init__.py` — package marker; `elements.py` — element targeting and labels; `coordinates.py` — coordinate fields, dimensions, and bounds; `errors.py` — tool failure summaries; `usage.py` — schema-derived coordinate and UI-index tool names; `atomic_expansion.py` — special-case finite choices.

**Examples:** `check_point(x, y, ui.geometry)` checks device coordinates against the pinned observation.

**Depends on / used by:** Tools and selectors use these helpers.
