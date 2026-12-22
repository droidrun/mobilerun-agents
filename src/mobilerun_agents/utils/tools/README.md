# Tool utilities

**Purpose:** Support stable model-facing tool names, argument schemas, and dispatch authorization.

**What belongs here / what doesn't:** Shared naming, schema and guard functions, not resource adapters or tool implementations.

**Contents:**
- `alias.py` — map qualified names to model-safe aliases.
- `arguments.py` — build Pydantic tool input schemas.
- `dispatch.py` — install and check task-local guards using value-free call metadata.

**Examples:** `tool_dispatch_guard(predicate)` installs a guard for the current context.

**Depends on / used by:** Used by tool declarations, the dispatcher, resource adapters, and tool entry models.
