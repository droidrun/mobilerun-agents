# Atomic tools

**Purpose:** Turn callable tools into finite choices for decision selectors.

**What belongs here / what doesn't:** Expand finite schemas and define special cases. Dispatch belongs to the registry.

**Contents:** `__init__.py` — expansion entry point; `schema.py` — finite schema conversion; `exceptions.py` — special-case expansions; `scope.py` — classify exposed tool metadata for `Action.scope`.

**Examples:** `await registry.atomic_tools()` creates one `tap_element` choice per element, four `swipe` directions, one `start_app` per installed app, and completion choices with free-form messages.

Domain tools and your own functions get one option per combination of finite argument values. An optional argument with a default and no finite value set is omitted so the tool uses its default. A required argument without a finite value set prevents the tool from becoming an option. Classic extensions offer parameterless methods and aliases declared with `to_atomic`.

Only combinations the tool accepts count toward the per-tool option limit.

**Depends on / used by:** The registry calls this package; it uses tool metadata and shared helpers.
