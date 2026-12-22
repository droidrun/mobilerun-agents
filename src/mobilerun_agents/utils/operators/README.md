# Operator utilities

**Purpose:** Discover and validate installed operator plugins.

**What belongs here / what doesn't:** Entry point discovery and validation. `ExternalOperator` constructs and runs plugins.

**Contents:**
- `plugins.py` — locate operator plugins and check the plugin contract.

**Examples:** `load_operator("inventory")` returns the validated operator class without constructing it.

**Depends on / used by:** Uses the framework plugin loader and core operator contract. Used by CLI plugin diagnostics and `ExternalOperator`.
