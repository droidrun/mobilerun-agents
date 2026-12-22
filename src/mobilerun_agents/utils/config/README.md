# utils/config/

**Purpose:** Parse agent YAML, convert legacy settings, and report profile validation failures without exposing rejected values.

**What belongs here / what doesn't:** In-memory conversion and formatting helpers belong here, not file I/O or config schemas.

**Contents:**

- `migration.py` — Convert supported legacy settings to the current model.
- `validation.py` — Format profile policy validation errors without rejected values.

**Examples:** `convert_legacy_config(data)` converts a legacy mapping without writing a file.

**Depends on / used by:** Migration uses [configuration models](../../models/config/README.md). Storage uses the converter; the model and CLI use validation messages.
