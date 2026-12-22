# config/

**Purpose:** Define agent runtime defaults, constants, and environment settings.

**What belongs here / what doesn't:** This package declares values and environment models. YAML schemas, file persistence, and prompt helpers live separately.

**Contents:**

- `__init__.py` — Runtime defaults and protocol constants.
- `settings.py` — Shared constants, fresh environment settings, and Langfuse credentials (`SecretStr`).

**Examples:** `get_agent_settings()` and `get_agent_secrets()` return fresh `AgentSettings()` and `AgentSecrets()` snapshots, like the framework's `get_settings()`.

**Depends on / used by:** Uses Pydantic Settings. For `agents.yaml`, see the [configuration model guide](../models/config/README.md) and [storage](../storage/README.md).
