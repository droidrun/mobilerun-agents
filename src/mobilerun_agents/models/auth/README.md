# Credential records

**Purpose:** Represent a provider credential in memory or on disk.

**What belongs here / what doesn't:** Credential values live here; provider resolution and disk I/O do not.

**Contents:**

- `credential.py` — resolved provider and secret key.
- `saved.py` — validated disk record.

**Examples:** `await resolve("typesafe")` returns a `Credential` without exposing its key in the representation.

**Depends on / used by:** The auth service and CLI.
