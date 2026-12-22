# Clients

**Purpose:** Send requests to external services and map their responses.

**What belongs here / what doesn't:** Outbound HTTP and SDK adapters. Browser callbacks, task orchestration, and CLI rendering stay with their callers.

**Contents:**
- `__init__.py` — package marker.
- `openrouter.py` — exchange an OpenRouter authorization code for an API key.
- [`cloud/`](cloud/README.md) — signed screenshot transfers.

**Examples:** The provider setup command calls `exchange_key` only after validating the browser callback state.

**Depends on / used by:** Uses HTTPX and shared models and errors. Used by provider setup and the CLI.
