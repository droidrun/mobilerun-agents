# Provider keys

**Purpose:** Resolve a provider credential without exposing it in status or logs.

**What belongs here / what doesn't:** Save, remove and resolve API keys here. There are no subscription login flows or model clients.

**Contents:**

- `__init__.py` — public credential and resolution API.
- `resolve.py` — choose explicit key, environment key, then saved key.
- `store.py` — manage per-provider records in the user config directory.
- `oauth.py` — open the browser and verify the loopback callback state for [OpenRouter PKCE](https://openrouter.ai/docs/use-cases/oauth-pkce). The [OpenRouter client](../../clients/openrouter.py) performs the key exchange.

**Examples:** `from mobilerun_agents.agent.auth import resolve`; `credential = await resolve("typesafe")`. Jev reads `TYPESAFE_API_KEY` before the key saved by `mobilerun agent providers add typesafe`. Run `mobilerun agent providers remove typesafe` to remove the saved key without changing the environment or any profiles.

**Depends on / used by:** The LLM factory, TypeSafe client and setup and logout commands use this package. It does not import workflows.
