# Provider adapters

**Purpose:** Adapt provider clients to disable nested SDK retries.

**What belongs here / what doesn't:** Provider transport behavior belongs here; model capability metadata stays in the registry.

**Contents:**

- `__init__.py` — Package marker.
- `chat.py` — OpenAI-compatible chat adapter.
- `compatible_responses.py` — Compatible responses adapter.
- `deepseek.py` — DeepSeek provider identity.
- `responses.py` — OpenAI responses adapter.
- `router.py` — OpenRouter adapter.

**Examples:** The model registry selects the adapter for each provider.

**Depends on / used by:** Wraps LlamaIndex providers and is used by the model registry.
