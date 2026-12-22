# Selection models

**Purpose:** Define the records shared by model selection and configuration.

**What belongs here / what doesn't:** Inputs, outputs and capabilities live here. Request transport and selection pipelines stay in the selector service.

**Contents:**

- `decision.py` — choice-model result and protocol.
- `image.py` — model-local screenshot and coordinate geometry.
- `input.py` — choice-model input and action candidates.
- `provider.py` — adapter entries, capabilities and native tool formats.
- `setup.py` — resolved setup and model roles.
- `tool_calls.py` — parsed tool calls and markup status.
- `usage.py` — normalized token usage.

**Examples:** `Capabilities(vision=True)` describes a model with image support.

**Depends on / used by:** Selectors, planner and setup loader.
