# utils/prompts/

**Purpose:** Resolve and render reusable agent prompt templates.

**What belongs here / what doesn't:** Path resolution and Jinja rendering belong here. Template files live in `assets/prompts/`.

**Contents:**

- `paths.py` — Resolve packaged prompt references and absolute overrides; normalize legacy paths during import.
- `rendering.py` — Render templates in an immutable sandbox. Missing variables raise an error.

**Examples:** `resolve_prompt_path("assets/prompts/fast_agent/system.jinja2")` returns the bundled template path.

**Depends on / used by:** Uses Jinja; called by agent components and legacy settings migration.
