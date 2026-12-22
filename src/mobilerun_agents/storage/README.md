# storage/

**Purpose:** Read and persist the add-on's `agents.yaml` in the Mobilerun config directory.

**What belongs here / what doesn't:** File lifecycle and locking belong here. The YAML schema and legacy field conversion live separately.

**Contents:**

- `yaml_loader.py` — YAML resolver that preserves literal `on` and `off`.
- `config_file.py` — Load, save and edit agent settings; import legacy settings on first default load or edit.

**Examples:** `ConfigLoader.update(lambda config: setattr(config.agent, "max_steps", 10))` holds a lock through atomic replacement and does not change the framework's `config.yaml`.

**Depends on / used by:** Uses the [configuration models](../models/config/README.md) and [migration helper](../utils/config/README.md). Used by the CLI and agent services.
