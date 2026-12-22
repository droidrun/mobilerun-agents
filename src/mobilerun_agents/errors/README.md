# errors/

**Purpose:** Define errors for agent runs.

**What belongs here / what doesn't:** Agent-specific exceptions belong here; logging setup and provider retry policy do not.

**Contents:**

- `README.md` — Module overview.
- `__init__.py` — Agent errors with actionable messages, including `UnknownModel` for local adapter rejection.
- `expectation_failed.py` — A conclusive negative verdict.
- `expectation_inconclusive.py` — No reliable structured verdict.
- `old_config_keys.py` — A removed YAML key with instructions for updating the file.
- `tool_arguments.py` — Invalid arguments for a resource tool.
- `tool_compilation.py` — Invalid or duplicate tool declarations.
- `unsupported_resource.py` — No resource adapter registered.

- `cloud_operator.py` — unsupported hosted devices.
- `operator_plugin.py` — operator discovery and validation failures.
- `task_request.py` — warns when task submission may have succeeded but its ID was not received.
- `no_model_configured.py` — no configured selector or provider credential.
- `invalid_response.py` — model reply that can be corrected on retry.
- `request_error.py` — request failure safe to display in the CLI.
- `credential_missing.py` — missing agent credential.
- `oauth.py` — browser sign-in failure safe to display.
- `coordinate.py` — device coordinates rejected by the bounds check.

**Examples:**

```python
from mobilerun_agents.errors import SelectorCannotServe

raise SelectorCannotServe("No matching action")
```

**Depends on / used by:** Extends the base agent error; used by model adapters and selectors.
