# Agent CLI helpers

**Purpose:** Share wiring for agent commands.

**What belongs here / what doesn't:** Backend selection and local CLI execution. Command registration stays in `../group.py`.

**Contents:**

| File | Role |
| --- | --- |
| `__init__.py` | Mark the helpers package. |
| `configuration.py` | Load settings and prompt for local profiles and setups. |
| `run_command.py` | Pick a backend and validate its options before billing. |
| `local_run.py` | Open a device and run the local agent. |

**Examples:** `mobilerun agent run` uses `RunCommand` to select the backend before billing.

**Depends on / used by:** The [agent CLI](../README.md) and framework CLI primitives.
