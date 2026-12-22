# Tool models

**Purpose:** Describe advertised tools, bound resources and action results.

**What belongs here / what doesn't:** Schemas and tool records live here; dispatch and tool-family implementations do not.

**Contents:**

- `arguments.py` — built-in resource tool inputs.
- `atomic_input.py` — inputs to atomic expansion.
- `atomic_tool.py` — finite tool choice.
- `bindings.py` — named or positional resources bound to an operator.
- `entry.py` — projected tool and its validated argument contract.
- `indexed_metadata.py` — metadata identifying UI-indexed actions.
- `metadata.py` — tool schema and source exposed to the model.
- `results.py` — action and completion values.
- `run_context.py` — workflow contexts accepted by run-local tools.
- `tool_call.py` — value-free metadata for dispatch guards.

**Examples:** `ToolCallInfo(name="email.messages")` identifies a call without its arguments.

**Depends on / used by:** Selectors, tool registry and dispatcher, operators and workflows.
