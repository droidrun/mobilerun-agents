# Agent tools

**Purpose:** Expose selected native operations, compiled resource tools, and run-local
`@tool` functions to the model.

**What belongs here / what doesn't:** Tool schemas, validation and dispatch belong
here. The dispatcher borrows the run's `AsyncDevice`; it does not attach resources
to the phone or close the phone.

**Contents:**

| File | Responsibility |
| --- | --- |
| `__init__.py` | Public tool declarations, results, and registry type. |
| [`declarations/`](declarations/README.md) | Run-local `@tool` and typed completion. |
| [`models/tools/`](../../models/tools/README.md) | Tool schemas, metadata and results. |
| [`projections/`](projections/README.md) | Native allow-list, argument validation and LlamaIndex adapters. |
| `registry.py` | Match handles and bound methods to a registered interface at operator construction. |
| `dispatcher.py` | Project and dispatch tools for one local run. |
| [`resources/`](resources/README.md) | Interface-derived resource tools, safe projections and dispatch guards. |
| [Tool utilities](../../utils/tools/README.md) | Shared argument schemas, aliases, and dispatch guards. |
| `atomic/` | Finite selector choices for native and run-local tools, plus zero-argument resource tools. |
| `helpers/` | Coordinate validation, screen labels, and safe error rendering. |

- `dispatcher.tools(exclude={"example.tool"})` accepts a model alias or canonical name;
  `dispatcher.resolve(selection)` gives
  the workflow trace its canonical identity. Dispatch still accepts the offered alias.
  Selection events retain arguments, IDs and thoughts.
- Native verbs are explicitly listed and checked with `device.supports()`. Indexed taps
  require the active screen projection and core revalidation. `list_apps` lists user
  apps by default; pass `include_system: true` to include system apps. No app
  installation, file changes, provisioning, or other paid or destructive native
  operations are offered.
- `@tool` injects parameters annotated `Context` or `AsyncDevice` instead of exposing
  them in the schema. Resource tools derive their schemas from public async interface methods and also
  inject the current `AsyncDevice`.
  Mailbox and phone-number outbound `send` methods are reserved for the host, not
  the model. Custom resources and run-local tools are trusted host code, not a sandbox.
  The dispatcher compiles tools against the current device. Credential resources provide
  metadata and offer `vault__type_secret` with a `name` argument on supported devices.
- For tests, pass `native_names={"tap"}` or `native_names=()` to narrow the native
  allow-list without swapping in a fake dispatcher. Completion remains available.

**Examples:**

Give the agent a run-local tool. Running the operator can use LLM tokens.

```python
from mobilerun_agents import LocalAgentOperator
from mobilerun_agents.agent.tools import ActionResult, tool

@tool
async def warehouse_label(aisle: int) -> ActionResult:
    """Return the printed warehouse label for an aisle number."""
    return ActionResult(success=True, summary=f"Aisle {aisle:02d}")

operator = LocalAgentOperator(tools=(warehouse_label,))
result = await operator.do(device, "Find the shelf marked with the label for aisle 4")
```

**Depends on / used by:** Uses core device and resource handles.
See the [workflow guide](../workflows/README.md) and the
[selector guide](../action_selector/README.md) for dispatch and selection.
