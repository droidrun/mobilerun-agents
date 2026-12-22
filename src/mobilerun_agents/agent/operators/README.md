# Operators

## Connect your operator to the agent CLI

Install a distribution registering a concrete framework `Operator` subclass:

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_agent.operator:InventoryOperator"
```

The entry module must declare `PLUGIN_API_VERSION = 1`. The class must accept
`extensions=` without other required arguments. If you override public `do()`,
call `self.preflight(device)` on every run before binding actions. See the
[standalone example](../../../../tests/demo/foreground_operator.py).
After installing the plugin, run

```bash
mobilerun plugins list
mobilerun agent run --operator inventory "Open inventory"
```

The CLI loads the selected class with `extensions=None` to preserve its defaults.
`--operator` cannot be combined with `--setup`, `--vision`, `--mask`,
`--mask-recording`, or `--full-evidence`; the plugin owns those behaviors.
Configured `agent.mask_screens` or `recording.mask_recordings` also conflicts
with `--operator`, because plugin masking cannot be verified.
Python callers can use `ExternalOperator("inventory", extensions=[extension])`
from `mobilerun_agents.agent.operators` and call `do(device, goal)`. It loads
the plugin lazily and delegates to one instance. Plugin code can use models
or incur costs; inspect and trust it before running.

**Purpose:** Execute a device instruction through a built-in workflow or an installed operator.

**What belongs here / what doesn't:** Built-in operators load configuration and consume events; workflow steps and tool dispatch stay in `workflows/`. External operators own their execution and don't use the built-in consumers.

The workflow streams live data; the operator writes only `agent.json` into the recorded run. It stores sanitized thoughts, plans, memory, and tool choices linked to committed action IDs in the core `steps.jsonl`. Workflow contexts and prompt screenshots are not saved by the agent. If a successful workflow's output does not match the requested schema, `ExecutionResult.output` is `None`.

### Tool selection and compatibility

`AgentOperator().do(device, goal)` and `PlanningOperator().do(device, goal)` keep the existing supported native actions. Both accept `native_names=` to select a subset. A nonempty list of standalone `Extension` instances preserves those defaults. Use `native_names=()` to disable them. Passing `extensions=[]`, selecting a domain handle or method, or supplying `tools=` disables implicit native actions. For example, `extensions=[service, box.wait_for_otp]` exposes the custom service and the selected mailbox method together. To combine a custom tool with taps, use `AgentOperator(tools=[lookup], native_names={"tap"})`. The operator still supplies completion and configured memory tools. Observation does not grant any action.

Select a device method using the same handle you pass to `do()`. For example, `AgentOperator(extensions=[phone.tap], native_names={"wait"})` offers `tap` and `wait` when supported. Selecting `extensions=[phone]` requests the full supported native catalog. Overlapping grants appear once. Framework applies the same checks to both forms and rejects raw reads such as `phone.screenshot_bytes` and methods from another handle. Replace old `device_tap` calls with `tap`. There is no generic `device_*` catalog.

On a cloud phone, `extensions=[tasks.run]` or `extensions=[tasks]` offers `tasks_run`. The model supplies only `task`. Framework injects the preflight device ID. Remove any `device_id` or `deviceId` from existing calls. Local devices cannot start cloud tasks.

An operator with `tasks` or `tasks.run` stays bound to the first device handle it passes preflight with. Reusing it with another handle fails, even if the device IDs match. For another phone, create a new operator or use `from copy import copy` and call `await copy(op).do(other_phone, goal)`. A copy keeps explicit selections such as `phone.tap`, so create a new operator with `other_phone.tap` if you selected a method on the first phone.

Pass SDK handles through `extensions=` instead of legacy phone number or proxy extensions. A number from `await AsyncPhoneNumberManager(client).get(number_id)` offers `phone_number_messages` and `phone_number_wait_for_code` for inbound SMS. The agent cannot send SMS. Keep the SDK client open during the run.

An account proxy from `await AsyncConnectProxyManager(client).get(proxy_id)` grants only `proxy_status`, which reads cached account status. Import `apply_proxy` to grant permission to apply that proxy to the run device.

```python
from mobilerun.core.proxy import apply_proxy

status_only = AgentOperator(extensions=[proxy])
apply_only = AgentOperator(extensions=[apply_proxy(proxy)])
both = AgentOperator(extensions=[number, proxy, apply_proxy(proxy)])
```

The `proxy_apply` grant covers only the selected account ID on the device handle checked at preflight. With `extensions=[first, apply_proxy(second)]`, the agent can read status for `first` and apply only `second`. To inspect the device's current routing, call `await device.proxy_status()` in the host. Phone number and proxy grants require a local operator and are unavailable in hosted runs.

Pass an individual credential or a bound method such as `extensions=[box.wait_for_otp]`. Only that method is exposed. To borrow a screen recorder, enter it with the operator's extensions and the same resources that contribute masking values. Mailbox resources need no masking entry. Legacy vault macro references are resolved by Framework.

### Migrating plugins from 0.1.0

- Implement `select(ctx, facts, memory, registry)`. The second argument is immutable
  `RunFacts`. Replace `device.info().platform` with `facts.platform` and use
  `facts.tree_supported` for prompt choices. Use `registry.facts` in place of
  `registry.device`. Keep device actions in explicitly selected tools.
- For custom registries, pass `facts=` to `ToolRegistry.from_tools(tools, tool_config, ...)`.
  Supply the operator's bound actions, compiled tools and blocked sends through
  `actions=`, `compiled=` and `blocked_sends=`. Include completion explicitly when
  constructing a registry yourself. For device injection, pass decorated tools to the
  operator. Direct calls keep `await tool.invoke(ctx, device, arguments)`. Use
  `device=None` only when the tool needs no device injection.
- Omit `tools` and `extensions` to keep default device actions. Explicit empty lists
  disable those defaults. To add back individual actions, pass `native_names=`.
- Keep using `with_masking(screen_extensions=[vault], mask_screens=True)` for extra
  screen-only values. This grants no tools. A borrowed screen recorder must cover
  the same vault instance. Legacy cloud vaults cannot supply local values for masking.

Direct and planning operators borrow the caller's `Device` and explicit `extensions=`. Use `do()` for instructions and `expect()` for typed verification. Framework tools are compiled once per run. Pass plain async functions with docstrings and typed parameters or add-on `@tool` declarations in `tools=`. The caller keeps ownership of the device and extensions.

Tools supplied through `tools=` appear with their arguments in `tool_call` recording rows, which macros omit.
Pass credential references as arguments. The built-in `complete` and memory tools produce no recording rows.
A caller's own `complete` records its message, `mask_recordings` leaves tool arguments visible, and
`full_evidence=True` also captures the screen before and after each supplied tool call.

`record=` overrides `MOBILERUN_AGENT_RECORDING_ENABLED`, then `agents.yaml` (`recording.enabled`, default `true`). An enclosing recording veto takes priority. The default `ActionRecording` installs device hooks without taking extra screenshots. `full_evidence=True` also saves before/after screen evidence. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. To reuse hooks, pass an already-entered recorder for the same device with `recorder=` at construction or on a single `do()` call. Construct it with the same extension instances as the operator so extension calls are recorded and held values can be masked when enabled. The caller owns a borrowed recorder; the operator does not finalize or detach it or export a macro from it. For a run it creates, the operator publishes a versioned macro only after successful completion with replayable actions.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. See [Secrets](../../../../README.md#secrets).

**Contents:**
- `__init__.py` — public operator exports.
- `agent.py` — `AgentOperator` for direct action selection.
- `planning.py` — `PlanningOperator` starts `PlanningWorkflow` with a planner and executor, or uses the default planning setup when either is not supplied.
- `external.py` — `ExternalOperator` loads one named `mobilerun.operators` entry point exporting a concrete base `Operator` subclass constructible with `extensions=` alone. Domain handles and methods bind at construction so later changes cannot retarget the plug-in. Other selections load lazily. It forwards `do()` to the same plugin instance, which validates the device pairing and returns its result unchanged.
- `consumers.py` — builds per-run resources, consumes one event stream, and maps the workflow result to `ExecutionResult`.
- `recording.py` — resolves opt-in policy and recorder ownership.
- `evidence.py` — writes sanitized entries to `agent.json` atomically.

**Examples:**

Use the configured planner and executor to split a goal into steps. This can use LLM tokens.

```python
from mobilerun_agents import PlanningOperator

result = await PlanningOperator().do(device, "Count unread messages", max_steps=20)
```

**Depends on / used by:** Built on the base `Operator` contract and agent workflows; used by Python callers, macro recovery and the CLI.
