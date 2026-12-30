# Operators

A supplied tool can raise `mobilerun_agents.StopRun` to end a direct or planning run.
`do()` raises the same exception. With `run()`, the task's `wait()` raises
`WaitFailureError` with that exception as its cause. Use `@tool(alone=True)` for
a tool that must be the only call in a response, even with parallel tools enabled.

## How a run works

The agent observes, selects, acts, and finishes. A planning run shares the same device, screen, and recorder with each child, but creates fresh executor memory for each subgoal. LLM executors remember recent turns and the latest action result. Native Chat Completions executors replay previous tool calls with matching receipts. Vision-enabled models can see the current live screen; model images are not stored in chat history or workflow state, or exported to traces. Full screen recording is a separate, explicit choice.

## Connect your operator to the agent CLI

Install a distribution registering a concrete framework `Operator` subclass:

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_agent.operator:InventoryOperator"
```

The entry module must declare `PLUGIN_API_VERSION = 1`. The class must accept
`tools=` without other required arguments. If you override public `do()`,
call `self.preflight(device)` on every run before binding actions. See the
[standalone example](../../../../tests/demo/foreground_operator.py).
After installing the plugin, run

```bash
mobilerun plugins list
mobilerun agent run --operator inventory "Open inventory" emulator-5554
```

The Framework passes an empty tool selection to plugins without a CLI adapter,
or `None` to select the hosted defaults for `CloudAgentOperator`. The selected
operator controls masking and can supply its own CLI options. Run
`mobilerun agent run --operator inventory --help` to see the available options.
Python callers can use `ExternalOperator("inventory", tools=[extension])`
from `mobilerun_agents.agent.operators` and call `do(device, goal)`. It loads
the plugin lazily and delegates to one instance. Plugin code can use models
or incur costs; inspect and trust it before running.

`ExternalOperator` forwards the device, output type, step budget, and timeout. This package registers `agent` and `planning` in `mobilerun.operators`; `agent_macro` belongs only to `mobilerun.macro_handoff`.

**Purpose:** Execute a device instruction through a built-in workflow or an installed operator.

**What belongs here / what doesn't:** Built-in operators load configuration and consume events; workflow steps and tool dispatch stay in `workflows/`. External operators own their execution and don't use the built-in consumers.

The workflow streams live data; the operator writes only `agent.json` into the recorded run. It stores sanitized thoughts, plans, memory, and tool choices linked to committed action IDs in the core `steps.jsonl`. Workflow contexts and prompt screenshots are not saved by the agent. If a successful workflow's output does not match the requested schema, `ExecutionResult.output` is `None`.

### Observe a live run

Pass `on_event=` to `MobilerunAgent` or `PlanningOperator` to receive each live
`RunEvent` once, including events forwarded from planning subgoals. The event type
and its classes are available from `mobilerun_agents`. The synchronous callback
receives detached copies. A subgoal is reported when it starts and again with
its result. An exception in the callback is logged by type and the run
continues. `CancelledError` ends the run.

Tool arguments, thoughts and results are raw even when masking is enabled.
Screen text follows `mask_screens`. Memory `Detail` events are emitted only
for unmasked recordings or debug logging. Return quickly and redact sensitive
values before storing or forwarding events.

### Tool selection and compatibility

Use the same `tools=` list for LLMs and decision models, with an LLM for tools that require free text such as `tasks_run`.

An `Extension` bundles your own tools. Decorate its methods with `@tool` from `mobilerun.core.extensions`. Add the instance to `tools=` alongside any other selections.

Everything you pass adds to the phone's standard actions. Name single phone actions, such as `phone.tap`, to limit the phone to these. Use `native_names=()` for an agent without phone actions. For example, `tools=[service, box.wait_for_otp]` exposes the custom service and the selected mailbox method alongside the phone actions. Completion and configured memory tools remain available.

Select a device method using the same handle you pass to `do()`. For example, `MobilerunAgent(tools=[phone.tap], native_names={"wait"})` offers `tap` and `wait` when supported. Selecting `tools=[phone]` requests the full supported native catalog. Overlapping grants appear once. Framework applies the same checks to both forms and rejects raw reads such as `phone.screenshot_bytes` and methods from another handle. Replace old `device_tap` calls with `tap`. There is no generic `device_*` catalog.

On a cloud phone, `tools=[tasks.run]` or `tools=[tasks]` offers `tasks_run`. The model supplies only `task`. Framework injects the preflight device ID. Remove any `device_id` or `deviceId` from existing calls. Local devices cannot start cloud tasks.

An operator with `tasks` or `tasks.run` stays bound to the first device handle it passes preflight with. Reusing it with another handle fails, even if the device IDs match. For another phone, create a new operator or use `from copy import copy` and call `await copy(op).do(other_phone, goal)`. A copy keeps explicit selections such as `phone.tap`, so create a new operator with `other_phone.tap` if you selected a method on the first phone.

Pass phone number and proxy handles through `tools=`. A number from `await AsyncPhoneNumberManager(client).get(number_id)` offers `phone_number_messages` and `phone_number_wait_for_code` for inbound SMS. The agent cannot send SMS. Keep the SDK client open during the run.

An account proxy from `await AsyncConnectProxyManager(client).get(proxy_id)` adds `proxy_status`, which reads cached account status. Import `apply_proxy` to grant permission to apply that proxy to the run device.

```python
from mobilerun.core.proxy import apply_proxy
from mobilerun_agents import MobilerunAgent

status_only = MobilerunAgent(tools=[proxy], native_names=())
apply_only = MobilerunAgent(tools=[apply_proxy(proxy)], native_names=())
both = MobilerunAgent(tools=[number, proxy, apply_proxy(proxy)])
```

The `proxy_apply` grant covers only the selected account ID on the device handle checked at preflight. With `tools=[first, apply_proxy(second)]`, the agent can read status for `first` and apply only `second`. To inspect the device's current routing, call `await device.proxy_status()` in the host. Phone number and proxy grants require a local operator and are unavailable in hosted runs.

Pass an individual credential with `tools=[login]` to add its credential tools alongside the phone actions. A bound mailbox method such as `tools=[box.wait_for_otp]` adds only that mailbox operation. To borrow a screen recorder, enter it with the operator's extensions and the same resources that contribute masking values. Mailbox resources need no masking entry. Framework resolves schema-3 `vault.type_secret` rows against selected Core credentials.

### Keep a collection of runs

To list and look up runs, use `Tasks` with your open phone and agent instead of `agent.run()`:

```python
from mobilerun import Tasks

tasks = Tasks(device=phone, agent=agent)
task = await tasks.run(task="Sign in and open the newest order")
result = await task.wait()
```

### Migrating from 0.1.0

- Replace `mobilerun_core.AsyncMobilerun` with Core 3's `LocalDevices` for local devices or `Devices` for cloud devices. Get a device with `await LocalDevices().get(serial)` or `await Devices().get(device_id)`.
- For custom registries, call `ToolRegistry.from_tools(tools, tool_config, facts=...)` and use `registry.facts` in place of `registry.device`. Supply the operator's bound native actions, compiled extension tools, and blocked sends through `actions=`, `compiled=`, and `blocked_sends=`. Include completion explicitly when constructing a registry yourself.
- Remove `indexed_tap_approval=` and imports from `mobilerun_agents.agent.approval`. Supply a repair agent to `MacroAgentOperator(agent=...)` to use the current screen to repair an indexed tap. Supply the phone actions the repair agent may use through its tool selection.

Existing selectors that read `device.info().platform` and `device.state_provider.tree_supported` work unchanged. The selector receives read-only `RunFacts`, also available as `registry.facts`. Keep device actions in tools.

Use `agent.with_masking(screen_resources=[login], mask_screens=True)` to mask an additional Core credential without granting its tools. Include the same credential instance in a borrowed screen recorder’s `resources=`.

Direct and planning operators borrow the caller's `Device` and selected resources. Use `do()` for instructions and `expect()` for typed verification. Framework tools are compiled once per run. Pass plain async functions with docstrings and typed parameters or add-on `@tool` declarations in `tools=`. The caller keeps ownership of the device and extensions.

### Recordings and masking

By default the agent uses framework action hooks without wrapping the core device. Set `record=False`, use `--no-record`, set `recording.enabled: false`, or set `MOBILERUN_AGENT_RECORDING_ENABLED=false` to opt out.

The framework writes `run.json`, `steps.jsonl`, and, for full recording, `screens/` under `<MOBILERUN_RUNS_DIR>/<run_id>/`. The agent adds `agent.json` with reasoning linked to step IDs; when recording masking is enabled, it omits free-form reasoning, plans and memory that could repeat raw screens. Published macros use `<MOBILERUN_MACRO_DIRECTORY>/<name>/vN.jsonl`. Actions-only macros replay without screen guards; repair needs a recorded after fingerprint. Treat run records, screenshots and macros as private device data.

| Recording | What the framework saves |
|---|---|
| `ActionRecording` (default) | Actions, replayable arguments, outcome and timing. Vault input uses references; other typed input may be recorded. No extra observations for recording. |
| `ScreenRecording` or `full_evidence=True` | Action evidence plus before/after fingerprints, screen data and screenshots when available. |
| Recording veto or opt-out | No recording for the run, including with a borrowed recorder. |

Tools supplied through `tools=` appear with their arguments in `tool_call` recording rows, which macros omit.
Pass credential references as arguments. The built-in `complete` and memory tools produce no recording rows.
A caller's own `complete` records its message, `mask_recordings` leaves tool arguments visible, and
`full_evidence=True` also captures the screen before and after each supplied tool call.

`record=` overrides `MOBILERUN_AGENT_RECORDING_ENABLED`, then `agents.yaml` (`recording.enabled`, default `true`). An enclosing recording veto takes priority. The default `ActionRecording` installs device hooks without taking extra screenshots. `full_evidence=True` also saves before/after screen evidence. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password fields and values of the selected credentials in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Masking requires credential values in memory. For cloud or file credentials, use `DictCredentials` instead or turn off both masking options. Macros reject these credentials before replay if either option is enabled. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. To reuse hooks, pass an already-entered recorder for the same device with `recorder=` at construction or on a single `do()` call. Use `extensions=operator.extensions` to record calls and `resources=[login]` to supply the same Core credential instance for masking. The caller owns a borrowed recorder; the operator does not finalize or detach it or export a macro from it. For a run it creates, the operator publishes a versioned macro only after successful completion with replayable actions.

Matching uses exact strings, so transformed or partial values may remain visible. Mailboxes and their bound methods need no masking entry. When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. Treat screen data and recordings as sensitive.

**Contents:**
- `__init__.py` — public operator exports.
- `agent.py` — `MobilerunAgent` for direct action selection.
- `planning.py` — `PlanningOperator` starts `PlanningWorkflow` with a planner and executor, or uses the default planning setup when either is not supplied.
- `external.py` — `ExternalOperator` loads one named `mobilerun.operators` entry point exporting a concrete base `Operator` subclass constructible with `tools=` alone. Domain handles and methods bind at construction so later changes cannot retarget the plug-in. Other selections load lazily. It forwards `do()` to the same plugin instance, which validates the device pairing and returns its result unchanged.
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
