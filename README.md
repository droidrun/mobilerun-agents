# Mobilerun Agents

Run model-guided tasks and guarded macro replay on Mobilerun devices.

## News

- **Dec 30, 2026** · [Agents 0.2.4](https://github.com/droidrun/mobilerun-agents/releases/tag/v0.2.4) makes tool calls more reliable and tells you when the model has used up its retries.
- **Dec 30, 2026** · [Agents 0.2.3](https://github.com/droidrun/mobilerun-agents/releases/tag/v0.2.3) lets a person solve a CAPTCHA while the agent waits, then continue the same run.
- **Dec 29, 2026** · [Agents 0.2.0](https://github.com/droidrun/mobilerun-agents/releases/tag/v0.2.0) lets you pass your own async functions, credentials and mailboxes in `tools=`.
- **Dec 29, 2026** · [Framework 2.0](https://github.com/droidrun/mobilerun/releases/tag/v2.0.0) lets you run any installed agent from Python or the terminal.

See [older releases](https://github.com/droidrun/mobilerun-agents/releases) for earlier changes and upgrade instructions.

## Quick start

Use a default agent setup, an open emulator, and an existing mailbox. Install this add-on with Framework 2.0 and Core 3.

```sh
pip install "mobilerun-agents>=0.2.4,<0.3"
```

```python
from mobilerun_agents import MobilerunAgent
from mobilerun_core import LocalDevices, Mailboxes


async def lookup_order(email: str) -> str:
    """Find the newest order for an email address."""
    return "A-17"


phone = await LocalDevices().get("emulator-5554")
mailboxes = Mailboxes()
mailbox = await mailboxes.get("MAILBOX_ID")
agent = MobilerunAgent(tools=[lookup_order, phone.tap, phone.type, mailbox.wait_for_otp])

task = await agent.run(device=phone, task="Sign in and open the newest order")
result = await task.wait()
print(result.message)

await mailboxes.aclose()
await phone.aclose()
```

For a cloud phone, set `MOBILERUN_API_KEY` and use `Devices` with your device ID instead of `LocalDevices`.

Use `agent.run()` to start a task directly. To keep a collection for listing and looking up runs, use [`Tasks`](src/mobilerun_agents/agent/operators/README.md#keep-a-collection-of-runs).

For typed output, pass a Pydantic model class as `output_schema=` to `run()` and read the validated data from `result.output`. The caller owns the device and all selected resources.

### CLI setup

The Mobilerun Framework provides `mobilerun agent run`. The add-on supplies the default `agent` operator, its options, and the setup commands below. With a local Android emulator running as `emulator-5554`:

```sh
mobilerun agent providers add openai
mobilerun agent profiles add luna --provider openai --model gpt-6-luna
mobilerun agent configure fast --selector luna
mobilerun agent configure default fast
mobilerun agent run "Open Settings and read the Android version" --android -d emulator-5554
```

For a cloud phone, use `--cloud -d DEVICE_ID` instead. Use `--setup NAME` to pick another setup for one run.

Set the provider API key in the environment or save it with `agent providers add`. Profiles name reusable models, including Jev (TypeSafe). Setups choose a selector or a planner and executor, with optional LLM delegation for Jev. See the [agent CLI guide](src/mobilerun_agents/cli/agent/README.md). Agent runs may send screen contents to a model and incur provider charges. `agent run` executes without per-action approval, within its configured tools and extensions and, for a cloud phone, the permissions of its scoped API key. Commands such as `device cloud resume` handle their own confirmation. Use `--agent-config` for agent settings and `--config` for device settings.

### Replay with agent recovery

With a recorded macro called `inbox` and the same emulator running:

```sh
mobilerun macro replay --on-mismatch agent inbox emulator-5554
```

See the [macro recovery guide](src/mobilerun_agents/macro_agent/README.md) for recording and repair requirements.

## Operators

To choose an installed operator by name, import `load_operator` from `mobilerun.core.operator` and construct it with `load_operator("agent")(tools=[phone.tap])`. Use `"planning"` for the planning operator. See [External operators](#external-operators) for third-party registrations.

### Direct operator calls

```python
from mobilerun_agents import MacroAgentOperator, MobilerunAgent, PlanningOperator
from mobilerun_core import LocalDevices

device = await LocalDevices().get("emulator-5554")
result = await MobilerunAgent().do(device, "Read the battery level")

# Requires a default planning setup.
result = await PlanningOperator().do(device, "Find and report the app version")

# Replay a schema-3 macro, handing off on an eligible screen mismatch.
result = await MacroAgentOperator("macros/my-task/v1.jsonl").do(device, "Finish the task")

await device.aclose()
```

Everything you pass adds to the phone's standard actions. Name single phone actions, such as `phone.tap`, to limit the phone to these. Use `native_names=()` for an agent without phone actions. Completion and configured memory tools remain available. Framework extensions use `@tool` from `mobilerun.core.extensions`. The `AgentOperator` name still works. Pass extensions and Core resources in `tools=`. See the [tool selection guide](src/mobilerun_agents/agent/operators/README.md#tool-selection-and-compatibility).

### Ask a person to solve a CAPTCHA

Pass `request_user_action(ask)` to either built-in operator. The run waits for your host
function to return, then reads the screen again. For a check that only shows a
spinner or says "checking", the agent checks again after each of up to five waits,
aiming for about 20 seconds total before asking for help. Raise
`StopRun` to end the run.
This tool asks for help and grants no permissions.

```python
import asyncio

from mobilerun_agents import MobilerunAgent, StopRun, UserActionRequest, request_user_action


async def ask(request: UserActionRequest) -> None:
    app = request.package or "the current app"
    answer = await asyncio.to_thread(input, f"Solve the CAPTCHA in {app}. Continue? [y/N] ")
    if answer.strip().lower() != "y":
        raise StopRun("The person declined to continue.")


agent = MobilerunAgent(tools=[request_user_action(ask)])
```

### Credentials

For a login screen already open in the target app, supply one credential and allow taps to focus the password field. Here `values` is a caller-provided mapping of package names to credential names and fields.

```python
from mobilerun_agents import MobilerunAgent
from mobilerun_core.domains import DictCredentials

credentials = DictCredentials(values)
login = await credentials.get("com.example.app/login")
agent = MobilerunAgent(tools=[login], native_names={"tap_element"}, mask_screens=True)
result = await agent.do(device, "Tap the password field and enter the saved login password.")
```

The credential tool types a field by reference. The model does not need the password or a general text-entry action. See [macro repair](src/mobilerun_agents/macro_agent/README.md) for credential restrictions during replay.

### External operators

See the [model-free operator](tests/demo/foreground_operator.py) and its
[offline Tasks tests](tests/unit/test_public_operator_example.py). The operator takes an app ID,
checks foreground focus before each launch and verifies the result. Passing `tools=[phone.tap]` to the example plugin leaves the launch action unavailable.

Declare `PLUGIN_API_VERSION = 1` in the entry module and register the class in `pyproject.toml`.

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_package.plugin:InventoryOperator"
```

Export a concrete `mobilerun.core.operator.Operator` subclass constructible with `tools=` alone. After installing the package, call `await ExternalOperator("inventory", tools=[service]).do(device, "Count items")` (import `ExternalOperator` from `mobilerun_agents`).

To add context without replacing the operator, [write a memory block](src/mobilerun_agents/agent/memory/README.md#write-your-own-block). Register its factory in `mobilerun.memory_blocks`, or pass it to an operator's `memory_blocks` mapping, then enable it by name in `agents.yaml`.

To run your own agent implementation, [connect an operator plugin](src/mobilerun_agents/agent/operators/README.md#connect-your-operator-to-the-agent-cli).

## Defaults

| Setting | Default |
|---|---|
| Agent step budget | 25 (`agent.max_steps`) |
| Planning total budget | 40 steps shared by planner turns and executor actions (`agent.planning_max_steps`) |
| Planning subgoal budget | 10 (`agent.planning.subgoal_steps`) |
| Memory token budget | 50,000 (`memory.token_limit`), with 70% for LLM executor chat history (`memory.chat_history_ratio`) |
| Progress guards | Stop after 5 identical calls on the same target, 5 unchanged-screen steps, or 4 visits to the same screen. The default `progress` memory block warns before these limits. |
| Vision | Profile/provider-dependent; override with `--vision off|on|only` |
| Screen settling | Pause 100 ms before observing after an action (`agent.settle_delay: 0.1`, in seconds; `0` disables it) |

## Saved data and diagnostics

Pass `on_event=` to `MobilerunAgent` or `PlanningOperator` to receive each live
`RunEvent` once. The synchronous callback receives detached copies. A subgoal
is reported when it starts and again with its result. An exception in the
callback is logged by type and the run continues. `CancelledError` ends the run.

Tool arguments, thoughts and results are raw even when masking is enabled.
Screen text follows `mask_screens`. Memory `Detail` events are emitted only
for unmasked recordings or debug logging. Return quickly and redact sensitive
values before storing or forwarding events.

Each planner turn and executor action costs one step. Override the total with `PlanningOperator().do(device, goal, max_steps=...)`. If the planner takes the last step, it must call `complete` and report what blocked it if the goal is unfinished.

By default the agent records its actions, which can include typed text. Set `record=False` or use `--no-record` to opt out. To save the screen before and after each action too, use `full_evidence=True` or `--full-evidence`. See [recordings and masking](src/mobilerun_agents/agent/operators/README.md#recordings-and-masking) for what each file contains and how to reuse a recorder.

Add the root `--debug` option, as in `mobilerun --debug agent run "Read the battery level" emulator-5554`, for selector choices, model-call diagnostics, run details and unexpected error tracebacks. Treat run data, screenshots and macros as private device data.

### Telemetry

Product telemetry sends task and run details, app visits and run outcomes through `mobilerun.telemetry`. See the [event and field reference](src/mobilerun_agents/agent/analytics/README.md). Set `DO_NOT_TRACK=1` to opt out of product telemetry. OpenTelemetry tracing has its own opt-in settings.

### Secrets

Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password fields and values of the selected credentials in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Matching uses exact strings, so transformed or partial values may remain visible. Masking requires credential values in memory. For cloud or file credentials, use `DictCredentials` instead or turn off both masking options.

Raw tap targets and tool arguments are not masked. Treat screen data and recordings as sensitive. See the [masking limits](src/mobilerun_agents/agent/operators/README.md#recordings-and-masking).

See [demo instructions](tests/demo/README.md), [contributing](CONTRIBUTING.md), and [MIT license](LICENSE).
Plugin entry-point modules declare `PLUGIN_API_VERSION = 1` for Mobilerun's loader.
