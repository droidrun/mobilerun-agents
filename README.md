# Mobilerun Agents

Run model-guided tasks and guarded macro replay on Mobilerun devices.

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


async with Mailboxes() as mailboxes, await LocalDevices().get("emulator-5554") as phone:
    mailbox = await mailboxes.get("MAILBOX_ID")
    agent = MobilerunAgent(tools=[lookup_order, phone.tap, phone.type, mailbox.wait_for_otp])

    task = await agent.run(device=phone, task="Sign in and open the newest order")
    result = await task.wait()
    print(result.message)
```

Use `agent.run()` to start a task directly. To keep a collection for listing and looking up runs, use `Tasks` inside the same `async with` block.

```python
from mobilerun import Tasks

tasks = Tasks(device=phone, agent=agent)
task = await tasks.run(task="Sign in and open the newest order")
result = await task.wait()
```

For typed output, pass a Pydantic model class as `output_schema=` to `run()` and read the validated data from `result.output`. The caller owns the device and all selected resources.

### CLI setup

The Mobilerun Framework provides `mobilerun agent run`. The add-on supplies the default `agent` operator, its options, and the setup commands below. With a local Android emulator running as `emulator-5554`:

```sh
mobilerun agent providers add openai
mobilerun agent profiles add luna --provider openai --model gpt-6-luna
mobilerun agent configure fast --selector luna
mobilerun agent run "Open Settings and read the Android version" emulator-5554 --setup fast
```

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

async with await LocalDevices().get("emulator-5554") as device:
    result = await MobilerunAgent().do(device, "Read the battery level")

    # Requires a default planning setup.
    result = await PlanningOperator().do(device, "Find and report the app version")

    # Replay a schema-3 macro, handing off on an eligible screen mismatch.
    result = await MacroAgentOperator("macros/my-task/v1.jsonl").do(device, "Finish the task")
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

The credential tool types a field by reference. The model does not need the password or a general text-entry action. Macro repair keeps the supplied agent's native selection and blocks extension and resource calls. Schema-3 macros can still use `vault.type_secret` with selected Core credentials. Set `mask_screens=True` and `mask_recordings=True` on the macro or its built-in agent to mask the agent’s view and macro-owned evidence. A borrowed screen recorder keeps its own mask setting, so pass `resources=[login]` and `mask=True` when creating it.

### External operators

See the [model-free operator](tests/demo/foreground_operator.py) and its
[offline Tasks tests](tests/unit/test_public_operator_example.py). The operator takes an app ID,
checks foreground focus before each launch and verifies the result. Passing `tools=[phone.tap]` to the example plugin leaves the launch action unavailable.

Declare `PLUGIN_API_VERSION = 1` in the entry module and register the class in `pyproject.toml`.

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_package.plugin:InventoryOperator"
```

Export a concrete `mobilerun.core.operator.Operator` subclass constructible with `tools=` alone. After installing the package, call `await ExternalOperator("inventory", tools=[service]).do(device, "Count items")` (import `ExternalOperator` from `mobilerun_agents`). It loads and constructs the plug-in once per wrapper and forwards the device, output type, step budget, and timeout. This package registers `agent` and `planning` in this group; `agent_macro` belongs only to `mobilerun.macro_handoff`.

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

The agent observes, selects, acts, and finishes. A planning run shares the same device, screen, and recorder with each child, but creates fresh executor memory for each subgoal. LLM executors remember recent turns and the latest action result. Native Chat Completions executors replay previous tool calls with matching receipts. Vision-enabled models can see the current live screen; model images are not stored in chat history or workflow state, or exported to traces. Full screen recording is a separate, explicit choice.

Each planner turn and executor action costs one step. Override the total with `PlanningOperator().do(device, goal, max_steps=...)`. If the planner takes the last step, it must call `complete` and report what blocked it if the goal is unfinished.

By default the agent uses framework action hooks without wrapping the core device. Set `record=False`, use `--no-record`, set `recording.enabled: false`, or set `MOBILERUN_AGENT_RECORDING_ENABLED=false` to opt out. An enclosing recording veto also applies. To borrow a recorder, enter it on the same device and pass it with `recorder=`. The caller still owns its lifetime.

| Recording | What the framework saves |
|---|---|
| `ActionRecording` (default) | Actions, replayable arguments, outcome and timing. Vault input uses references; other typed input may be recorded. No extra observations for recording. |
| `ScreenRecording` or `full_evidence=True` | Action evidence plus before/after fingerprints, screen data and screenshots when available. Masking has limits; see Secrets below. |
| Recording veto or opt-out | No recording for the run, including with a borrowed recorder. |

The framework writes `run.json`, `steps.jsonl`, and, for full recording, `screens/` under `<MOBILERUN_RUNS_DIR>/<run_id>/`. The agent adds `agent.json` with reasoning linked to step IDs; when recording masking is enabled, it omits free-form reasoning, plans and memory that could repeat raw screens. Published macros use `<MOBILERUN_MACRO_DIRECTORY>/<name>/vN.jsonl`. Actions-only macros replay without screen guards; repair needs a recorded after fingerprint. Treat run records, screenshots and macros as private device data.

Tools supplied through `tools=` appear with their arguments in `tool_call` recording rows, which macros omit.
Pass credential references as arguments. The built-in `complete` and memory tools produce no recording rows.
A caller's own `complete` records its message, `mask_recordings` leaves tool arguments visible, and
`full_evidence=True` also captures the screen before and after each supplied tool call.

Add the root `--debug` option, as in `mobilerun --debug agent run "Read the battery level" emulator-5554`, for selector choices, model-call diagnostics, run details and unexpected error tracebacks. Treat run data, screenshots and macros as private device data.

### Telemetry

Product telemetry sends task and run details, app visits and run outcomes through `mobilerun.telemetry`. See the [event and field reference](src/mobilerun_agents/agent/analytics/README.md). Set `DO_NOT_TRACK=1` to opt out of product telemetry. OpenTelemetry tracing has its own opt-in settings.

### Secrets

Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password fields and values of the selected credentials in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. Pass individual credentials through `tools=`. A borrowed screen recorder must cover the same objects that supply masking values. Mailboxes and their bound methods need no masking entry. Matching uses exact strings, so transformed or partial values may remain visible. Masking requires credential values in memory. For cloud or file credentials, use `DictCredentials` instead or turn off both masking options. Macros reject these credentials before replay if either option is enabled.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. Treat screen data and recordings as sensitive.

See [demo instructions](tests/demo/README.md), [contributing](CONTRIBUTING.md), and [MIT license](LICENSE).
Plugin entry-point modules declare `PLUGIN_API_VERSION = 1` for Mobilerun's loader.
