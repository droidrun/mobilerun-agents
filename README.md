# Mobilerun Agents

Run model-guided tasks on Mobilerun devices.

## Quick start

```sh
mobilerun agent providers add openai
mobilerun agent profiles add luna --provider openai --model gpt-6-luna
mobilerun agent configure fast --selector luna
mobilerun agent run "Open Settings and read the Android version" DEVICE --local --setup fast
```

Set the provider API key in the environment or save it with `agent providers add`. Profiles name reusable models, including Jev (TypeSafe). Setups choose a selector or a planner and executor, with optional LLM delegation for Jev. See the [agent CLI guide](src/mobilerun_agents/cli/agent/README.md). Agent runs may send screen contents to a model and incur provider charges. Attaching to an existing cloud phone requires a cloud login, but does not prompt for approval by itself. If an operation requires approval (for example, resuming a cloud phone), the CLI prompts in a terminal and otherwise requires `--yes`. Use `--agent-config` for agent settings and `--config` for device settings.

## Hosted tasks

```sh
mobilerun agent run "Open Settings" --device DEVICE_ID --yes
mobilerun agent status TASK_ID
```

Hosted runs spend cloud task credits and return a task ID. Use `agent list`,
`agent trajectory TASK_ID`, or `agent stop TASK_ID`. In a terminal, pick cloud
or local unless you pass `--local` or a cloud-only option. Scripts default to
cloud. Use `agent plugins --check` to validate installed operator plugins.

Python callers can use `CloudAgentOperator(run).submit(...)` to submit,
`do(...)` to wait for a result, or `expect(...)` to verify a condition.
[`CloudTasks(run)`](src/mobilerun_agents/agent/operators/README.md#hosted-task-history) submits and manages hosted tasks. Both borrow an open `AsyncMobilerun`.

## Operators

Version 0.2 requires `mobilerun>=2.0.0,<2.1`, `mobilerun-core>=3.0.0,<3.1`, and `mobilerun-sdk>=6.8.0,<7`. Pass a core `AsyncDevice` to each operator call. The caller owns the device and any supplied resources.

```python
from mobilerun_agents import LocalAgentOperator, PlanningOperator
from mobilerun_core import AsyncMobilerun

async with AsyncMobilerun() as run:
    device = await run.devices.connect("emulator-5554", backend="local-android-adb")
    result = await LocalAgentOperator().do(device, "Read the battery level")

    # Requires a default planning setup.
    result = await PlanningOperator().do(device, "Find and report the app version")
```

Pass borrowed handles at construction. `LocalAgentOperator(resources=[mailbox])` uses the default `email` prefix. `LocalAgentOperator(resources={"work": mailbox})` uses `work` instead, so the model can distinguish it from another mailbox. The same applies to `PlanningOperator`; neither accepts per-call resources.

`AgentOperator` is the abstract base for agent implementations. Use `LocalAgentOperator` for direct execution. To expose tools for a custom resource type, pass `registry=ToolRegistry.default().with_tools(Inventory, InventoryTools)`. See [resource tools](src/mobilerun_agents/agent/tools/resources/README.md) for adapter and entry point contracts. Remove the old `recording` section from `agents.yaml`; the add-on no longer writes run artifacts.

### External operators

To plug in your own operator, register it in your package's `pyproject.toml`:

```toml
[project.entry-points."mobilerun.operators"]
inventory = "my_package.plugin:InventoryOperator"
```

Export a concrete `mobilerun_core.Operator` subclass constructible with `resources=` and `registry=`. After installing the package, call `await ExternalOperator("inventory", resources=[service]).do(device, "Count items")` (import `ExternalOperator` from `mobilerun_agents`). It loads and constructs the plug-in once per wrapper and forwards the device, output type, step budget, and timeout. Core plug-ins receive raw handles; `agent` and `planning` also preserve named bindings.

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

## Live state and diagnostics

The agent observes, selects, acts, and finishes. A planning run shares the same device, screen, and resources with each child, but creates fresh executor memory for each subgoal. LLM executors remember recent text turns and the latest action result. Vision-enabled models can see the current live screen; model images are not stored in chat history or workflow state, or exported to traces.

Each planner turn and executor action costs one step. Override the total with `PlanningOperator().do(device, goal, max_steps=...)`. If the planner takes the last step, it must call `complete` and report what blocked it if the goal is unfinished.

Use `mobilerun --debug agent run --local …` for selector choices, model-call diagnostics, and tracebacks.

### Telemetry

Product telemetry sends `run_started` (including the raw task goal and settings), `app_visited`, and `run_finished` via `mobilerun.telemetry`. Set `DO_NOT_TRACK=1` to opt out. This does not control opt-in OpenTelemetry tracing.

### Secrets

Use `mask_screens=True` or `--mask` to mask model input. Password and held vault values in UI text are replaced with `***`, and their screenshot regions are blacked out. Pass credential handles as resources. Exact-string matching does not cover transformed or partial values. A cloud vault supplies only values fetched in its session.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. Treat screen data as sensitive.

See [demo instructions](tests/demos/README.md), [contributing](CONTRIBUTING.md), and [MIT license](LICENSE).
Plugin entry-point modules declare `PLUGIN_API_VERSION = 1` for Mobilerun's loader.
