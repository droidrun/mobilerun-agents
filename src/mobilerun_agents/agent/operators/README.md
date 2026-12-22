# Operators

## Connect your operator to the agent CLI

Install a distribution registering a concrete core `Operator` subclass:

Register `inventory = "my_agent.operator:InventoryOperator"` under the
Mobilerun `operators` entry-point group in `pyproject.toml`.

The entry module must declare `PLUGIN_API_VERSION = 1`. The class must accept
`resources=` and `registry=`, plus `run` for cloud plugins, and implement `do()` and `expect()`. The plugin owns resource preflight. Then run:

```bash
mobilerun agent plugins --check
mobilerun agent run --local --operator inventory "Open inventory"
```

The CLI loads the selected class and constructs it with `resources=()` and `registry=None`.
`--operator` cannot be combined with `--setup`, `--vision`, or `--mask` (including configured masking). The plugin owns these behaviors.
Python callers can use `ExternalOperator("inventory", resources=[resource])`
from `mobilerun_agents.agent.operators` and call `do(device, goal)`. It loads
the plugin lazily and delegates to one instance. Plugin code can use models
or incur costs; inspect and trust it before running.

**Purpose:** Execute a device instruction through a built-in workflow or an installed operator, and manage hosted tasks.

**What belongs here / what doesn't:** Built-in operators load configuration and consume events. Hosted task submission, history and control live here. Workflow steps and tool dispatch stay in `workflows/`; signed screenshot downloads stay in [`clients/cloud/`](../../clients/cloud/README.md). External operators own their execution and don't use the built-in consumers.

The workflow streams live data. The add-on does not persist run artifacts. Direct and planning operators borrow an `AsyncDevice` per call. Pass [resource grants](../tools/resources/README.md) at construction. `[mailbox]` uses the `email` prefix and exposes all allowed operations. `[mailbox.wait_for_otp]` grants just the code wait; `{"work": mailbox.wait_for_otp}` names that grant explicitly. Local operators borrow the handles; callers close them. Hosted operators accept only `CloudCredentials` handles as vault references, not bound methods. Use `do()` for instructions and `expect()` for verification. `mask_screens=True` masks model input.

`CloudAgentOperator.do(..., timeout=seconds)` waits for the hosted task until the deadline, then attempts to stop the task it submitted and raises `TimeoutError`. The task ID is attached to the exception when known. A failed stop does not replace the timeout; check the dashboard if the warning says the stop could not be confirmed. If submission times out before an ID is returned, the task may still have started.

Hosted task submission disables SDK retries. If you inject an SDK client into
`AsyncMobilerun`, set `follow_redirects=False` on its HTTP client for
single-attempt creates. Otherwise a 307 or 308 can resend the submission POST.
Core uses the client you supply without changing or closing it.

When masking is enabled, screenshots are withheld if the tree is unavailable or a sensitive region has unusable bounds. The tree and screenshot are separate device reads, so other sensitive content can still appear. Raw tap targets (for example `snapshot.element(i).text`) are not masked. See [Secrets](../../../../README.md#secrets).

**Contents:**
- `__init__.py` — public operator exports.
- `local.py` — shared device and resource preflight for the built-in operators.
- `agent.py` — abstract `AgentOperator`, shared resource setup and structured expectations.
- `cloud.py` — `CloudAgentOperator` submits hosted tasks and waits for typed results, including the reported step count.
- `cloud_tasks.py` — `CloudTasks` submits, lists, retrieves, stops and streams hosted tasks, and reads their trajectories and screenshot URLs.
- `local_agent.py` — `LocalAgentOperator` for direct action selection.
- `planning.py` — `PlanningOperator` starts `PlanningWorkflow` with a planner and executor, or uses the default planning setup when either is not supplied.
- `external.py` — `ExternalOperator` lazily loads one named operator entry point exporting a concrete base `Operator` subclass. It forwards `do()` to the same plugin instance, which validates the device pairing and returns its result unchanged.
- [`models/operators/`](../../models/operators/README.md) — operator contracts.
- [`helpers/`](helpers/README.md) — workflow execution for local operators.
- [Shared plugin loading](../../utils/operators/README.md) — used by external operators and the CLI.

**Examples:**

Use the configured planner and executor to split a goal into steps. This can use LLM tokens.

```python
from mobilerun_agents import PlanningOperator

result = await PlanningOperator().do(device, "Count unread messages", max_steps=20)
```

### Hosted task history

```python
from mobilerun_agents.agent.operators import CloudTasks

tasks = CloudTasks(run)
async for task in tasks.list(limit=10):
    print(task.id, task.status)
task = await tasks.get("task-id")
```

`CloudTasks` borrows an open `AsyncMobilerun`. Listing fetches pages as needed;
listed and retrieved tasks are SDK models, including `task`, `status` and
`terminal`. SDK status errors reach callers unchanged. `submit()` incurs task
charges. If the submission response is lost or has no task ID, check task
history before retrying.

**Depends on / used by:** Built on the base `Operator` contract and agent workflows; used by Python callers and the CLI.
