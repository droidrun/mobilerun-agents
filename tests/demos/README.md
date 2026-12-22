# Agent demos

Each demo is a plain script. Edit its `# --- Change these ---` constants, then run it from the repository root with `python tests/demos/FILE`. Install the agents package first. Configure model credentials through environment variables or `mobilerun agent providers add PROVIDER`.

Device and agent demos can change a phone's screen and send screen contents to model providers. Use a test device without private data. Paid demos require setting `CONFIRM_CHARGES = True`; review provider and cloud charges first. Scripts close connections they create, but do not delete resources supplied by ID.

| File | What it shows | Needs | Cost |
| --- | --- | --- | --- |
| [`local_agent_demo.py`](local_agent_demo.py) | Local `do`, `expect`, step counts and vision modes | Local device, OpenAI key | Model calls may incur charges |
| [`setups_demo.py`](setups_demo.py) | LLM, Jev, delegation and planner/executor arrangements | Local device and provider keys for the chosen setup | Model calls may incur charges |
| [`structured_output_demo.py`](structured_output_demo.py) | Validate agent output against a Pydantic model | Local device and configured local model | Model calls may incur charges |
| [`custom_tool_demo.py`](custom_tool_demo.py) | Register a run-local tool with injected workflow context | Local device and configured local model | Model calls may incur charges |
| [`cloud_agent_demo.py`](cloud_agent_demo.py) | Submit, perform and check hosted agent tasks | Mobilerun login and existing cloud phone ID | Hosted tasks incur charges |
| [`cloud_tasks_demo.py`](cloud_tasks_demo.py) | Iterate task history lazily, inspect SDK task results and trajectories; optionally submit and stop a new task | Mobilerun login and existing task ID; cloud phone ID for the optional task | Reads are free; optional task incurs charges |
| [`resources_demo.py`](resources_demo.py) | Grant just the mailbox OTP wait, plus whole credential and phone-number handles | Mobilerun login, existing resource IDs, device and configured local model | Model and connected cloud resource charges may apply |
| [`custom_resources_demo.py`](custom_resources_demo.py) | Register a custom resource interface and grant one method | Local inventory file, device and configured local model | Model calls may incur charges |
| [`operator_plugin_demo.py`](operator_plugin_demo.py) | Implement and register an operator plugin | Device and configured local model | Model calls may incur charges |
| [`cli_demo.py`](cli_demo.py) | Inspect help, profiles, setups, plugins and hosted task history | Mobilerun CLI; cloud login for optional history | Free read-only commands |

For offline checks that never run the demos:

```bash
.venv/bin/python -m pytest tests/unit/demos/test_demos_static.py -q
```
