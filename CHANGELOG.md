# Changelog

## 0.2.0

- Require Mobilerun `>=2.0.0,<2.1`, Core `>=3.0.0,<3.1`, and SDK `>=6.8.0,<7`.
- Replace `AgentOperator(extensions=[mailbox])` with `LocalAgentOperator(resources=[mailbox])`; likewise for planning and external operators. A raw mailbox defaults to `email`. Preserve a custom tool prefix with `LocalAgentOperator(resources={"mailbox": mailbox})`.
- For local agents, pass `resources=[mailbox.wait_for_otp]` to grant only the code wait, or `[mailbox]` for all allowed mailbox operations. Named mappings also accept bound methods. Hosted operators continue to accept vault references only.
- Custom resource registrations keep their prefix and optional public `context()`. Move `ResourceTools.tools()` declarations to typed public async methods on the registered `Resource` class. Drop the manual schemas; the operator injects `AsyncDevice` parameters.
- Rename `email.wait_for_code` to `email.wait_for_otp` (`email__wait_for_code` → `email__wait_for_otp` for model-facing names). The same suffix change applies to named mailboxes and tool exclusions. Remove `proxy.clear` (`proxy__clear`); hosts can call `device.clear_proxy()` directly. `proxy.status` now returns cached account status, not device routing status.
- Code waits and SMS history no longer expose the non-scalar `after` argument. Email and SMS history now return metadata only, without subjects, previews, or message bodies.
- `AgentOperator` is abstract; use `LocalAgentOperator` for local runs. Operator plugins must accept both `resources=` and `registry=`.
- Replace `ToolRegistry.from_tools()` with `RunToolDispatcher.from_tools()`, and use `.with_local_tools()` instead of `.with_tools()` on run-local registries.
- Remove local recording and macro replay, including the recorder arguments, recording flags and settings, persisted agent evidence, and macro CLI/entry points. Model-input masking (`mask_screens` / `--mask`) stays.
- Use `mobilerun agent` for hosted runs and task history. Pass `agent run --local` to use your own model key.
- Hosted `CloudAgentOperator.do()` attempts to stop its submitted task when its wait deadline expires and raises `TimeoutError` with the task ID when known.
- Import `CloudTasks` from `mobilerun_agents.agent.operators` (or `mobilerun_agents`). It returns SDK task models: use `task` instead of `OperatorTask.instruction` and `status` instead of `OperatorTask.state`. Consume `CloudTasks.list()` with `async for` instead of `await`. CLI JSON keys are unchanged.

- Known limit: verification codes appear in live workflow state and can reach model history.
- Remove the add-on's `sensitive_parameters` tool option.
- Track workflow completion and abstention in `TerminalStatus`. Operators return Core's typed `ExecutionResult` with the answer, validated output, and step count.
- Persist the framework's `ScreenView` in each step. Keep the native observation and model screenshots outside workflow state; use the active observation for indexed taps and coordinate grounding.
- Reuse core's `Action` for candidate and history data, `DeviceDescriptor` for device identity and backend metadata, and `InstalledApp` for app IDs and labels.
- Use the framework's `device_command` for `agent run`. `--config` selects device settings; `--agent-config` selects agent settings. Attaching to an existing cloud phone requires login but not separate consent. Core operations that require approval prompt interactively or require `--yes` in non-interactive runs.
- Declare Mobilerun plugin API version 1 in add-on entry-point modules.
- Give LLM executors text-only chat history for accepted selections. The default memory budget is now 50,000 tokens, with 70% for chat history and a lower effective budget for models with smaller context windows. Keep `last_step` for action feedback; the older `history` block is opt-in.
- Send usage events, including raw task goals, through the framework's telemetry module. Use `DO_NOT_TRACK=1` instead of `analytics.enabled` or `MOBILERUN_TELEMETRY_ENABLED`. OpenTelemetry tracing remains opt-in and separate.
- Restore executor warnings about repeated actions, unchanged screens, and screen revisits without re-enabling older action history. Report the specific reason when a progress guard stops the run. Custom `memory.executor.blocks` lists must include `progress` (or `history`) to get these warnings.
