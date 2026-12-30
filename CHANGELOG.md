# Changelog

## 0.2.5

- Keep earlier messages of a run unchanged, so providers can bill repeated input from their cache.
- Keep noted facts on long runs: when the history is full, older screens are dropped first.
- Tell models to scroll before tapping off-screen elements and name a rejected element index in the retry hint.
- Wait longer for CAPTCHA checks that clear by themselves before asking for help.
- The LLM executor puts live memory into the newest user message and ignores `memory.insert_method`.

## 0.2.4

- Give models actionable retry instructions and report executor repair exhaustion in plain language.
- Replay earlier actions as real tool calls on native Chat Completions, so models keep calling tools instead of writing them as text.
- Add more details about failed runs to usage telemetry. Set `DO_NOT_TRACK=1` to opt out.

## 0.2.3

- Let interactive `agent run` sessions ask you to solve a CAPTCHA on the phone.
- Add `request_user_action(ask)` to pause a run while a person solves a CAPTCHA on the phone.
- Let tools end a run with `StopRun` and require a separate response with `@tool(alone=True)`.

## 0.2.2

- Stream live run events to a host callback with `on_event=` on `MobilerunAgent` and `PlanningOperator`.
- Replaces 0.3.0, which has the same code and was withdrawn.

## 0.2.1

- Keep recent tool results and failures visible to the executor after the next step so it can reuse them later in the run.

## 0.2.0

- Require Framework 2.0. Pass Core credential handles in `tools=[login]` on agents and macros. Existing schema-3 `vault.type_secret` rows replay with selected Core credentials.
- Replace `extensions=` with `tools=` in operator calls and plugin constructors. Use `@tool` from `mobilerun.core.extensions` in place of `@function`.
- Rename `with_masking(screen_extensions=...)` to `with_masking(screen_resources=...)`. A macro handoff with credentials requires a built-in agent even when replay records only actions.
- Preserve all other recording settings, including `mask_recordings`, when `MOBILERUN_AGENT_RECORDING_ENABLED` overrides `recording.enabled`.

- Give decision models choices for domain tools and for your own functions with only optional free-form parameters.

- Add `MobilerunAgent` with one `tools=` list for functions and domain selections, runnable directly or through `Tasks`.

- Accept plain async functions with docstrings in `tools=` and validate them when constructing the operator.

- Record tools passed through `tools=` as `tool_call` rows with their arguments and omit those rows from macros.
  Pass credential references as arguments. The built-in `complete` and memory tools produce no recording rows.

- Remove `MacroAgentOperator(indexed_tap_approval=...)` and `mobilerun_agents.agent.approval`. Macro repair needs no grant; drop the argument.

- Known limit: verification codes appear in run data.

- Remove the add-on's `sensitive_parameters` tool option. Local tool inputs and device actions use the standard recording behavior.

- Track workflow completion and abstention in `TerminalStatus`. Operators return the framework's typed `ExecutionResult` with the answer, validated output, step count, and recording path when available.
- Persist the framework's `ScreenView` in each step. Keep the native observation and model screenshots outside workflow state; use the active observation for indexed taps and coordinate grounding.
- Reuse core's `Action` for candidate and history data, `DeviceDescriptor` for device identity and backend metadata, and `InstalledApp` for app IDs and labels.
- The Framework starts installed operators through `mobilerun agent run` and prints the answer, step count, and recording path when available. This add-on supplies the default `agent` operator and its options. `--config` selects device settings; `--agent-config` selects agent settings. `agent run` executes without per-action approval, within its configured tools and extensions and, for a cloud phone, the permissions of its scoped API key. Commands such as `device cloud resume` handle their own confirmation.
- Report actionable setup and profile errors and keep raw configuration values out of validation messages.
- Enforce framework device grants for explicitly selected actions, including proxy application, and block sends through selected domain handles.
- Move `mobilerun agent task trajectory` to the framework's `mobilerun task trajectory` command.
- Declare Mobilerun plugin API version 1 in add-on entry-point modules.
- Give LLM executors text-only chat history for accepted selections. The default memory budget is now 50,000 tokens, with 70% for chat history and a lower effective budget for models with smaller context windows. Keep `last_step` for action feedback; the older `history` block is opt-in.
- Record vault references in schema-3 agent recordings and macros. Re-record older macros before replay. Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence (`--full-evidence` on `agent run`). Each replaces password and held vault values in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting.
- Send usage events, including raw task goals, through the framework's telemetry module. Use `DO_NOT_TRACK=1` instead of `analytics.enabled` or `MOBILERUN_TELEMETRY_ENABLED`. OpenTelemetry tracing remains opt-in and separate.
- Restore executor warnings about repeated actions, unchanged screens, and screen revisits without re-enabling older action history. Report the specific reason when a progress guard stops the run. Custom `memory.executor.blocks` lists must include `progress` (or `history`) to get these warnings.

### Removed

- `mobilerun macro-agent replay`. Use `mobilerun macro replay --on-mismatch agent inbox emulator-5554` to replay the `inbox` macro with agent recovery.
