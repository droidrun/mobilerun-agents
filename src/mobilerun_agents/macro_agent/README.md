# Agent-assisted macro replay

**Purpose:** Replay a macro using the base `MacroPlayer`. On a mismatch, an agent takes
over on the same caller-owned core `Device` to reach only that step's recorded after
screen. Replay checks the screen independently, then resumes at the next
original step. Replay and the repair agent share any supplied step limit and
deadline; a failed action that may have dispatched also uses a step.

**What belongs here / what doesn't:** This add-on owns recovery and splicing;
base owns deterministic playback, the run format, and version publication.

**Contents:**

| File | Purpose |
| --- | --- |
| `__init__.py` | Public `MacroAgentOperator` export |
| `handoff.py` | Configure agent recovery for the Framework CLI |
| `operator.py` | Replay, guarded repair, and publication |
| `paths.py` | Extract the publication name and version from the selected file |

**Examples:**

```python
result = await MacroAgentOperator(tools=()).do(device, "inbox", max_steps=30, timeout=90)
```

With a local Android emulator running at `emulator-5554`, the Framework
selects the latest numeric version of the recorded macro `inbox`:

```sh
mobilerun macro replay --on-mismatch agent inbox emulator-5554
```
Use a folder for its latest version or `./macros/inbox/v3.jsonl` to pin a file.
Use `--dry-run` to inspect the selected actions without a device or model.
Live repair can consume LLM tokens; known SMS actions require confirmation
before dispatch in the CLI. Pass `--yes` to confirm non-interactively. The default repair
agent uses only native actions, subject to the selector and `tools.exclude`.
Agent repair and output extraction block decorated extension tools, including
aliases and nested calls.
Supply extensions in `tools=` for authored replay. A supplied repair agent keeps its native selection. For example, `agent=MobilerunAgent(tools=[login], native_names={"tap"})` allows taps during repair while credential calls remain blocked.
Assisted replay checks the entire file for credential and argument safety before
dispatching any action, even when a subset is requested. Macros recorded with an
older Mobilerun must be re-recorded; there is no conversion. Handoff refuses after
possibly sensitive input or when the live screen cannot be checked safely.
If replay reaches a step whose extension was not supplied, replay fails at that
step with the missing-extension error without invoking the agent.
If the player refuses handoff during a step, replay returns a failed result
without invoking the agent. Whole-file preflight errors still raise.

After a full successful replay with a safe repair, the builder publishes a new
version under the configured macro directory. It keeps unaffected source steps,
replaces the failed step with successful repair actions, and never overwrites a
version. Publication requires guarded repair rows and, for post-action recovery,
evidence that the replacement starts from the original precondition. Otherwise
replay can recover without publishing. A partial replay never publishes.
Actions-only macros replay without screen guards, but repair is refused without
a recorded after fingerprint. Repair refuses if recording is disabled by agent
config, `MOBILERUN_AGENT_RECORDING_ENABLED`, `record=False`, or an enclosing
recording veto. It also refuses after dispatch of an unclassified extension call.

An operator-owned replay recording uses full capture if any selected step has an after fingerprint, actions-only capture
otherwise. Pass an already-entered `recorder=` on the same phone to reuse it at
its original capture level; the operator does not finalize or detach it. A new
run records native attempts and, on failure, the source and original failed step
index. Each attempted extension invocation gets one audit row with its canonical
tool name and replayable arguments instead of separate rows for its native actions.
Credential rows record the vault reference, not the value typed.
Both outputs are raw by default. Use `mask_screens=True` / `--mask` for model input and `mask_recordings=True` / `--mask-recording` for operator-owned full evidence. Each replaces password fields and values of the selected credentials in its UI tree text, descriptions and hints with `***` and blacks out their screenshot areas. Borrowed recordings keep their own `ScreenRecording(mask=...)` setting. With masking enabled, missing trees or unusable sensitive bounds cause screenshots to be withheld. See [masking limits](../../../README.md#secrets). A custom operator cannot take over a handoff with credentials or a handoff with agent masking enabled.
Preflight and before-screen guard failures produce no attempt row; a denied
invocation produces one failed row without running the extension. A mismatch
after a credential dispatch refuses agent repair, and output extraction is also
disabled. A dispatched attempt (`action` or `after`) counts toward the step limit;
a before-guard refusal does not.
Built-in direct and planning agents, including a caller-supplied `agent=`, borrow
the active replay recorder only for the handoff. An injected agent is trusted
host code with direct access to services.

Set `macro_file` at construction to pass a separate goal to `do` for
optional structured output extraction after replay. That goal is not used for
step repair.

Macro repair keeps the supplied agent's native selection and blocks extension and resource calls. Schema-3 macros can still use `vault.type_secret` with selected Core credentials. Set `mask_screens=True` and `mask_recordings=True` on the macro or its built-in agent to mask the agent's view and macro-owned evidence. A borrowed screen recorder keeps its own mask setting, so pass `resources=[login]` and `mask=True` when creating it.

**Depends on / used by:** Python callers and the CLI use this operator. See
[agent operators](../agent/operators/README.md) for execution and recording policy.
