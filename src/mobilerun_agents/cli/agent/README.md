# Agent CLI

**Purpose:** Set up and run mobile agents.

**What belongs here / what doesn't:** Click commands and terminal prompts belong here. Credential storage, model construction and workflow execution do not.

**Contents:** `__init__.py` exports the command group. `group.py` registers commands; `providers.py`, `profiles.py` and `configure.py` manage configuration; `configuration.py` provides shared prompt and persistence helpers; `adapter.py` supplies the default operator and its options to the Framework’s `mobilerun agent run`.

**Examples:**

Agent runs may send screen contents to a model and incur provider charges.
Use a test phone without private data. Cloud phone time can also cost money.

## Provider credentials

```sh
mobilerun agent providers add openai
mobilerun agent providers add openrouter
mobilerun agent providers list
mobilerun agent providers remove openai
```

`add` accepts a pasted key in a terminal or a piped key with `--api-key-stdin`. OpenRouter also offers browser sign-in. An environment key takes precedence over a saved key. `list` shows the source, never the value. `remove` deletes only the saved key: it does not unset environment variables, revoke the key, or remove profiles.

## CAPTCHA prompts

In an interactive terminal, the built-in direct and planning modes of
`mobilerun agent run` can ask you to solve a CAPTCHA on the phone. After solving it, press Enter to accept
the default Yes and resume the same run. Choose No to exit with status 1.
Runs without a terminal and runs with `--operator` do not add this tool.

## Profiles and setups

For the example below, have OpenAI and TypeSafe keys ready and start a local Android emulator at `emulator-5554`.

```sh
mobilerun agent providers add openai
mobilerun agent providers add typesafe
mobilerun agent profiles add luna --provider openai --model gpt-6-luna --reasoning low
mobilerun agent profiles add sol --provider openai --model gpt-6.1-sol --reasoning high
mobilerun agent profiles add jev-on --provider typesafe --vision on --min-confidence 0.7
mobilerun agent profiles list
mobilerun agent configure fast --selector luna
mobilerun agent configure deep --planner sol --executor jev-on --delegate luna
mobilerun agent configure show deep
mobilerun agent configure default fast
mobilerun agent configure default --unset
mobilerun agent run "Open Settings" emulator-5554 --setup deep --vision off
mobilerun agent configure remove deep
mobilerun agent profiles remove jev-on
```

LLM profiles require `--model` and can specify a credential-free `--base-url`. Model-ID validation for OpenAI and Anthropic is offline. Decision model profiles (currently TypeSafe/Jev) don't take a model ID or reasoning setting. To use Jev, set `TYPESAFE_API_KEY` or save a key with `agent providers add typesafe`. Only a decision model selector or executor can have a delegate. The planner and delegate must be LLM profiles.

In a terminal, `mobilerun agent` opens the Framework’s run menu. Use `mobilerun agent providers`, `mobilerun agent profiles`, or `mobilerun agent configure` to open a setup menu directly. The `providers` and `profiles` submenus offer add, list and remove. In `configure [NAME]`, choose **Straight** or **Manager + executor**, then pick profiles for the roles. The menu asks about delegation only if the selected action profile is a decision model. Choose a name and whether to make it the default; **None (no default)** clears the current default. **Done** saves both choices; **Cancel** or Esc writes nothing. `configure default` lets you choose a named setup or **None (no default)**, while `configure default --unset` clears it directly. `run --setup NAME` chooses a setup for one run, and `--vision off|on|only` overrides its action selector and delegate for that run. Without a default setup, runs use a straight agent with the first LLM profile, or a credential-based fallback if there are no LLM profiles.

`run --no-record` skips saving the run's recording, including screenshots and debug memory files. Console output still works. This flag overrides both `MOBILERUN_AGENT_RECORDING_ENABLED` and `recording.enabled` in [the YAML schema](../../config/README.md).

Profiles referenced by any setup cannot be removed until those setups are updated or removed.

`mobilerun task trajectory TASK_ID` retrieves an existing cloud task's trajectory without authorizing commerce. Add `--out DIR` to download its screenshots. Use `mobilerun task` for status and stop.

`run` selects and connects to the device before asking for a missing goal or validating the agent setup. Use `--device DEVICE` to specify a target when you omit the goal. `--config` selects the framework's device settings file; `--agent-config` selects a separate agent settings file. `agent run` executes without per-action approval, within its configured tools and extensions and, for a cloud phone, the permissions of its scoped API key. Commands such as `device cloud resume` and `mobilerun task stop TASK_ID` handle their own confirmation.

**Depends on / used by:** The Framework selects the device and prints the result. It loads the agent adapter and setup commands through entry points.
