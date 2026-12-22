# Agent CLI

**Purpose:** Set up and run mobile agents.

**What belongs here / what doesn't:** Click commands and terminal prompts belong here. Credential storage, model construction and workflow execution do not.

**Contents:**

| File | Role |
| --- | --- |
| `__init__.py` | Export the agent group. |
| `group.py` | Register commands. |
| `run.py` | Submit a hosted task or run the local agent. |
| `list.py`, `status.py`, `trajectory.py`, `stop.py` | Inspect and stop hosted tasks. |
| `plugins.py` | List or validate operator plugins. |
| `providers.py`, `profiles.py`, `configure.py` | Configure the local agent. |
| [`auth/`](auth/README.md) | Save, inspect or remove local provider keys. |
| [`helpers/`](helpers/README.md) | Share prompt, configuration, and error handling. |

**Examples:**

## Run and follow a hosted task

```sh
mobilerun agent run "Open Settings" --device DEVICE_ID --yes
mobilerun agent status TASK_ID --json
mobilerun agent list
mobilerun agent trajectory TASK_ID --out screenshots
mobilerun agent stop TASK_ID --yes
mobilerun agent plugins --check
```

Hosted runs spend cloud task credits and return a task ID. In a terminal, pick
cloud or local unless you pass `--local` or a cloud-only option. Scripts use
cloud by default and need `--yes` to submit. Task history is cloud-only.

Both modes accept `DEVICE` or `--device`, `--steps`, and `--vision off|on|only`.
Cloud treats `only` as `on`; omit `--vision` to use the backend default.
Both accept `--yes`/`-y` and `--json`; only cloud asks for task credit approval.
Only cloud accepts `--model`, `--reasoning`/`--no-reasoning`, `--timeout`, and
`--base-url`. Only local accepts `--setup`, `--operator`, `--mask`, and
`--agent-config`.

## Local provider credentials

```sh
mobilerun agent providers add openai
mobilerun agent providers add openrouter
mobilerun agent providers list
mobilerun agent providers remove openai
```

`add` accepts a pasted key in a terminal or a piped key with `--api-key-stdin`. OpenRouter also offers browser sign-in. An environment key takes precedence over a saved key. `list` shows the source, never the value. `remove` deletes only the saved key: it does not unset environment variables, revoke the key, or remove profiles.

## Profiles and setups

```sh
mobilerun agent profiles add luna --provider openai --model gpt-6-luna --reasoning low
mobilerun agent profiles add sol --provider openai --model gpt-6.1-sol --reasoning high
mobilerun agent profiles add jev-on --provider typesafe --vision on --min-confidence 0.7
mobilerun agent profiles list
mobilerun agent configure fast --selector luna
mobilerun agent configure deep --planner sol --executor jev-on --delegate luna
mobilerun agent configure show deep
mobilerun agent configure default fast
mobilerun agent configure default --unset
mobilerun agent run "Open Settings" DEVICE --local --setup deep --vision off
mobilerun agent run "Open Settings" DEVICE --local --operator custom
mobilerun agent configure remove deep
mobilerun agent profiles remove jev-on
```

LLM profiles require `--model` and can specify a credential-free `--base-url`. Model-ID validation for OpenAI and Anthropic is offline. Decision model profiles (currently TypeSafe/Jev) don't take a model ID or reasoning setting. To use Jev, set `TYPESAFE_API_KEY` or save a key with `agent providers add typesafe`. Only a decision model selector or executor can have a delegate. The planner and delegate must be LLM profiles.

In a terminal, `agent` opens a menu. Use `configure [NAME]` to build a straight or planning setup. **Done** saves your choices; **Cancel** writes nothing. Use `configure default --unset` to clear the default. `run --local --setup NAME` selects a setup for one run. Without a default, the local agent uses the first LLM profile or falls back to available credentials.


Profiles referenced by any setup cannot be removed until those setups are updated or removed.

`run --local` resolves a missing goal before connecting to the device. Use `--device DEVICE` to omit the goal. `--config` selects
device settings; `--agent-config` selects agent settings. Local runs can incur
model provider charges, but do not spend cloud task credits. Connecting to a
cloud phone still requires a cloud login. `--json` outputs the execution result.

**Depends on / used by:** Uses base CLI prompts and device selection, provider credentials, model metadata and agent configuration. Base loads it through a CLI entry point.
