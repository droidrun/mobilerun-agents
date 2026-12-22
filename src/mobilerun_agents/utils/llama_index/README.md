# LlamaIndex utilities

**Purpose:** Convert prompt messages and read workflow memory using LlamaIndex.

**What belongs here / what doesn't:** LlamaIndex-specific message conversion and reads live here; shared prompt data lives in [agent models](../../models/agent/README.md).

**Contents:**
| File | Role |
| --- | --- |
| `messages.py` | Convert prompt messages and supported content blocks to LlamaIndex chat messages. |
| `memory.py` | Read chat history and render memory blocks from workflow state. |

**Examples:** `chat_messages(messages)` converts shared prompt data for LlamaIndex.

**Depends on / used by:** [Planning](../../agent/planner/README.md) and [action selection](../../agent/action_selector/README.md) use the LlamaIndex integrations.
