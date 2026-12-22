# Local agent authentication

**Purpose:** Manage local model provider keys.

**What belongs here / what doesn't:** Local key commands, not cloud account login.

**Contents:**

| File | Role |
| --- | --- |
| `__init__.py` | Register the auth group. |
| `set_key.py` | Save a key from a hidden prompt. |
| `status.py` | Show credential sources, never values. |
| `logout.py` | Remove a saved key. |

**Examples:**

```sh
mobilerun agent auth set-key openai
mobilerun agent auth status
mobilerun agent auth logout openai
```

**Depends on / used by:** The [agent CLI](../README.md) and its local credential store.
