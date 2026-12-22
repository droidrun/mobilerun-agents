# Memory models

**Purpose:** Describe the data and options supplied to memory plugins.

**What belongs here / what doesn't:** Extension contracts and block options live here. Block implementations and rendering live in the memory service.

**Contents:**

- `blocks.py` — factory and build-time context for state blocks.
- `options.py` — typed options for built-in blocks.
- `tool_provider.py` — protocol for blocks that contribute tools.

**Examples:** A block factory receives `BlockContext` and returns a memory block.

**Depends on / used by:** Memory plugins, memory assembly and operator setup.
