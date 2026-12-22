# Hosted task models

**Purpose:** Define hosted task options and vault references.

**What belongs here / what doesn't:** Task value types only; no SDK clients.

**Contents:**

- `tasks.py` — task submission options and vault references.

**Examples:** `options: OperatorTaskOptions = {"max_steps": 10}` limits a hosted task to ten steps.

**Depends on / used by:** Hosted operators and `CloudTasks`. Task history uses SDK models directly.
