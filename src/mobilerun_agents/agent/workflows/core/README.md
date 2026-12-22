# Shared run contracts

**Purpose:** Bind live screen evidence below the workflow steps.

**What belongs here / what doesn't:** Keep observation handling here. State records live under `models/workflows/`, shared functions under root `utils/`, and workflow steps in the parent folder.

**Contents:**

- `__init__.py` — package entry.
- [`snapshot/`](snapshot/README.md) — stores the sanitized `ScreenView` in a `StepSnapshot` and keeps live screen evidence in the run-local `StepScreen`. Step comparison checks screen content before falling back to structural fingerprints and returns `None` when there is no content change and either fingerprint is unavailable.
- [Workflow models](../../../models/workflows/README.md) — action targets, run state and results. `ActionRecord` stores the evidence-safe core `Action`, the pre-action projection, selection thoughts and `screen_changed` for memory and guards.
- [Screen utilities](../../../utils/screen/README.md) — describe action targets against their pre-action UI without editable values.
- [Progress utilities](../../../utils/progress/README.md) — count repeated targets, unchanged steps, and revisited screens.

**Examples:** `snapshot = await step_screen.observe()` captures one observation for selectors and workflow state.

**Depends on / used by:** Workflows and operators use the live observation binding.
