# Run analytics and tracing

**Purpose:** Record allowlisted run metrics and optional LLM traces without making them part of the action loop.

**What belongs here / what doesn't:** Collect observations and final counts here. Device commands and local diagnostic artifacts belong elsewhere.

**Contents:**

- `__init__.py` — package entry.
- `consumer.py` — `RunAnalytics` and product events.
- `tracing.py` — scopes OpenInference tracing to one run.
- [`traces/`](traces/README.md) — pipeline construction, sampling and span privacy.

**Examples:** A run that observes an app and completes emits `run_started`, `app_visited` and `run_finished`. An exception during setup emits `run_setup_failed`.

**Depends on / used by:** Run consumers use this module to report product telemetry through `mobilerun.telemetry`.

## Product telemetry events

| Event | Fields supplied by the add-on |
| --- | --- |
| `run_started` | `run_id`, `agents_version`, `goal_length`, `platform`, `backend`, `llms`, `tools`, `other_tools_count`, `max_steps`, `timeout`, `vision`, `reasoning`, `enable_tracing`, `custom_prompts` |
| `app_visited` | `run_id`, `agents_version`, `package_name`, `activity_name`, `step_number` |
| `run_finished` | `run_id`, `agents_version`, `duration_seconds`, `success`, `steps`, `reason`, `error`, `unique_packages_count`, `unique_activities_count` |
| `run_setup_failed` | `agents_version`, `error` |

- `agents_version` is the installed add-on version. `goal_length` counts task characters. `platform` is `android`, `ios` or `unknown`. `backend` is the backend kind reported by the device facts, or null when absent.
- `tools` is the sorted, comma-separated list of offered names from the framework's native actions and `complete`. `other_tools_count` counts the remaining offers.
- `llms` contains adapter class labels for `manager`, `executor`, `fast_agent` and `app_opener`. `vision` contains flags for `manager`, `executor` and `fast_agent`. `reasoning` indicates planning mode. `custom_prompts` marks changed prompt fields with the value `custom`.
- `app_visited` reports app package and activity names when the observed package or activity changes.
- `duration_seconds` uses a monotonic clock and is rounded to three decimal places before the telemetry flush. The possible terminal reasons are `complete`, `max_steps`, `stuck`, `cycle`, `abstained`, `repair_attempts`, `output_attempts`, `output_validation`, `error` and `unknown`.
- `error` is an exception class name or, on a finished run without an exception, null. A setup exception queues one `run_setup_failed` and propagates immediately. This covers model setup for `mobilerun agent run`, direct and planning operator setup from configuration loading through model or selector resolution and memory preparation, and workflow setup from recording entry until event consumption begins. The framework flushes queued telemetry at process exit. Cancellation during setup emits no `run_setup_failed`.

The add-on sends no task text, prompt text or exception messages. Set `DO_NOT_TRACK=1` to disable product telemetry.

The framework supplies a process-level `run_id` for `run_setup_failed` and an installation identifier as `distinct_id` on all events. The PostHog SDK can add `timestamp`, `uuid`, `options` and the properties `$lib`, `$lib_version`, `$os`, `$os_version`, `$python_runtime`, `$python_version`, `$is_server` and `$geoip_disable`. Transport metadata can vary by framework and SDK version.
