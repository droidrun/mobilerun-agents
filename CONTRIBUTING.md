# Contributing

Use Python 3.11–3.13. Add-on code belongs in `src/mobilerun_agents/`; keep the framework and core checkouts read-only. An editable development environment is useful for quick checks, but does not verify the installed distribution.

## Development checks

```sh
.venv/bin/python -m pytest
.venv/bin/python -m mypy src
.venv/bin/python -m black --check --diff src tests scripts
.venv/bin/python -m ruff check src tests scripts
git diff --check

uv lock --check
uv build
uv build --wheel --out-dir .build/sdist-wheel dist/mobilerun_agents-0.2.0.tar.gz
uv venv --python 3.13 .build/wheel-env
uv pip install --python .build/wheel-env/bin/python 'dist/mobilerun_agents-0.2.0-py3-none-any.whl[dev,langfuse]'
.build/wheel-env/bin/python scripts/check_base_api.py
.build/wheel-env/bin/python -m pytest
```

For unpublished dependency versions, build the matching framework and core wheels and pass both wheel paths to the same `uv pip install` command. Do not replace your editable environment or inject sources into wheel verification. A published dependency compatibility failure is a release blocker.

## Tests and safety

Tests use fakes and isolated configuration. Never commit secrets or call providers, cloud services or real devices in CI. Smoke tests are opt-in; inspect `tests/unit/smoke/README.md` and get consent before live or paid runs. Clean up resources and report costs. Add fake tests for behavior changes.

Use standard logging. Omit credentials and other sensitive values at the source. Never log them in custom tools.

## Layout and import direction

Put agent CLI commands in `cli/agent/` and shared CLI helpers in `cli/agent/helpers/`. Use `agent run --local` for local execution. `agent run` submits hosted tasks by default; list, status, trajectory, and stop apply only to hosted tasks.

Imports go down: CLI/public exports → `agent/operators/` → `agent/workflows/` → services (including `agent/planner/` and `agent/tools/`) → `models/events.py` → `agent/workflows/core/` → `agent/auth/` → `config/` and `errors/`. Within `agent/tools/`, imports go from registry to atomic to helpers; selectors may use helpers. Core owns device operations and resource handles; this add-on owns resource tools. Pass whole resource handles or selected bound methods through `resources=` as a sequence or named mapping. Tools come from the registered resource interface’s public async methods, not a hand-written adapter list. Extend `ToolRegistry` with `with_tools()` or a `(Resource, ResourceTools)` tuple in the `mobilerun_agents.resource_tools` entry-point group. Operator plugins accept `resources=` and `registry=`; cloud plugins can also require `run`.

Keep `config/` declarative; settings accessors stay in `config/settings.py`. Put YAML models in `models/config/`, file persistence in `storage/`, and config and prompt helpers in `utils/config/` and `utils/prompts/`. Models do not import storage or migration.

## Adding a selector

LLM adapters live in `agent/action_selector/llm/`; decision selectors use `DecisionModel` and `DecisionSelector`. Keep model-facing text in `assets/prompts/` and tunables in typed configuration. Use explicit types and canonical import paths; do not add compatibility aliases or shims. Jev's registry choices are finite, while selectors choose their own `vision` mode and exclusions.
