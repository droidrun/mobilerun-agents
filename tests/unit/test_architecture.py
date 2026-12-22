"""Enforce package layout and import boundaries, including lazy imports."""

import ast
import builtins
import re
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "mobilerun_agents"
PREFIX = "mobilerun_agents"
README_HEADINGS = (
    "**Purpose:**",
    "**What belongs here / what doesn't:**",
    "**Contents:**",
    "**Examples:**",
    "**Depends on / used by:**",
)
FRAMEWORK_APIS = {
    "mobilerun": "telemetry",
    "mobilerun.addons": "plugins",
    "mobilerun.addons.plugins": "discover distribution_name load_entry",
    "mobilerun.cli.base": "menu prompts render",
    "mobilerun.cli.base.billing": "paid",
    "mobilerun.cli.base.menu": "MenuGroup PromptingArgument is_interactive",
    "mobilerun.cli.base.prompts": "SelectChoice",
    "mobilerun.cli.base.run": "coro",
    "mobilerun.cli.devices.base.device": "device_command",
    "mobilerun.cli.base.safety": "confirm_action_async",
    "mobilerun.cli.devices.base.selection": "open_client",
    "mobilerun.cli.utils.connection.device": "pick_device",
    "mobilerun.utils.network.quiet": "quiet_transport_logs",
    "mobilerun.config.settings": "get_settings",
    "mobilerun.core.credentials": "CredentialProvider DictCredentials EnvCredentials FileCredentials",
    "mobilerun.core.screen": "ScreenProvider ScreenSnapshot",
    "mobilerun.errors": "AgentError CredentialFormatError CredentialNotFoundError MobilerunError PluginAPIVersionError",
    "mobilerun.errors.base": "MobilerunError",
    "mobilerun.errors.tools": "ToolInvocationError",
    "mobilerun.errors.credentials": "CredentialFieldNotFound",
    "mobilerun.logs.handlers": "CLILogHandler",
    "mobilerun.models": "Fingerprint",
    "mobilerun.models.billing": "Billing",
    "mobilerun.models.context": "JSONValue",
    "mobilerun.models.credentials": "CredentialMetadata",
    "mobilerun.models.screen": "Fingerprint ModelGeometry ProjectedElement ScreenView",
    "mobilerun.utils.images": "anthropic_resized_size fit_dimensions_to_max_side image_dimensions",
}
RUNTIME_FACTORIES = {
    "ContextVar",
    "ImmutableSandboxedEnvironment",
    "TypeAdapter",
    "TypeVar",
    "getLogger",
}
LOCAL_BINDINGS = {
    "agent/action_selector/llm/models.py": {"MODELS"},
    "agent/action_selector/llm/parsing.py": {"_TYPES"},
    "agent/memory/registry.py": {"BUILTIN", "_GROUP"},
    "agent/tools/helpers/atomic_expansion.py": {"ATOMIC_EXCEPTIONS"},
    "models/memory/blocks.py": {"NO_MEMORY_BLOCKS"},
    "utils/llama_index/messages.py": {"_NATIVE_BLOCK"},
    "utils/tools/dispatch.py": {"_guards"},
    "utils/prompts/paths.py": {"_PACKAGE_DIR"},
    "utils/prompts/rendering.py": {"_ENVIRONMENT"},
}
LAYERS = {
    "agent.operators": 6,
    "agent.workflows.core": 2,
    "models.agent.turn": 3,
    "utils.llama_index": 3,
    "models.agent": 2,
    "models.events": 3,
    "models.workflows.resources": 5,
    "models.workflows.session": 4,
    "models.workflows": 2,
    "models.selection.usage": 0,
    "models.selection": 4,
    "models.tools.entry": 4,
    "models.tools": 2,
    "models.memory.tool_provider": 4,
    "models.memory": 2,
    "models.operators": 6,
    "models.auth": 1,
    "agent.workflows": 5,
    **dict.fromkeys(
        (
            "agent.action_selector",
            "agent.planner",
            "agent.tools",
            "agent.memory",
            "agent.progress",
            "agent.analytics",
            "agent.logs",
        ),
        4,
    ),
    "agent.auth": 1,
    "clients.cloud": 2,
    "clients.openrouter": 1,
    "clients": 1,
    "models.cloud": 1,
    "storage": 3,
    "utils.config.migration": 2,
    "models.config": 1,
    "utils.config.validation": 0,
    "utils.config.yaml_loader": 0,
    "utils.prompts": 0,
    "utils.screen.elements": 0,
    "utils.screen": 2,
    "utils.progress.counts": 2,
    "utils.progress.rendering": 2,
    "utils.memory.status": 2,
    "utils.memory.tools": 4,
    "utils.tools.dispatch": 2,
    "utils.tools": 0,
    "utils.operators": 4,
    "utils.selection": 4,
    "utils.workflows": 5,
    "config": 0,
    "errors": 0,
    "cli.agent.helpers": 7,
    "cli": 8,
    "__init__": 8,
    "agent": 6,
}
TOOL_LAYERS = {
    "models.tools.atomic_input": 0,
    "models.tools.atomic_tool": 0,
    "models.tools.indexed_metadata": 0,
    "agent.tools.helpers": 0,
    "utils.tools.dispatch": 1,
    "utils.tools": 0,
    "models.tools": 1,
    "agent.tools.declarations": 1,
    "agent.tools.projections": 1,
    "agent.tools.resources": 1,
    "agent.tools.atomic": 2,
    "agent.tools.dispatcher": 3,
    "agent.tools.registry": 3,
    "agent.tools": 4,
}


def _under(name, package):
    return name == package or name.startswith(package + ".")


def _new_layer(name):
    return next((level for pkg, level in LAYERS.items() if _under(name, pkg)), None)


def _module(path):
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join((PREFIX, *parts))


@cache
def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_module_readmes_document_their_contents():
    readmes = set(ROOT.rglob("README.md"))
    missing = {path.with_name("README.md") for path in ROOT.rglob("*.py")} - readmes
    assert not missing, sorted(missing)
    for readme in sorted(readmes):
        text = readme.read_text(encoding="utf-8")
        assert all(text.count(heading) == 1 for heading in README_HEADINGS), readme
        positions = [text.index(heading) for heading in README_HEADINGS]
        assert positions == sorted(positions), readme
        contents = text[positions[2] : positions[3]]
        missing_entries = [
            path.name for path in readme.parent.glob("*.py") if f"`{path.name}`" not in contents
        ]
        assert not missing_entries, (readme, missing_entries)


def test_selectors_use_explicit_types():
    disallowed_calls = {"isinstance", "getattr", "hasattr", "cast"}
    violations = [
        f"{path.relative_to(ROOT)}:{node.lineno}: {name}"
        for path in (ROOT / "agent/action_selector").rglob("*.py")
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.Call)
        if (name := ast.unparse(node.func).rsplit(".", 1)[-1]) in disallowed_calls
    ]
    assert not violations, "\n".join(violations)


def test_library_does_not_print():
    violations = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in ROOT.rglob("*.py")
        if path.relative_to(ROOT).parts[0] != "cli"
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert not violations, "\n".join(violations)


def test_log_messages_have_no_decorative_emoji():
    emoji = re.compile(r"[\U0001F300-\U0001FAFF\u2300-\u23FF\u2600-\u27BF]")
    levels = {"debug", "info", "warning", "error", "exception", "critical"}
    violations = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in ROOT.rglob("*.py")
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in levels
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"logger", "log", "logging"}
        and node.args
        and any(
            isinstance(part, ast.Constant)
            and isinstance(part.value, str)
            and emoji.search(part.value)
            for part in ast.walk(node.args[0])
        )
    ]
    assert not violations, "\n".join(violations)


def _imports(path):
    module = _module(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                target = ".".join(part for part in (base, node.module) if part)
            else:
                target = node.module or ""
            for alias in node.names:
                yield node.lineno, f"{target}.{alias.name}"
        elif (
            isinstance(node, ast.Call)
            and ast.unparse(node.func).rsplit(".", 1)[-1]
            in {"import_module", "__import__", "find_spec"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            name = node.args[0].value
            if name.startswith("."):
                arg = node.args[1] if len(node.args) > 1 else None
                base = arg.value if isinstance(arg, ast.Constant) else package
                name = resolve_name(name, base)
            yield node.lineno, name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Lazy public export maps are imports too.
            if (
                node.value.startswith(PREFIX + ".")
                and node.value != "mobilerun_agents.resource_tools"
            ):
                yield node.lineno, node.value


def test_import_layers():
    violations = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        origin = (
            _module(path).removeprefix(PREFIX + ".") if path != ROOT / "__init__.py" else "__init__"
        )
        source_layer = _new_layer(origin)
        if source_layer is None:
            violations.append(f"{relative}: unclassified source {origin}")
            continue
        for line, target in _imports(path):
            if _under(target, "mobilerun.cli.operator") or _under(target, f"{PREFIX}.cli.operator"):
                violations.append(f"{relative}:{line}: retired operator CLI import {target}")
            elif target.startswith(PREFIX + "."):
                name = target.removeprefix(PREFIX + ".")
                level = _new_layer(name)
                source_tool = next((n for pkg, n in TOOL_LAYERS.items() if _under(origin, pkg)), -1)
                target_tool = next((n for pkg, n in TOOL_LAYERS.items() if _under(name, pkg)), -1)
                if level is None:
                    violations.append(f"{relative}:{line}: unclassified import {target}")
                elif level > source_layer or 0 <= source_tool < target_tool:
                    violations.append(f"{relative}:{line}: upward import {target}")
    assert not violations, "\n" + "\n".join(violations)


def test_framework_imports_use_public_api():
    allowed = {
        f"{module}.{name}" for module, names in FRAMEWORK_APIS.items() for name in names.split()
    }
    violations = [
        f"{path.relative_to(ROOT)}:{line}: {target}"
        for path in ROOT.rglob("*.py")
        for line, target in _imports(path)
        if _under(target, "mobilerun") and target not in allowed
    ]
    assert not violations, "Non-public framework imports:\n" + "\n".join(violations)


@pytest.mark.parametrize("package", ["clients", "models", "utils"])
def test_shared_packages_are_not_nested(package):
    assert sorted(path.relative_to(ROOT) for path in ROOT.rglob(package) if path.is_dir()) == [
        Path(package)
    ]


def test_config_contains_only_declarative_settings():
    folder = ROOT / "config"
    assert sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*.py")) == [
        "__init__.py",
        "settings.py",
    ]
    assert {
        node.name
        for node in _tree(folder / "settings.py").body
        if isinstance(node, ast.FunctionDef)
    } == {"get_agent_settings", "get_agent_secrets"}


def test_raw_http_stays_in_clients():
    verbs = {"delete", "get", "head", "options", "patch", "post", "put", "request"}
    outbound = {
        "httpx": verbs | {"AsyncClient", "Client", "stream"},
        "requests": verbs | {"Session", "session"},
        "aiohttp": {"ClientSession", "request"},
        "urllib.request": {"Request", "build_opener", "urlopen", "urlretrieve"},
        "http.client": {"HTTPConnection", "HTTPSConnection"},
    }
    targets = {f"{module}.{name}" for module, names in outbound.items() for name in names}
    violations = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "clients":
            continue
        imports = dict(
            (alias.asname or alias.name, alias.name)
            for node in ast.walk(_tree(path))
            if isinstance(node, ast.Import)
            for alias in node.names
        )
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and not node.level:
                for alias in node.names:
                    name = f"{node.module}.{alias.name}"
                    if name in targets:
                        violations.append(f"{relative}:{node.lineno}: {name}")
                    imports[alias.asname or alias.name] = name
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Attribute):
                base, _, suffix = ast.unparse(node).partition(".")
                if f"{imports.get(base, base)}.{suffix}" in targets:
                    violations.append(f"{relative}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, "Raw HTTP belongs in clients/:\n" + "\n".join(violations)


def test_constants_and_exceptions_live_in_shared_packages():
    exception_bases = {
        name
        for name, value in vars(builtins).items()
        if isinstance(value, type) and issubclass(value, BaseException)
    }
    violations = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        package = relative.split("/")[0]
        tree = _tree(path)
        if package == "utils":
            violations.extend(
                f"{relative}:{node.lineno}: classes do not belong in utils/"
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef)
            )
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and package != "errors":
                bases = {ast.unparse(base).rsplit(".", 1)[-1] for base in node.bases}
                if bases & exception_bases or any(
                    name.endswith(("Error", "Exception", "Warning")) for name in bases
                ):
                    violations.append(f"{relative}:{node.lineno}: {node.name} belongs in errors/")
            if package == "config" or not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            if isinstance(node.value, ast.Call):
                factory = ast.unparse(node.value.func).rsplit(".", 1)[-1]
                if factory in (RUNTIME_FACTORIES if package != "utils" else {"TypeVar"}):
                    continue
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if not isinstance(target, ast.Name) or target.id == "__all__":
                    continue
                if (
                    package == "utils" or target.id.isupper()
                ) and target.id not in LOCAL_BINDINGS.get(relative, set()):
                    violations.append(
                        f"{relative}:{node.lineno}: move {target.id} to config/ or models/"
                    )
    assert not violations, "\n" + "\n".join(violations)


def test_value_types_live_in_models():
    # Private schemas, step events and behavior classes stay in their implementation layers.
    stays = {
        "agent/action_selector/decision_model/typesafe.py": {
            "_Answer",
            "_Box",
            "_Result",
            "_Target",
        },
        "agent/action_selector/llm/calls.py": {
            "_BadRequestBody",
            "_Counts",
            "_Details",
            "_Envelope",
            "_Payload",
            "_WireModel",
        },
        "agent/action_selector/llm/resize.py": {"ModelResizePolicy"},
        "agent/analytics/traces/pipeline.py": {"TracePipeline"},
        "agent/analytics/traces/run.py": {"RunTrace"},
        "clients/openrouter.py": {"_Key"},
        "agent/planner/llama_index.py": {"_Complete", "_SetPlan"},
        "agent/tools/declarations/tool.py": {"Tool"},
        "agent/tools/dispatcher.py": {"RunToolDispatcher"},
        "agent/tools/registry.py": {"ToolRegistry"},
        "agent/tools/resources/base.py": {"ResourceTools"},
        "agent/tools/resources/tool.py": {"Tool"},
        "agent/workflows/agent.py": {"Act", "Done", "Observe", "Select"},
        "agent/workflows/planning.py": {"PlanTurn", "RunSubgoal", "SubgoalDone"},
    }
    misplaced = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "models":
            continue
        for node in _tree(path).body:
            name = None
            if isinstance(node, ast.ClassDef):
                bases = {
                    ast.unparse(base).partition("[")[0].rsplit(".", 1)[-1] for base in node.bases
                }
                if bases & {
                    "BaseModel",
                    "Section",
                    "TypedDict",
                    "NamedTuple",
                    "Enum",
                    "IntEnum",
                    "StrEnum",
                    "Flag",
                    "IntFlag",
                    "Event",
                    "StartEvent",
                    "Protocol",
                } or any(
                    ast.unparse(decorator).partition("(")[0].rsplit(".", 1)[-1] == "dataclass"
                    for decorator in node.decorator_list
                ):
                    name = node.name
            elif isinstance(node, ast.AnnAssign):
                if ast.unparse(node.annotation).rsplit(".", 1)[-1] == "TypeAlias":
                    name = ast.unparse(node.target)
            elif isinstance(node, getattr(ast, "TypeAlias", ())):
                name = ast.unparse(node.name)
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Subscript):
                if ast.unparse(node.value.value).rsplit(".", 1)[-1] in {"Literal", "Annotated"}:
                    name = ast.unparse(node.targets[0])
            if name is not None and name not in stays.get(relative.as_posix(), set()):
                misplaced.append(f"{relative}:{node.lineno}: {name}")
    assert not misplaced, "\n" + "\n".join(misplaced)


@pytest.mark.parametrize(
    "path, classes, functions",
    [
        ("agent/action_selector/llm/models.py", set(), None),
        ("models/selection/provider.py", {"Capabilities", "ModelEntry"}, None),
        ("agent/action_selector/decision_model/base.py", {"DecisionSelector"}, None),
        ("models/workflows/session.py", None, set()),
        ("agent/workflows/planning.py", None, set()),
    ],
    ids=["model-registry", "provider-models", "decision-selector", "run-session", "planning"],
)
def test_behavior_classes_have_dedicated_modules(path, classes, functions):
    nodes = _tree(ROOT / path).body
    if classes is not None:
        assert {node.name for node in nodes if isinstance(node, ast.ClassDef)} == classes
    if functions is not None:
        assert {
            node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        } == functions


@pytest.mark.parametrize(
    "source, code, message",
    [
        ("agent/workflows/core/fake.py", "import mobilerun_agents.agent.memory", "upward import"),
        ("agent/analytics/fake.py", "from ..workflows.agent import AgentWorkflow", "upward import"),
        ("agent/tools/atomic/fake.py", 'import_module("..registry", __package__)', "upward import"),
        (
            "agent/action_selector/fake.py",
            "import mobilerun_agents.providers",
            "unclassified import",
        ),
        ("cli/agent/fake.py", "from ..operator import group", "retired operator CLI"),
        ("agent/workflows/fake.py", "from ...models.workflows.state import AgentState", None),
    ],
    ids=["absolute", "relative", "lazy-tool-layer", "unclassified", "retired", "downward"],
)
def test_layer_guard_recognizes_import_forms(tmp_path, monkeypatch, source, code, message):
    path = tmp_path / source
    path.parent.mkdir(parents=True)
    path.write_text(code)
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    if message is None:
        test_import_layers()
    else:
        with pytest.raises(AssertionError, match=message):
            test_import_layers()
