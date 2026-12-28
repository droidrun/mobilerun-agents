"""Keep the installed add-on on the framework's supported import surface."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "mobilerun_agents"

PUBLIC = {
    "mobilerun": {"telemetry"},
    "mobilerun.addons": {"plugins"},
    "mobilerun.addons.plugins": {"discover", "load_entry"},
    "mobilerun.cli.base": {"menu", "prompts"},
    "mobilerun.cli.base.menu": {"MenuGroup"},
    "mobilerun.cli.base.prompts": {"SelectChoice"},
    "mobilerun.cli.base.run": {"coro"},
    "mobilerun.cli.devices.base.device": {"device_command"},
    "mobilerun.config.settings": {"get_settings"},
    "mobilerun.core.operator.bindings": {
        "RunFacts",
        "Device",
        "ObservationUnavailable",
        "observation_callback",
        "requires_device",
        "DeviceDisconnectedError",
        "BoundAction",
        "InvalidOperation",
    },
    "mobilerun.core.operator.recording": {"check_recorder", "recording_session"},
    "mobilerun.core.extensions": {
        "Extension",
        "Tool",
        "ToolArgumentsError",
        "ToolCall",
        "ToolCallInfo",
        "is_resource",
        "run_tool",
        "tool_dispatch_guard",
    },
    "mobilerun.core.operator": {
        "CloudAgentOperator",
        "Operator",
        "create_operator",
        "load_operator",
    },
    "mobilerun.core.runs": {
        "ActionRecording",
        "ScreenRecording",
        "observation_fingerprint",
        "recording_policy",
        "recording_scope",
    },
    "mobilerun.core.screen": {"ScreenProvider", "ScreenSnapshot"},
    "mobilerun.errors": {
        "AgentError",
        "CloudAPIError",
        "CloudAuthRequired",
        "CloudResourceNotFound",
        "CredentialError",
        "CredentialFormatError",
        "MobilerunError",
        "PluginAPIVersionError",
    },
    "mobilerun.errors.base": {"MobilerunError"},
    "mobilerun.errors.cloud": {"CloudAPIError", "CloudAuthRequired", "CloudResourceNotFound"},
    "mobilerun.errors.operator_plugins": {"OperatorPluginError"},
    "mobilerun.errors.tools": {"ToolInvocationError"},
    "mobilerun.logs.handlers": {"CLILogHandler"},
    "mobilerun.macro": {
        "MacroError",
        "MacroMissingExtension",
        "MacroPlayer",
        "MacroStep",
        "build_macro",
        "load_macro",
        "resolve_macro_path",
    },
    "mobilerun.macro.cli.replay": {"ReplayOptions", "replay_options", "run_replay"},
    "mobilerun.macro.errors": {"MacroError", "MacroMismatch"},
    "mobilerun.macro.operator": {"MacroOperator", "PlayerOptions"},
    "mobilerun.macro.player": {"MacroPlayer"},
    "mobilerun.macro.utils": {"compare_states"},
    "mobilerun.models": {"ExecutionResult", "Fingerprint"},
    "mobilerun.models.context": {"ContextItem", "JSONValue"},
    "mobilerun.models.recording": {
        "Fingerprint",
        "RECORDING_SCHEMA_VERSION",
        "RunStatus",
        "RunStep",
    },
    "mobilerun.models.results": {"ExecutionResult"},
    "mobilerun.models.screen": {"ModelGeometry", "ProjectedElement", "ScreenView"},
    "mobilerun.utils.images": {
        "anthropic_resized_size",
        "fit_dimensions_to_max_side",
        "image_dimensions",
    },
    "mobilerun.utils.prompts": {"PromptLoader"},
}

TEMPORARY = {
    # No public framework resource exposes task trajectories yet.
}


def test_addon_imports_only_allowed_framework_apis():
    allowed = {f"{module}.{name}" for module, names in PUBLIC.items() for name in names}
    violations = []
    demo = Path(__file__).resolve().parents[1] / "demo" / "foreground_operator.py"
    for path in [*sorted(ROOT.rglob("*.py")), demo]:
        relative = path.relative_to(ROOT.parents[1]).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                targets = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Call) and node.args:
                func, arg = node.func, node.args[0]
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and name
                    in {
                        "import_module",
                        "__import__",
                        "find_spec",
                    }
                ):
                    targets = [arg.value]
            for target in targets:
                if path == ROOT / "macro_agent/operator.py" and target in {
                    "mobilerun_core.domains.Credential",
                    "mobilerun_core.domains.interface_of",
                    "mobilerun_core.domains.masking_secrets",
                }:
                    continue
                assert target.partition(".")[0] not in {
                    "mobilerun_core",
                    "mobilerun_core_local",
                    "mobilerun_sdk",
                }, (relative, node.lineno, target)
                if target != "mobilerun" and not target.startswith("mobilerun."):
                    continue
                if target not in allowed and target not in TEMPORARY.get(relative, set()):
                    violations.append(f"{relative}:{node.lineno}: {target}")
    assert not violations, "Non-public framework imports:\n" + "\n".join(violations)


def test_addon_uses_public_framework_state():
    from mobilerun.core.operator import Operator

    shared = {"_resources", "_selection"}
    private = shared | {name for name in vars(Operator()) if name.startswith("_")}
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        operator_nodes = {
            node
            for cls in ast.walk(tree)
            if isinstance(cls, ast.ClassDef)
            if any(ast.unparse(base).endswith("Operator") for base in cls.bases)
            for node in ast.walk(cls)
        }
        for node in ast.walk(tree):
            forbidden = private if node in operator_nodes else shared
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
            ):
                name = node.args[1].value
            else:
                continue
            if name in forbidden:
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {ast.unparse(node)}")
    assert not violations, "Private framework operator state:\n" + "\n".join(violations)
