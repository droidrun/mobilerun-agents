"""Check demo scripts without importing or executing them."""

import ast
import sys
from pathlib import Path

import pytest

DEMOS = Path(__file__).resolve().parents[2] / "demos"
PUBLIC_MODULES = {
    "mobilerun_agents",
    "mobilerun_agents.agent.action_selector.decision_model",
    "mobilerun_agents.agent.tools",
    "mobilerun_agents.agent.tools.resources",
    "mobilerun_agents.errors",
    "mobilerun_core",
    "mobilerun_core.models.results",
    "llama_index.llms.openai",
    "pydantic",
    "workflows",
}
ALLOWED_BASES = {
    "structured_output_demo.py": {"BaseModel"},
    "custom_resources_demo.py": {"Resource", "ResourceTools"},
    "operator_plugin_demo.py": {"Operator"},
}


def _base_name(base):
    if isinstance(base, ast.Subscript):
        base = base.value
    return base.id if isinstance(base, ast.Name) else None


def _violations(source, filename):
    tree = ast.parse(source, filename=filename)
    compile(tree, filename, "exec")
    errors = []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    custom_tools = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                if node.level:
                    errors.append("relative import")
                if any(alias.name.startswith("_") or alias.name == "*" for alias in node.names):
                    errors.append("private or wildcard import")
            else:
                modules = [alias.name for alias in node.names]
            for module in modules:
                root = module.split(".")[0]
                if root in {
                    "mobilerun",
                    "mobilerun_agents",
                    "mobilerun_core",
                    "llama_index",
                    "pydantic",
                    "workflows",
                }:
                    if module not in PUBLIC_MODULES:
                        errors.append(f"non-public import: {module}")
                elif root not in sys.stdlib_module_names:
                    errors.append(f"unknown import: {module}")
        if isinstance(node, ast.ClassDef):
            allowed = ALLOWED_BASES.get(Path(filename).name, set())
            if not node.bases or not all(_base_name(base) in allowed for base in node.bases):
                errors.append(f"class not allowed: {node.name}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parent = parents[node]
            is_main = (
                isinstance(node, ast.AsyncFunctionDef)
                and node.name == "main"
                and isinstance(parent, ast.Module)
            )
            is_custom_tool = (
                Path(filename).name == "custom_tool_demo.py"
                and isinstance(node, ast.AsyncFunctionDef)
                and isinstance(parent, ast.Module)
                and len(node.decorator_list) == 1
                and isinstance(node.decorator_list[0], ast.Name)
                and node.decorator_list[0].id == "tool"
            )
            if is_custom_tool:
                custom_tools.append(node)
            if not is_main and not is_custom_tool and not isinstance(parent, ast.ClassDef):
                errors.append(f"function not allowed: {node.name}")
    if len(custom_tools) > 1:
        errors.append("multiple custom tools")
    mains = [
        node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "main"
    ]
    if len(mains) > 1:
        errors.append("multiple main functions")
    return errors


def test_every_demo_is_a_plain_script():
    demos = sorted(DEMOS.glob("*_demo.py"))
    assert demos, "No demos found"
    problems = {
        path.name: errors for path in demos if (errors := _violations(path.read_text(), str(path)))
    }
    assert not problems, problems


@pytest.mark.parametrize(
    "source",
    [
        "def helper(): pass",
        "class Helper: pass",
        "class Helper(BaseModel): pass",
        "from mobilerun_agents.agent.operators.local import LocalOperator",
        "from mobilerun_agents import _internal",
        "from llama_index.core._internal import Secret",
        "from . import helper",
    ],
)
def test_static_guard_rejects_non_demo_patterns(source):
    assert _violations(source, "example.py")


def test_static_guard_accepts_feature_subclass_and_async_main():
    assert not _violations(
        "class X(BaseModel):\n    pass\nasync def main():\n    pass\n", "structured_output_demo.py"
    )


def test_static_guard_allows_one_custom_tool_only_in_its_demo():
    source = "@tool\nasync def note(ctx):\n    pass\n"
    assert not _violations(source, "custom_tool_demo.py")
    assert _violations(source, "local_agent_demo.py")
    assert _violations(source + "@tool\nasync def other():\n    pass\n", "custom_tool_demo.py")
    assert _violations("async def note(): pass", "custom_tool_demo.py")


def test_all_requested_demos_exist():
    expected = {
        "local_agent_demo.py",
        "setups_demo.py",
        "structured_output_demo.py",
        "custom_tool_demo.py",
        "cloud_agent_demo.py",
        "cloud_tasks_demo.py",
        "resources_demo.py",
        "custom_resources_demo.py",
        "operator_plugin_demo.py",
        "cli_demo.py",
    }
    assert expected <= {path.name for path in DEMOS.glob("*_demo.py")}
