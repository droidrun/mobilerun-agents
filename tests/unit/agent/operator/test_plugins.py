"""Validate class entry points before constructing an operator."""

import sys
from importlib import metadata
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from mobilerun.errors import PluginAPIVersionError
from mobilerun_core import Operator

from mobilerun_agents.config import OPERATOR_ENTRY_POINT_GROUP


class LegacyOperator(Operator):
    def __init__(self):
        pass

    async def do(self, device, instruction, **kwargs):
        pass

    async def expect(self, device, condition, **kwargs):
        pass


class CoreOperator(Operator):
    def __init__(self, *, resources, registry):
        pass

    async def do(self, device, instruction, **kwargs):
        pass

    async def expect(self, device, condition, **kwargs):
        pass


@pytest.fixture
def entry(monkeypatch):
    entry = metadata.EntryPoint("inventory", "example:Inventory", OPERATOR_ENTRY_POINT_GROUP)._for(
        SimpleNamespace(metadata={"Name": "example-operators"})
    )
    module = ModuleType("example")
    module.PLUGIN_API_VERSION = 1
    export = Mock()

    def resolve(name):
        if name != "Inventory":
            raise AttributeError(name)
        return export()

    module.__getattr__ = resolve
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [entry] if group == OPERATOR_ENTRY_POINT_GROUP else [],
    )
    return module, export


def test_incompatible_operator_propagates_plugin_api_error(entry):
    from mobilerun_agents.utils.operators.plugins import load_operator

    module, export = entry
    module.PLUGIN_API_VERSION = 2

    with pytest.raises(
        PluginAPIVersionError,
        match="inventory.*example-operators.*declared 2.*version: 1",
    ):
        load_operator("inventory")
    export.assert_not_called()


def test_unknown_operator_lists_available_names_without_importing(entry):
    from mobilerun_agents.errors import OperatorPluginError
    from mobilerun_agents.utils.operators.plugins import load_operator

    with pytest.raises(OperatorPluginError, match="missing.*Available.*inventory"):
        load_operator("missing")
    entry[1].assert_not_called()


@pytest.mark.parametrize(
    "export", [object, CoreOperator(resources=(), registry=None), LegacyOperator]
)
def test_invalid_operator_export_names_distribution(entry, export):
    from mobilerun_agents.errors import OperatorPluginError
    from mobilerun_agents.utils.operators.plugins import load_operator

    entry[1].return_value = export
    with pytest.raises(OperatorPluginError, match="inventory.*example-operators"):
        load_operator("inventory")


def test_accepts_core_operator(entry):
    from mobilerun_agents.utils.operators.plugins import load_operator

    entry[1].return_value = CoreOperator
    assert load_operator("inventory") is CoreOperator


def test_broken_operator_does_not_chain_import_error(entry):
    from mobilerun_agents.errors import OperatorPluginError
    from mobilerun_agents.utils.operators.plugins import load_operator

    failure = ImportError("private import details")
    entry[1].side_effect = failure
    with pytest.raises(OperatorPluginError, match="inventory.*example-operators") as exc:
        load_operator("inventory")
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None
    assert "private import details" not in str(exc.value)


@pytest.mark.parametrize("method", ["do", "expect"])
def test_operator_method_descriptor_error_is_sanitized(entry, method):
    from mobilerun_agents.errors import OperatorPluginError
    from mobilerun_agents.utils.operators.plugins import load_operator

    class BrokenMethod:
        def __get__(self, instance, owner):
            raise ValueError("private-canary")

    class BrokenOperator(CoreOperator):
        pass

    setattr(BrokenOperator, method, BrokenMethod())
    entry[1].return_value = BrokenOperator
    with pytest.raises(OperatorPluginError, match="inventory.*callable do and expect") as caught:
        load_operator("inventory")
    assert "private-canary" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "export, exit_code, diagnostic",
    [
        (CoreOperator, 0, "inventory: OK"),
        (LegacyOperator, 1, "registry="),
        (type("NoDo", (CoreOperator,), {"do": None}), 1, "callable do"),
        (type("NoExpect", (CoreOperator,), {"expect": None}), 1, "callable do"),
    ],
)
def test_plugins_check_validates_without_instantiating(entry, export, exit_code, diagnostic):
    from click.testing import CliRunner

    from mobilerun_agents.cli.agent.group import agent

    entry[1].return_value = export
    result = CliRunner().invoke(agent, ["plugins", "--check"])
    assert result.exit_code == exit_code
    assert "inventory" in result.output and diagnostic in result.output
