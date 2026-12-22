import inspect
from importlib.metadata import EntryPoint

import pytest
from mobilerun_core import Operator, Resource

import mobilerun_agents as agents
from mobilerun_agents.agent.tools import registry
from mobilerun_agents.agent.tools.resources import ResourceTools
from mobilerun_agents.errors import ToolCompilationError


class Inventory(Resource):
    id = None


@pytest.mark.parametrize("family", [None, "Invalid.Prefix"])
@pytest.mark.parametrize("entry_point", [False, True])
def test_resource_registration_requires_a_valid_family(monkeypatch, family, entry_point):
    class InventoryTools(ResourceTools[Inventory]):
        pass

    if family is not None:
        InventoryTools.family = family
    if entry_point:

        class FakeEntryPoint(EntryPoint):
            def load(self):
                return Inventory, InventoryTools

        monkeypatch.setattr(
            registry,
            "entry_points",
            lambda *, group: [FakeEntryPoint("inventory", "fake:registration", group)],
        )
        with pytest.raises(ToolCompilationError, match="family"):
            agents.ToolRegistry.default()
    else:
        with pytest.raises(TypeError, match="family"):
            agents.ToolRegistry.default().with_tools(Inventory, InventoryTools)


def test_resource_entry_point_load_failure_is_value_free(monkeypatch):
    class FakeEntryPoint(EntryPoint):
        def load(self):
            raise ValueError("private import details")

    monkeypatch.setattr(
        registry,
        "entry_points",
        lambda *, group: [FakeEntryPoint("inventory", "fake:registration", group)],
    )
    with pytest.raises(ToolCompilationError, match="inventory") as caught:
        agents.ToolRegistry.default()
    assert caught.value.__context__ is None
    assert "private import details" not in str(caught.value)


def test_custom_resource_constructor_failure_is_value_free():
    class InventoryTools(ResourceTools[Inventory]):
        family = "inventory"

        def __init__(self, resource, *, name=None):
            raise ValueError("private resource details")

    catalog = agents.ToolRegistry.default().with_tools(Inventory, InventoryTools)
    with pytest.raises(ToolCompilationError, match="construct") as caught:
        catalog.toolset([Inventory()])
    assert caught.value.__context__ is None
    assert "private resource details" not in str(caught.value)


def test_with_tools_does_not_change_default():
    assert hasattr(agents.ToolRegistry, "default")
    from mobilerun_agents.agent.tools.resources import ResourceTools
    from mobilerun_agents.errors import UnsupportedResourceError

    class InventoryTools(ResourceTools[Inventory]):
        family = "inventory"

    default = agents.ToolRegistry.default()
    resource = Inventory()
    custom = default.with_tools(Inventory, InventoryTools)
    assert custom.toolset([resource]).resources == (resource,)
    for stock in (default, agents.ToolRegistry.default()):
        with pytest.raises(UnsupportedResourceError) as error:
            stock.toolset([resource])
        assert "ToolRegistry.default().with_tools(Inventory, InventoryTools)" in str(error.value)


def test_default_loads_resource_tool_entry_point(monkeypatch):
    assert hasattr(agents.ToolRegistry, "default")
    from mobilerun_agents.agent.tools import registry
    from mobilerun_agents.agent.tools.resources import MailboxTools
    from tests.unit.agent.tools.test_resource_adapters import FakeMailbox

    class PluginMailbox(FakeMailbox):
        pass

    class PluginMailboxTools(MailboxTools):
        family = "inbox"

    class FakeEntryPoint(EntryPoint):
        def load(self):
            return PluginMailbox, PluginMailboxTools

    def installed(*, group):
        assert group == "mobilerun_agents.resource_tools"
        return [FakeEntryPoint("inbox", "fake:registration", group)]

    monkeypatch.setattr(registry, "entry_points", installed)
    catalog = agents.ToolRegistry.default()
    assert [tool.name for tool in catalog.toolset([PluginMailbox()]).tools(None)] == [
        "inbox.messages",
        "inbox.wait_for_otp",
    ]


def test_local_operator_constructs_toolset_with_existing_arguments():
    assert hasattr(agents, "LocalAgentOperator")
    from mobilerun_agents.agent.operators.local import LocalOperator
    from tests.unit.agent.tools.test_resource_adapters import FakeMailbox

    selector = object()
    mailbox = FakeMailbox()
    operator = agents.LocalAgentOperator(selector, (), {}, resources={"work": mailbox})
    assert operator._selector is selector
    assert [tool.name for tool in operator._toolset.tools(None)] == [
        "work.messages",
        "work.wait_for_otp",
    ]
    assert isinstance(operator, (LocalOperator, agents.AgentOperator))
    assert inspect.isabstract(agents.AgentOperator)
    assert issubclass(agents.AgentOperator, Operator)
    assert "resources" not in inspect.signature(operator.do).parameters
    assert "resources" not in inspect.signature(operator.expect).parameters


def test_bound_method_uses_the_most_specific_registered_interface():
    class Stock(Inventory):
        async def count(self) -> int:
            return 3

    class StockTools(ResourceTools[Stock]):
        family = "stock"

    class InventoryTools(ResourceTools[Inventory]):
        family = "inventory"

    class LocalStock(Stock):
        pass

    catalog = agents.ToolRegistry.default().with_tools(Inventory, InventoryTools)
    catalog = catalog.with_tools(Stock, StockTools)
    (tool,) = catalog.toolset([LocalStock().count]).tools(None)
    assert tool.name == "stock.count"


@pytest.mark.parametrize("bound", [False, True])
def test_ambiguous_registrations_are_rejected_for_both_grants(bound):
    class Stock(Resource):
        id = None

        async def count(self) -> int:
            return 3

    class InventoryTools(ResourceTools[Inventory]):
        family = "inventory"

    class StockTools(ResourceTools[Stock]):
        family = "stock"

    class Combined(Inventory, Stock):
        pass

    catalog = agents.ToolRegistry.default().with_tools(Stock, StockTools)
    catalog = catalog.with_tools(Inventory, InventoryTools)
    resource = Combined()
    with pytest.raises(ToolCompilationError, match="Ambiguous.*Combined"):
        catalog.toolset([resource.count if bound else resource])
