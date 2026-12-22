import traceback

import pytest
from mobilerun_core import Resource

from mobilerun_agents import ToolRegistry
from mobilerun_agents.agent.tools.resources import ResourceTools
from mobilerun_agents.errors import ToolArgumentsError, ToolCompilationError
from mobilerun_agents.models.agent.context import ContextItem
from mobilerun_agents.models.tools.tool_call import ToolCallInfo
from mobilerun_agents.utils.tools.dispatch import tool_dispatch_guard
from tests.unit.agent.tools.test_resource_adapters import FakeMailbox, FakeNumber
from tests.unit.resource_fixtures import register_resource


class CustomResource(Resource):
    id = None

    async def read(self, prefix: str) -> str:
        return prefix + "work"


@pytest.mark.anyio
async def test_custom_tools_join_builtin_tools_in_binding_order():
    class LabelTools(ResourceTools[CustomResource]):
        family = "label"

        async def context(self):
            return [ContextItem(self.name, "label", {"tag": "work"})]

    registry = ToolRegistry.default().with_tools(CustomResource, LabelTools)
    toolset = registry.toolset([FakeMailbox(), CustomResource()])
    tools = toolset.tools(None)
    assert [tool.name for tool in tools] == [
        "email.messages",
        "email.wait_for_otp",
        "label.read",
    ]
    assert await tools[-1].invoke({"prefix": "my-"}) == "my-work"
    assert (await toolset.context())[-1] == ContextItem("label", "label", {"tag": "work"})


def test_registry_preserves_explicit_names_for_two_of_one_family():
    tools = (
        ToolRegistry.default()
        .toolset({"first": FakeMailbox(), "second": FakeMailbox()})
        .tools(None)
    )
    assert [tool.name for tool in tools] == [
        "first.messages",
        "first.wait_for_otp",
        "second.messages",
        "second.wait_for_otp",
    ]


def test_registry_rejects_duplicate_default_family_names():
    with pytest.raises(ToolCompilationError, match=r"Duplicate.*email"):
        ToolRegistry.default().toolset([FakeMailbox(), FakeMailbox()])


def test_duplicate_binding_names_reject_even_disjoint_tool_names():
    with pytest.raises(ToolCompilationError, match=r"Duplicate.*shared"):
        register_resource(CustomResource, "shared").with_tools(FakeNumber, SharedSms).toolset(
            [
                CustomResource(),
                FakeNumber(),
            ]
        )


class SharedSms(ResourceTools[FakeNumber]):
    family = "shared"


@pytest.mark.anyio
async def test_dispatch_guard_sees_only_value_free_names_and_can_deny_a_custom_tool():
    (tool,) = register_resource(CustomResource, "label").toolset([CustomResource()]).tools(None)
    seen = []

    def deny(info):
        raise PermissionError(info.name)

    with tool_dispatch_guard(seen.append), tool_dispatch_guard(deny):
        with pytest.raises(ToolArgumentsError):
            await tool.invoke({})
        with pytest.raises(PermissionError, match="label.read"):
            await tool.invoke({"prefix": "private-canary"})
    assert seen == [ToolCallInfo(name="label.read")]
    assert "private-canary" not in repr(seen)
    assert await tool.invoke({"prefix": "allowed-"}) == "allowed-work"


@pytest.mark.anyio
async def test_custom_default_context_does_not_inspect_resource_properties():
    class Surface(Resource):
        id = None

        @property
        def private(self):
            pytest.fail("default context inspected a resource property")

    toolset = register_resource(Surface, "surface").toolset([Surface()])
    assert await toolset.context() == []


def test_registry_rejects_invalid_tool_classes():
    with pytest.raises(TypeError):
        ToolRegistry.default().with_tools(CustomResource, object)


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["wrong", "secret"])
async def test_custom_context_boundary_checks(mode):
    class BadTools(ResourceTools[CustomResource]):
        family = "bad"

        async def context(self):
            if mode == "secret":
                raise RuntimeError("private-canary")
            return ["invalid"]

    toolset = (
        ToolRegistry.default().with_tools(CustomResource, BadTools).toolset([CustomResource()])
    )
    with pytest.raises(ToolCompilationError, match="bad") as caught:
        await toolset.context()
    assert "private-canary" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__context__ is None
