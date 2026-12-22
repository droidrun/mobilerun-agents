"""Immutable catalog of resource tool families."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from inspect import isabstract, ismethod
from types import MappingProxyType, MethodType
from typing import ClassVar

from mobilerun_core import Credentials, Mailbox, PhoneNumber, Proxy, Resource

from mobilerun_agents.config.settings import RESOURCE_TOOL_PREFIX
from mobilerun_agents.errors import ToolCompilationError, UnsupportedResourceError
from mobilerun_agents.models.tools.bindings import ResourceBindings, ResourceGrant

from .resources import CredentialTools, MailboxTools, PhoneNumberTools, ProxyTools, ResourceTools
from .resources.toolset import Toolset


@dataclass(frozen=True)
class ToolRegistry:
    """Resolve handles and bound methods to their registered tool interface."""

    _builtin_families: ClassVar[Mapping[type[Resource], type[ResourceTools[Resource]]]] = {
        Mailbox: MailboxTools,  # type: ignore[type-abstract]
        PhoneNumber: PhoneNumberTools,  # type: ignore[type-abstract]
        Credentials: CredentialTools,  # type: ignore[type-abstract]
        Proxy: ProxyTools,  # type: ignore[type-abstract]
    }
    _families: Mapping[type[Resource], type[ResourceTools[Resource]]] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_families", MappingProxyType(dict(self._families)))

    @classmethod
    def default(cls) -> ToolRegistry:
        """Load built-ins plus installed resource-tool family registrations."""
        families = dict(cls._builtin_families)
        for entry in entry_points(group="mobilerun_agents.resource_tools"):
            registration = None
            try:
                registration = entry.load()
            except (Exception, SystemExit):
                pass
            if not isinstance(registration, tuple) or len(registration) != 2:
                raise ToolCompilationError(
                    f"Resource tools entry point {entry.name!r} could not load "
                    "a (Resource subclass, ResourceTools subclass) registration"
                )
            resource_type, tools_class = registration
            message = cls._registration_error(resource_type, tools_class)
            if message is not None:
                raise ToolCompilationError(f"Resource tools entry point {entry.name!r}: {message}")
            if resource_type in families:
                raise ToolCompilationError(
                    f"Duplicate resource tool family: {resource_type.__name__}"
                )
            families[resource_type] = tools_class
        return cls(families)

    def with_tools(
        self, resource_type: type[Resource], tools_class: type[ResourceTools[Resource]]
    ) -> ToolRegistry:
        """Return a catalog with an added or explicitly replaced family."""
        message = self._registration_error(resource_type, tools_class)
        if message is not None:
            raise TypeError(message)
        return ToolRegistry({**self._families, resource_type: tools_class})

    @staticmethod
    def _registration_error(
        resource_type: type[Resource], tools_class: type[ResourceTools[Resource]]
    ) -> str | None:
        if not isinstance(resource_type, type) or not issubclass(resource_type, Resource):
            return "resource_type must be a Resource subclass"
        invalid_class = "tools_class must be a concrete ResourceTools subclass"
        try:
            if (
                not isinstance(tools_class, type)
                or not issubclass(tools_class, ResourceTools)
                or isabstract(tools_class)
                or tools_class.tools is not ResourceTools.tools
                or not callable(getattr(tools_class, "context", None))
            ):
                return invalid_class
            family = getattr(tools_class, "family", None)
        except Exception:
            return invalid_class
        if not isinstance(family, str) or not RESOURCE_TOOL_PREFIX.fullmatch(family):
            return f"ResourceTools family must match {RESOURCE_TOOL_PREFIX.pattern}"
        return None

    def toolset(self, resources: ResourceBindings) -> Toolset:
        """Bind resources in input order; mapping keys are explicit tool prefixes."""
        selections: dict[
            str, tuple[ResourceTools[Resource], type[Resource], list[MethodType] | None]
        ] = {}
        pairs: Iterable[tuple[str | None, ResourceGrant]]
        if isinstance(resources, Mapping):
            if any(not isinstance(name, str) for name in resources):
                raise ToolCompilationError("Resource tool prefixes must be strings")
            if any(not RESOURCE_TOOL_PREFIX.fullmatch(name) for name in resources):
                raise ToolCompilationError(
                    f"Resource tool prefixes must match {RESOURCE_TOOL_PREFIX.pattern}"
                )
            pairs = resources.items()
        else:
            pairs = ((None, resource) for resource in resources)
        for name, grant in pairs:
            method = grant if ismethod(grant) else None
            resource = method.__self__ if method is not None else grant
            if not isinstance(resource, Resource):
                raise UnsupportedResourceError("Pass a resource handle or a bound resource method")
            resource_type = type(resource)
            adapter = self._families.get(resource_type)
            interface = resource_type
            if adapter is None:
                candidates = [family for family in self._families if isinstance(resource, family)]
                specific = [
                    family
                    for family in candidates
                    if not any(
                        other is not family and issubclass(other, family) for other in candidates
                    )
                ]
                if len(specific) > 1:
                    raise ToolCompilationError(
                        f"Ambiguous resource tool family for {resource_type.__name__}"
                    )
                if not specific:
                    label = resource_type.__name__
                    raise UnsupportedResourceError(
                        f"No tools registered for {label}. Use "
                        f"ToolRegistry.default().with_tools({label}, {label}Tools) "
                        "or pass a custom registry."
                    )
                interface = specific[0]
                adapter = self._families[interface]
            prefix = adapter.family if name is None else name
            previous = selections.get(prefix)
            if previous is not None:
                binding, _, methods = previous
                if binding.resource is not resource or methods is None or method is None:
                    raise ToolCompilationError(f"Duplicate resource tool binding '{prefix}'")
                if any(selected.__name__ == method.__name__ for selected in methods):
                    raise ToolCompilationError(f"Duplicate tool '{prefix}.{method.__name__}'")
                methods.append(method)
                continue
            try:
                binding = adapter(resource, name=prefix)
                if (
                    type(binding) is adapter
                    and binding.resource is resource
                    and binding.name == prefix
                ):
                    selections[prefix] = (binding, interface, None if method is None else [method])
                    continue
            except Exception:
                pass
            raise ToolCompilationError(
                f"Could not construct resource tools for {resource_type.__name__}"
            )
        for binding, interface, methods in selections.values():
            ResourceTools._compile(binding, interface, methods)
        return Toolset(binding for binding, _, _ in selections.values())
