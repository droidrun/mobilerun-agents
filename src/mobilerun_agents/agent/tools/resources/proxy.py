"""Agent proxy tools bound to the explicitly supplied phone."""

from mobilerun_core import AsyncDevice
from mobilerun_core.resources.proxy import CloudConnectProxy, Proxy

from mobilerun_agents.agent.tools.resources.base import ResourceTools
from mobilerun_agents.models.agent.context import ContextItem


class ProxyTools(ResourceTools[Proxy]):
    """Manage a device's native proxy binding, not account ownership."""

    family = "proxy"

    _extras = {"apply": "_apply", "status": "_status"}

    async def _apply(self, device: AsyncDevice, *, replace: bool = False) -> None:
        """Apply this proxy to the selected phone; replacement must be explicit."""
        await device.set_proxy(self.resource, replace=replace)

    async def _status(self) -> str | None:
        """Read the assigned proxy's cached account status, not device routing."""
        return self.resource.status if isinstance(self.resource, CloudConnectProxy) else None

    async def context(self) -> list[ContextItem]:
        return [
            ContextItem(
                self.name,
                "proxy",
                {
                    "product": getattr(self.resource, "name", type(self.resource).__name__),
                    "country": getattr(self.resource, "country", None),
                },
            )
        ]
