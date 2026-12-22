"""Agent tools for a phone number borrowed from core."""

from mobilerun_core.resources.phone_number import PhoneNumber
from pydantic import JsonValue

from mobilerun_agents.agent.tools.resources.base import ResourceTools
from mobilerun_agents.models.agent.context import ContextItem


class PhoneNumberTools(ResourceTools[PhoneNumber]):
    """Read inbound SMS and wait for codes."""

    family = "sms"

    _projections = {"messages": "_messages"}

    async def _messages(self) -> list[dict[str, JsonValue]]:
        """List inbound SMS metadata without message bodies."""
        return [
            {
                "id": message.id,
                "direction": message.direction,
                "status": message.status,
                "occurred_at": message.occurred_at.isoformat(),
            }
            for message in await self.resource.messages()
        ]

    async def context(self) -> list[ContextItem]:
        return [
            ContextItem(self.name, "phone_number", {"phone_number": self.resource.phone_number})
        ]
