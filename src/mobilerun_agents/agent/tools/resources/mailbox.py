"""Email resource projections and public context."""

from mobilerun_core import Mailbox
from pydantic import JsonValue

from mobilerun_agents.agent.tools.resources.base import ResourceTools
from mobilerun_agents.models.agent.context import ContextItem


class MailboxTools(ResourceTools[Mailbox]):
    """Restrict optional mailbox history to safe metadata."""

    family = "email"
    _projections = {"messages": "_messages"}

    async def _messages(self) -> list[dict[str, JsonValue]]:
        """List email message metadata without subjects, previews or bodies."""
        messages = await getattr(self.resource, "messages")()  # noqa: B009 - optional core method
        return [
            {
                "id": message.id,
                "mailbox_id": message.mailbox_id,
                "received_at": message.received_at.isoformat(),
                "from_address": message.from_address,
                "has_otp": message.has_otp,
            }
            for message in messages
        ]

    async def context(self) -> list[ContextItem]:
        return [ContextItem(self.name, "mailbox", {"address": self.resource.address})]
