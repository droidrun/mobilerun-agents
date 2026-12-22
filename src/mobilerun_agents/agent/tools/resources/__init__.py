"""Adapt core resource handles to framework prompt context and agent tools."""

from .base import ResourceTools
from .credentials import CredentialTools
from .mailbox import MailboxTools
from .phone_number import PhoneNumberTools
from .proxy import ProxyTools
from .tool import Tool
from .toolset import Toolset

__all__ = [
    "CredentialTools",
    "MailboxTools",
    "PhoneNumberTools",
    "ProxyTools",
    "ResourceTools",
    "Tool",
    "Toolset",
]
