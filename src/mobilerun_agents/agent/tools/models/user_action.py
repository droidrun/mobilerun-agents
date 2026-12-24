from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class UserActionRequest:
    """A request for help on the currently observed screen."""

    reason: Literal["captcha"]
    package: str | None
