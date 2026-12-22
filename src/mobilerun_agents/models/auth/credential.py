"""A resolved provider credential."""

from dataclasses import dataclass, field

from pydantic import SecretStr


@dataclass(frozen=True)
class Credential:
    provider: str
    api_key: SecretStr = field(repr=False)
