"""Exchange an OpenRouter browser authorization code for an API key."""

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from mobilerun_agents.errors.oauth import OAuthError


class _Key(BaseModel):
    key: SecretStr


def exchange_key(code: str, verifier: str, *, transport: httpx.BaseTransport | None = None) -> str:
    try:
        with httpx.Client(transport=transport, timeout=5, trust_env=False) as client:
            reply = client.post(
                "https://openrouter.ai/api/v1/auth/keys",
                json=dict(code=code, code_verifier=verifier, code_challenge_method="S256"),
            )
            reply.raise_for_status()
            key = _Key.model_validate_json(reply.content).key.get_secret_value().strip()
    except (OSError, httpx.HTTPError, ValidationError):
        raise OAuthError("Browser sign-in failed. Try again or use an API key.") from None
    if not key:
        raise OAuthError("No key returned by OpenRouter.")
    return key
