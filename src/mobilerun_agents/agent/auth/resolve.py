import os

from pydantic import SecretStr

from mobilerun_agents.errors.credential_missing import CredentialMissing
from mobilerun_agents.models.auth.credential import Credential

from . import store


def key_variables(provider: str) -> tuple[str, ...]:
    """Environment key names in priority order; local Ollama needs none."""
    match provider:
        case "gemini":
            return ("GOOGLE_API_KEY", "GEMINI_API_KEY")
        case "grok":
            return ("XAI_API_KEY",)
        case "ollama":
            return ()
        case _:
            return (f"{provider.upper()}_API_KEY",)


def environment_key_variable(provider: str) -> str | None:
    return next((name for name in key_variables(provider) if os.environ.get(name)), None)


async def resolve(provider: str, api_key: str | SecretStr | None = None) -> Credential:
    provider = store.provider_name(provider)
    if api_key:
        return Credential(provider, SecretStr(api_key) if isinstance(api_key, str) else api_key)
    if env := environment_key_variable(provider):
        return Credential(provider, SecretStr(os.environ[env]))
    saved = store.load(provider)
    if saved:
        return Credential(provider, saved.api_key)
    variables = key_variables(provider)
    hint = f" or set {' or '.join(variables)}" if variables else ""
    raise CredentialMissing(
        f"No API key for {provider}: pass api_key{hint}. "
        "You can also save a key with `mobilerun agent providers add`."
    )
