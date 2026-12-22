"""Agent-owned settings, read fresh at call time using exact environment field names."""

import re
from pathlib import Path
from typing import get_args

from openai.types.chat.completion_create_params import CompletionCreateParamsBase
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from pydantic import SecretStr
from pydantic_core.core_schema import ErrorType
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parents[1]

_AGENT_SECTIONS = {
    "agent",
    "llm_profiles",
    "tools",
    "external_agents",
    "tracing",
    "mcp",
    "safe_execution",
}
_LEGACY_LOGGING = {"save_trajectory", "trajectory_path", "rich_text", "trajectory_gifs"}
_COORDINATE_DEFAULTS = {"click_at", "click_area", "long_press_at"}
_PROVIDER_RENAMES = {"googlegenai": "gemini", "openailike": "openai_like"}
_TOOL_RENAMES = {
    "click": "tap_element",
    "click_at": "tap",
    "open_app": "start_app",
    "system_button": "key",
    "type_secret": "vault__type_secret",
}

SCREEN_CHANGE = {True: "screen changed", False: "screen unchanged", None: "screen change unknown"}
COORDINATE_GRID = 48
NATIVE_BLOCK_FORMAT = "llama-index/content-block"
RESOURCE_TOOL_PREFIX = re.compile(r"[a-z][a-z0-9_]{0,31}")

# Mobilerun's loader checks this version on plugin entry modules.
PLUGIN_API_VERSION = 1

# CLI menu and option tables.
AGENT_COMMANDS = {
    "auth": "Manage API keys for the local agent.",
    "configure": "Choose setups for the local agent.",
    "list": "List cloud tasks.",
    "plugins": "List or validate operator plugins.",
    "profiles": "Manage local agent model profiles.",
    "providers": "Manage local agent provider credentials.",
    "run": "Run an agent in the cloud or locally.",
    "status": "Show a cloud task's state and results.",
    "stop": "Stop a cloud task.",
    "trajectory": "Show a cloud task's trajectory.",
}
VISION_MODES = ["off", "on", "only"]
REASONING_LEVELS = ["low", "medium", "high"]
LOCAL_OPTIONS = {
    "agent_config": "--agent-config",
    "setup": "--setup",
    "operator_name": "--operator",
    "mask": "--mask",
    "device_config": "--config",
    "device_android": "--android",
    "device_ios": "--ios",
    "device_remote": "--remote",
}
CLOUD_OPTIONS = {
    "model": "--model",
    "reasoning": "--reasoning/--no-reasoning",
    "timeout": "--timeout",
    "base_url": "--base-url",
}

# Agent configuration and credentials.
LEGACY_IMPORTED = "_legacy_imported"
PROVIDER_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}")
CREDENTIAL_MESSAGE = "Profiles cannot contain credentials; use `mobilerun agent providers add`."
BASE_URL_MESSAGE = (
    "Profile base URL must not contain userinfo, a query string, or a fragment; "
    "use `mobilerun agent providers add` for credentials."
)
PROVIDER_KINDS = {
    "anthropic": "llm",
    "deepseek": "llm",
    "gemini": "llm",
    "grok": "llm",
    "minimax": "llm",
    "ollama": "llm",
    "openai": "llm",
    "openai_like": "llm",
    "openrouter": "llm",
    "typesafe": "decision",
    "zai": "llm",
}
PROVIDERS = sorted(PROVIDER_KINDS)
DEFAULT_TOKEN_LIMIT = 50_000
MEMORY_BLOCKS = {
    "executor": ("setup", "goal", "last_step", "progress", "app_cards"),
    "planner": ("setup", "goal", "last_subgoal", "subgoal_history"),
}

# Tool calls and request diagnostics.
DEFAULT_DECISION_TIMEOUT = 120
OPEN_TAG = "<function_calls>"
CLOSE_TAG = "</function_calls>"
PARAM_RE = re.compile(
    r"""(<parameter\s+name=(?:"[^"]*"|'[^']*')\s*>)(.*?)(</parameter>)""",
    re.DOTALL,
)
PARAM_OPEN_RE = re.compile(r"<parameter(?=[\s>/])")
DSML_MARKUP_PATTERN = r"(?:<|＜)\s*[/／]?\s*｜+DSML｜+"
TOOL_CALL_MARKUP_RE = re.compile(
    r"(?:<|＜)\s*[/／]?\s*(?:function_calls?|tool_calls?|invoke|parameter)\b"
    r"|" + DSML_MARKUP_PATTERN,
    re.IGNORECASE,
)
CANONICAL_BLOCK_TAGS = ("<invoke", "</invoke", "<parameter", "</parameter")
REQUEST_FIELDS = (
    ResponseCreateParamsBase.__annotations__.keys()
    | CompletionCreateParamsBase.__annotations__.keys()
)
BAD_REQUEST_TAGS = frozenset(
    {
        "invalid_request_error",
        "invalid_value",
        "invalid_type",
        "invalid_parameter",
        "unsupported_parameter",
        "unsupported_value",
        "missing_required_parameter",
        "invalid_json_schema",
        "model_not_found",
        "context_length_exceeded",
    }
)
BUILTIN_ERROR_TYPES = frozenset(get_args(ErrorType))
SAFE_MESSAGES = {
    "assertion_error": "Assertion failed",
    "bytes_invalid_encoding": "Data has invalid encoding",
    "datetime_object_invalid": "Invalid datetime object",
    "get_attribute_error": "Error extracting attribute",
    "iteration_error": "Error iterating over input",
    "mapping_type": "Input should be a valid mapping",
    "no_such_attribute": "Unknown attribute",
    "timezone_offset": "Invalid timezone offset",
    "union_tag_invalid": "Input tag does not match any expected tag",
    "uuid_parsing": "Input should be a valid UUID",
    "value_error": "Value error",
}
CLOUD_OPTION_ERRORS = {
    "bool_type": "must be a boolean",
    "int_type": "must be an integer",
    "float_type": "must be a number",
    "string_type": "must be a string",
}

# The model sees a closed subset with stricter options than the Python facade.
NATIVE_NAMES = (
    "tap",
    "tap_element",
    "swipe",
    "drag",
    "type",
    "key",
    "wait",
    "start_app",
    "stop_app",
    "list_apps",
    "open_deep_link",
)
NATIVE_FIELDS = {
    "swipe": ("x1", "y1", "x2", "y2", "ms"),
    "type": ("text", "clear"),
    "stop_app": ("app_id",),
    "list_apps": ("include_system_apps",),
    "open_deep_link": ("deep_link",),
}
NATIVE_DESCRIPTIONS = {
    "tap_element": "Tap an element by its displayed index.",
    "swipe": "Swipe between two screen points.",
    "wait": "Wait for the screen to finish loading or changing.",
    "stop_app": "Stop a running app without clearing its data.",
    "open_deep_link": "Open an HTTP or HTTPS URL on the phone.",
}


class _Environment(BaseSettings):
    model_config = SettingsConfigDict(
        case_sensitive=True,
        extra="ignore",
        env_file=None,
        secrets_dir=None,
        use_attribute_docstrings=True,
    )


class AgentSettings(_Environment):
    MOBILERUN_FINALIZE_TELEMETRY_SECONDS: float = 10.0
    """Finalize telemetry seconds."""

    MOBILERUN_OLLAMA_DEFAULT_CONTEXT_WINDOW: int = 32768
    """Ollama default context window."""

    MOBILERUN_MINIMAX_BASE_URL_GLOBAL: str = "https://api.minimax.io/v1"
    """Minimax base url global."""

    MOBILERUN_DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    """Deepseek base url."""

    MOBILERUN_ZAI_BASE_URL: str = "https://api.z.ai/api/paas/v4"
    """Zai base url."""

    MOBILERUN_OLLAMA_BASE_URL: str = "http://localhost:11434"
    """Ollama base url."""

    MOBILERUN_GROK_BASE_URL: str = "https://api.x.ai/v1"
    """Grok base url."""

    PHOENIX_URL: str = "http://0.0.0.0:6006"
    """Phoenix url."""

    PHOENIX_PROJECT_NAME: str = ""
    """Phoenix tracing project name."""

    LANGFUSE_HOST: str | None = None
    """Langfuse host."""

    LANGFUSE_BASE_URL: str | None = None
    """Langfuse base url."""


class AgentSecrets(_Environment):
    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    """Langfuse public key."""

    LANGFUSE_SECRET_KEY: SecretStr | None = None
    """Langfuse secret key."""


def get_agent_settings() -> AgentSettings:
    return AgentSettings()


def get_agent_secrets() -> AgentSecrets:
    return AgentSecrets()
