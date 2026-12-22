"""Agent configuration constants."""

DEFAULT_FAST_SYSTEM_PROMPT = "assets/prompts/fast_agent/system.jinja2"
DEFAULT_LANGFUSE_BASE_URL = "https://us.cloud.langfuse.com"
DEFAULT_MAX_STEPS = 25
CLOUD_TASK_DEFAULT_WAIT_S = 1800.0
CLOUD_TASK_RESPONSE_MARGIN_S = 60.0
CLOUD_TASK_POLL_INTERVAL_S = 2.0
CLOUD_TASK_STOP_TIMEOUT_S = 5.0
OPERATOR_ENTRY_POINT_GROUP = "mobilerun." "operators"
DEFAULT_MODELS = {
    "openai": "gpt-5-mini",
    "anthropic": "claude-sonnet-5",
    "gemini": "gemini-3.8-flash",
    "openrouter": "openai/gpt-5-mini",
}
