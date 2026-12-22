"""Provider adapter catalog and selector defaults."""

from llama_index.llms.anthropic import Anthropic
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.llms.ollama import Ollama

from mobilerun_agents.config.settings import get_agent_settings
from mobilerun_agents.models.selection.provider import Capabilities, ModelEntry

from .adapters.chat import _Chat
from .adapters.compatible_responses import _CompatibleResponses
from .adapters.deepseek import _DeepSeek
from .adapters.responses import _Responses
from .adapters.router import _Router

_settings = get_agent_settings()
_responses = Capabilities(tool_call_format="responses")
MODELS: dict[str, ModelEntry] = {
    "openai": ModelEntry(_Responses, _responses, vision_default=True),
    "anthropic": ModelEntry(
        Anthropic,
        Capabilities(max_image_side=1568, image_token_limit=1568),
        vision_default=True,
    ),
    "gemini": ModelEntry(GoogleGenAI, vision_default=True),
    "ollama": ModelEntry(
        Ollama,
        kwargs={
            "base_url": _settings.MOBILERUN_OLLAMA_BASE_URL,
            "context_window": _settings.MOBILERUN_OLLAMA_DEFAULT_CONTEXT_WINDOW,
        },
    ),
    "openrouter": ModelEntry(_Router),
    "openai_like": ModelEntry(_Chat, kwargs={"is_chat_model": True}),
    "deepseek": ModelEntry(
        _DeepSeek,
        Capabilities("chat_completions"),
        {
            "api_base": _settings.MOBILERUN_DEEPSEEK_BASE_URL,
            "is_chat_model": True,
            "is_function_calling_model": True,
        },
    ),
    "minimax": ModelEntry(
        _Chat,
        kwargs={"is_chat_model": True, "api_base": _settings.MOBILERUN_MINIMAX_BASE_URL_GLOBAL},
    ),
    "zai": ModelEntry(
        _Chat,
        kwargs={"is_chat_model": True, "api_base": _settings.MOBILERUN_ZAI_BASE_URL},
    ),
    "grok": ModelEntry(
        _CompatibleResponses,
        _responses,
        {"api_base": _settings.MOBILERUN_GROK_BASE_URL},
    ),
}
