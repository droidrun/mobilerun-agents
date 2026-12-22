"""Provider adapter."""

from .chat import _Chat


class _DeepSeek(_Chat):
    """Distinguish this native-tool provider from generic OpenAI-compatible chat."""
