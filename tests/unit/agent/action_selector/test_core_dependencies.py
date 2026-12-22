import importlib.metadata
from importlib import import_module

from packaging.requirements import Requirement


def test_basic_providers_are_unconditional_dependencies():
    requirements = [Requirement(value) for value in importlib.metadata.requires("mobilerun-agents")]
    for package in ("typesafe-sdk", "anthropic", "llama-index-llms-anthropic", "openai"):
        requirement = next(item for item in requirements if item.name == package)
        assert requirement.marker is None
    extras = importlib.metadata.metadata("mobilerun-agents").get_all("Provides-Extra")
    assert set(extras) == {"dev", "langfuse"}


def test_core_provider_imports():
    for module in ("anthropic", "typesafe_sdk", "llama_index.llms.anthropic"):
        import_module(module)
    assert import_module("llama_index.llms.anthropic").Anthropic
