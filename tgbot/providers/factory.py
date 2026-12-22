"""Build a provider from settings. ``LLM_PROVIDER`` is either a native adapter (anthropic, gemini) or a preset
for the OpenAI-compatible adapter (openai, openrouter, groq, ...)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..config import Settings
from .base import Provider


@dataclass(frozen=True, slots=True)
class Preset:
    adapter: str  # openai | anthropic | gemini
    base_url: str | None
    default_model: str
    key_env: tuple[str, ...]  # env vars tried when LLM_API_KEY is not set


# default_model "" means LLM_MODEL is required (model catalogues of those hosts change too often).
PRESETS: dict[str, Preset] = {
    "openai": Preset("openai", None, "gpt-5.4-mini", ("OPENAI_API_KEY",)),
    "anthropic": Preset("anthropic", None, "claude-opus-5-5", ("ANTHROPIC_API_KEY",)),
    "gemini": Preset("gemini", None, "gemini-3.8-flash", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "openrouter": Preset("openai", "https://openrouter.ai/api/v1", "", ("OPENROUTER_API_KEY",)),
    "groq": Preset("openai", "https://api.groq.com/openai/v1", "", ("GROQ_API_KEY",)),
    "mistral": Preset("openai", "https://api.mistral.ai/v1", "mistral-large-latest", ("MISTRAL_API_KEY",)),
    "xai": Preset("openai", "https://api.x.ai/v1", "", ("XAI_API_KEY",)),
    "deepseek": Preset("openai", "https://api.deepseek.com/v1", "deepseek-chat", ("DEEPSEEK_API_KEY",)),
    "together": Preset("openai", "https://api.together.xyz/v1", "", ("TOGETHER_API_KEY",)),
    # Local / self-hosted servers: set LLM_BASE_URL and LLM_MODEL.
    "lmstudio": Preset("openai", "http://localhost:1234/v1", "local-model", ()),
    "custom": Preset("openai", None, "", ()),
}
ALIASES = {
    "openai-compatible": "custom",
    "openai_compat": "custom",
    "claude": "anthropic",
    "google": "gemini",
}


class ConfigError(ValueError):
    pass


def resolve_preset(name: str) -> tuple[str, Preset]:
    key = ALIASES.get(name, name)
    if key not in PRESETS:
        raise ConfigError(f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(sorted(PRESETS))}")
    return key, PRESETS[key]


def resolve_api_key(settings: Settings, preset: Preset) -> str | None:
    if settings.llm_api_key is not None:
        return settings.llm_api_key.get_secret_value()
    for env in preset.key_env:
        if os.environ.get(env):
            return os.environ[env]
    return None


def build_provider(settings: Settings) -> Provider:
    key, preset = resolve_preset(settings.llm_provider)
    model = settings.llm_model or preset.default_model
    if not model:
        raise ConfigError(f"LLM_MODEL must be set for LLM_PROVIDER={settings.llm_provider}.")
    base_url = settings.llm_base_url or preset.base_url
    if key == "custom" and not base_url:
        raise ConfigError("LLM_PROVIDER=custom needs LLM_BASE_URL.")
    api_key = resolve_api_key(settings, preset)
    common = {
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
        "timeout": settings.llm_timeout,
        "max_retries": settings.llm_max_retries,
        "vision": settings.llm_vision,
    }
    if preset.adapter == "anthropic":
        if not api_key:
            raise ConfigError("Anthropic needs LLM_API_KEY (or ANTHROPIC_API_KEY).")
        from .anthropic_native import AnthropicProvider

        return AnthropicProvider(**common)
    if preset.adapter == "gemini":
        if not api_key:
            raise ConfigError("Gemini needs LLM_API_KEY (or GEMINI_API_KEY).")
        from .gemini_native import GeminiProvider

        return GeminiProvider(**common)
    if key == "openai" and not api_key:
        raise ConfigError("OpenAI needs LLM_API_KEY (or OPENAI_API_KEY).")
    from .openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(name=key, **common)
