from __future__ import annotations

import pytest

from tgbot.config import SettingError, apply_overrides, parse_setting_value
from tgbot.providers.factory import ConfigError, build_provider

from .conftest import make_settings


def test_v1_env_names_and_csv_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_TOKEN", "1:abc")
    monkeypatch.setenv("BOT_OWNERS", "12, 34")
    monkeypatch.setenv("ALLOWED_CHATS", "-100123")
    monkeypatch.setenv("SHAPESINC_SHAPE_USERNAME", "nova")
    monkeypatch.setenv("GROUP_FREE_WILL_ENABLED", "true")
    monkeypatch.setenv("ACTIVE_TOOLS", "calculator, generate_anime_image")
    from tgbot.config import Settings

    s = Settings()  # type: ignore[call-arg]
    assert s.bot_owners == [12, 34] and s.allowed_chats == [-100123]
    assert s.persona_name == "nova" and s.group_free_will_enabled
    assert s.active_tools == ["calculator", "generate_anime_image"]
    monkeypatch.setenv("ACTIVE_TOOLS", "none")
    assert Settings().active_tools == []  # type: ignore[call-arg]
    monkeypatch.setenv("ACTIVE_TOOLS", "")  # empty values mean "default" (all tools)
    monkeypatch.setenv("LLM_TEMPERATURE", "")
    s = Settings()  # type: ignore[call-arg]
    assert s.active_tools is None and s.llm_temperature is None


def test_runtime_overrides_are_typed_validated_and_filtered() -> None:
    s = apply_overrides(
        make_settings(),
        {
            "GROUP_FREE_WILL_PROBABILITY": "0.2",
            "ENABLE_TOOL_USE": "yes",
            "ACTIVE_TOOLS": "calculator,get_weather",
            "PERCHANCE_USER_KEY": "x",  # v1 key that no longer exists: ignored
            "LLM_MAX_TOKENS": "not a number",  # invalid: ignored
        },
    )
    assert s.group_free_will_probability == 0.2 and s.enable_tool_use is True
    assert s.active_tools == ["calculator", "get_weather"] and s.llm_max_tokens == 1024
    assert parse_setting_value("llm_temperature", "none") is None
    assert parse_setting_value("active_tools", "none") == [] and parse_setting_value("active_tools", "all") is None
    with pytest.raises(SettingError):
        parse_setting_value("group_free_will_probability", "1.5")
    with pytest.raises(SettingError):
        parse_setting_value("enable_tool_use", "maybe")


@pytest.mark.parametrize(
    ("provider", "extra", "expected_name", "expected_model"),
    [
        ("openai", {}, "openai", "gpt-5.4-mini"),
        ("anthropic", {}, "anthropic", "claude-opus-5-5"),
        ("gemini", {}, "gemini", "gemini-3.8-flash"),
        ("openrouter", {"llm_model": "x/y"}, "openrouter", "x/y"),
        ("custom", {"llm_base_url": "http://localhost:8080/v1", "llm_model": "m"}, "custom", "m"),
    ],
)
async def test_provider_factory(provider: str, extra: dict, expected_name: str, expected_model: str) -> None:
    p = build_provider(make_settings(llm_provider=provider, **extra))
    assert (p.name, p.model) == (expected_name, expected_model)
    await p.aclose()


def test_provider_factory_errors() -> None:
    with pytest.raises(ConfigError, match="Unknown"):
        build_provider(make_settings(llm_provider="shapes"))
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        build_provider(make_settings(llm_provider="groq"))
    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        build_provider(make_settings(llm_provider="custom", llm_model="m"))
