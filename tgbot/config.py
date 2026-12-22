"""Configuration: environment variables (one env file set per bot) plus runtime overrides from the DB.

Variable names of v1 are still accepted (BOT_TOKEN, BOT_OWNERS, GROUP_FREE_WILL_*, ...).
``SHAPESINC_SHAPE_USERNAME`` is read as a fallback for ``PERSONA_NAME``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, get_args, get_origin

from pydantic import AliasChoices, Field, SecretStr, TypeAdapter, ValidationError, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

log = logging.getLogger(__name__)

TRUE_STRINGS = {"1", "true", "t", "yes", "y", "on"}
FALSE_STRINGS = {"0", "false", "f", "no", "n", "off", ""}


def _split_csv(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


IntList = Annotated[list[int], NoDecode]
StrList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    # Empty values (``LLM_MODEL=``) mean "use the default", so example.env can list every variable.
    model_config = SettingsConfigDict(
        extra="ignore", case_sensitive=False, populate_by_name=True, env_ignore_empty=True
    )

    # --- Telegram ---------------------------------------------------------------------------------
    bot_token: SecretStr = Field(validation_alias=AliasChoices("BOT_TOKEN", "TELEGRAM_TOKEN"))
    bot_owners: IntList = Field(default_factory=list)
    allowed_users: IntList = Field(default_factory=list)
    allowed_chats: IntList = Field(default_factory=list)
    notify_owner_on_error: bool = True
    ignore_old_messages_on_startup: bool = False
    separate_topic_histories: bool = False
    reply_quote_in_groups: bool = True
    show_tool_status: bool = True

    # --- Group behaviour -------------------------------------------------------------------------
    group_free_will_enabled: bool = False
    group_free_will_probability: float = Field(default=0.05, ge=0.0, le=1.0)
    group_free_will_context_messages: int = Field(default=5, ge=1, le=100)
    respond_to_name: bool = False

    # --- Storage ----------------------------------------------------------------------------------
    database_path: Path = Path("data/bot_database.db")
    history_max_messages: int = Field(default=40, ge=2, le=500)
    history_max_chars: int = Field(default=24000, ge=1000)
    history_retention: int = Field(default=1000, ge=50)
    summary_enabled: bool = True
    memory_enabled: bool = True

    # --- Character --------------------------------------------------------------------------------
    persona_name: str | None = Field(
        default=None, validation_alias=AliasChoices("PERSONA_NAME", "SHAPESINC_SHAPE_USERNAME")
    )
    persona_prompt: str | None = None
    persona_file: Path | None = None
    timezone: str = "UTC"

    # --- LLM --------------------------------------------------------------------------------------
    llm_provider: str = "openai"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=16)
    llm_timeout: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_vision: bool = True
    summary_model: str | None = None

    # --- Tools ------------------------------------------------------------------------------------
    enable_tool_use: bool = False
    # None = every available tool ("all" or unset); [] = none ("none").
    active_tools: Annotated[list[str] | None, NoDecode] = None
    searxng_url: str | None = None
    brave_search_api_key: SecretStr | None = None

    # Image generation (OpenAI-compatible images API). Enabled when IMAGE_MODEL is set.
    image_model: str | None = None
    image_base_url: str | None = None
    image_api_key: SecretStr | None = None
    image_size: str = "1024x1024"

    # Speech to text (OpenAI-compatible /audio/transcriptions). Enabled when STT_MODEL is set.
    stt_model: str | None = None
    stt_base_url: str | None = None
    stt_api_key: SecretStr | None = None

    # --- Limits -----------------------------------------------------------------------------------
    rate_limit_user_per_minute: int = Field(default=8, ge=0)
    rate_limit_chat_per_minute: int = Field(default=20, ge=0)
    max_media_mb: float = Field(default=20.0, gt=0)
    max_document_chars: int = Field(default=30000, ge=1000)
    max_frames: int = Field(default=5, ge=1, le=16)

    # --- Ops --------------------------------------------------------------------------------------
    log_level: str = "INFO"
    log_format: str = "text"  # text | json
    heartbeat_file: Path = Path("/tmp/tgbot-heartbeat")

    @field_validator("bot_owners", "allowed_users", "allowed_chats", mode="before")
    @classmethod
    def _csv_ints(cls, value: Any) -> Any:
        return _split_csv(value) or []

    @field_validator("active_tools", mode="before")
    @classmethod
    def _csv_tools(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() == "all":
            return None
        if isinstance(value, str) and value.strip().lower() == "none":
            return []
        return _split_csv(value)

    @field_validator(
        "persona_name",
        "persona_prompt",
        "llm_base_url",
        "llm_model",
        "summary_model",
        "searxng_url",
        "image_model",
        "image_base_url",
        "stt_model",
        "stt_base_url",
        "persona_file",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_api_key", "brave_search_api_key", "image_api_key", "stt_api_key", mode="before")
    @classmethod
    def _empty_secret(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _lower(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @property
    def data_dir(self) -> Path:
        return self.database_path.parent

    def is_owner(self, user_id: int | None) -> bool:
        return user_id is not None and user_id in self.bot_owners


# Settings the owner may change at runtime with /setsetting. Values are persisted in ``bot_settings``
# and applied on top of the environment at every start (same behaviour as v1).
RUNTIME_SETTINGS: frozenset[str] = frozenset(
    {
        "allowed_users",
        "allowed_chats",
        "notify_owner_on_error",
        "separate_topic_histories",
        "reply_quote_in_groups",
        "show_tool_status",
        "group_free_will_enabled",
        "group_free_will_probability",
        "group_free_will_context_messages",
        "respond_to_name",
        "history_max_messages",
        "summary_enabled",
        "memory_enabled",
        "llm_model",
        "llm_temperature",
        "llm_max_tokens",
        "llm_vision",
        "enable_tool_use",
        "active_tools",
        "rate_limit_user_per_minute",
        "rate_limit_chat_per_minute",
        "timezone",
    }
)

SECRET_MARKERS = ("token", "key", "secret", "cookie", "password")


def is_secret_setting(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in SECRET_MARKERS)


class SettingError(ValueError):
    pass


def _parse_scalar(annotation: Any, raw: str) -> Any:
    text = raw.strip()
    if annotation is bool:
        lowered = text.lower()
        if lowered in TRUE_STRINGS:
            return True
        if lowered in FALSE_STRINGS:
            return False
        raise SettingError(f"'{raw}' is not a boolean (use true/false)")
    if annotation is int:
        return int(text)
    if annotation is float:
        return float(text)
    if annotation is str:
        return text
    raise SettingError(f"unsupported type {annotation!r}")


def parse_setting_value(name: str, raw: str) -> Any:
    """Parse a string (from the DB or a command) into the typed value of a Settings field."""
    field = Settings.model_fields.get(name)
    if field is None:
        raise SettingError(f"unknown setting '{name}'")
    annotation = field.annotation
    args = [a for a in get_args(annotation) if a is not type(None)]
    optional = type(None) in get_args(annotation)
    is_list = get_origin(annotation) is list or bool(args and get_origin(args[0]) is list)
    if is_list:
        lowered = raw.strip().lower()
        if lowered in {"", "none"}:
            return []
        if optional and lowered == "all":
            return None
        inner = get_args(annotation if get_origin(annotation) is list else args[0])[0]
        return [_parse_scalar(inner, part) for part in _split_csv(raw)]
    if optional and raw.strip().lower() in {"", "none", "null"}:
        return None
    target = args[0] if args else annotation
    try:
        value = _parse_scalar(target, raw)
    except ValueError as exc:
        raise SettingError(f"invalid value for {name}: {exc}") from exc
    # Re-validate constraints (ge/le) through pydantic.
    if field.metadata:
        try:
            TypeAdapter(Annotated[annotation, *field.metadata]).validate_python(value)
        except ValidationError as exc:
            raise SettingError(f"invalid value for {name}: {exc.errors()[0]['msg']}") from exc
    return value


def format_setting_value(value: Any) -> str:
    if isinstance(value, list | set | tuple):
        return ",".join(str(v) for v in value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def apply_overrides(settings: Settings, overrides: dict[str, str]) -> Settings:
    """Return a copy of ``settings`` with DB overrides applied. Unknown or invalid keys are skipped."""
    updates: dict[str, Any] = {}
    for key, raw in overrides.items():
        name = key.lower()
        if name not in RUNTIME_SETTINGS:
            log.info("ignoring stored setting %s (not changeable at runtime in v2)", key)
            continue
        try:
            updates[name] = parse_setting_value(name, raw)
        except SettingError as exc:
            log.warning("ignoring stored setting %s: %s", key, exc)
    return settings.model_copy(update=updates) if updates else settings


class SettingsHolder:
    """Mutable reference to the current (immutable) Settings object."""

    def __init__(self, settings: Settings) -> None:
        self.current = settings

    def set(self, name: str, value: Any) -> None:
        self.current = self.current.model_copy(update={name: value})
