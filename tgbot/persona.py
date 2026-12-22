"""The character the bot plays. Loaded from PERSONA_FILE (Markdown/text, or a character card in JSON
or PNG), from PERSONA_PROMPT, or from ``<data dir>/persona.{md,txt,json,png}``."""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings

log = logging.getLogger(__name__)

DEFAULT_FILES = ("persona.md", "persona.txt", "persona.json", "persona.png")


@dataclass(slots=True)
class Persona:
    name: str
    description: str = ""
    scenario: str = ""
    greeting: str = ""
    examples: str = ""
    extra_instructions: str = ""
    source: str = "default"
    alternate_names: list[str] = field(default_factory=list)

    def render(self, text: str, user_name: str | None = None) -> str:
        """Fill SillyTavern-style macros."""
        text = text.replace("{{char}}", self.name).replace("<BOT>", self.name)
        if user_name:
            text = text.replace("{{user}}", user_name).replace("<USER>", user_name)
        return text

    @property
    def names(self) -> list[str]:
        return [n for n in [self.name, *self.alternate_names] if n]


class PersonaError(ValueError):
    pass


def _card_from_json(data: dict[str, Any], source: str) -> Persona:
    # Character Card V2/V3 keep fields under "data"; V1 cards are flat.
    body = data.get("data") if isinstance(data.get("data"), dict) else data
    name = str(body.get("name") or "").strip()
    if not name:
        raise PersonaError(f"{source}: character card has no name")
    description = "\n\n".join(
        s for s in (str(body.get("description") or "").strip(), str(body.get("personality") or "").strip()) if s
    )
    system_prompt = str(body.get("system_prompt") or "").strip()
    if system_prompt:
        description = f"{system_prompt}\n\n{description}" if description else system_prompt
    nickname = str(body.get("nickname") or "").strip()
    return Persona(
        name=name,
        description=description,
        scenario=str(body.get("scenario") or "").strip(),
        greeting=str(body.get("first_mes") or "").strip(),
        examples=str(body.get("mes_example") or "").strip(),
        extra_instructions=str(body.get("post_history_instructions") or "").strip(),
        source=source,
        alternate_names=[nickname] if nickname else [],
    )


def _card_from_png(path: Path) -> Persona:
    from PIL import Image

    with Image.open(path) as img:
        chunks: dict[str, Any] = dict(getattr(img, "text", {}) or {})
    raw = chunks.get("ccv3") or chunks.get("chara")
    if not raw:
        raise PersonaError(f"{path.name}: PNG has no embedded character card")
    try:
        data = json.loads(base64.b64decode(raw))
    except (ValueError, json.JSONDecodeError) as exc:
        raise PersonaError(f"{path.name}: unreadable character card ({exc})") from exc
    return _card_from_json(data, path.name)


def load_file(path: Path, fallback_name: str) -> Persona:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return _card_from_png(path)
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            return _card_from_json(json.loads(text), path.name)
        except json.JSONDecodeError as exc:
            raise PersonaError(f"{path.name}: invalid JSON ({exc})") from exc
    return Persona(name=fallback_name, description=text.strip(), source=path.name)


def find_persona_file(settings: Settings) -> Path | None:
    if settings.persona_file is not None:
        path = settings.persona_file
        if not path.is_absolute():
            candidate = settings.data_dir / path
            path = candidate if candidate.exists() else path
        if not path.exists():
            raise PersonaError(f"PERSONA_FILE not found: {settings.persona_file}")
        return path
    for name in DEFAULT_FILES:
        candidate = settings.data_dir / name
        if candidate.exists():
            return candidate
    return None


def load_persona(settings: Settings, telegram_name: str | None = None) -> Persona:
    fallback_name = settings.persona_name or telegram_name or "Assistant"
    path = find_persona_file(settings)
    if path is not None:
        persona = load_file(path, fallback_name)
        if settings.persona_name:
            # An explicit name wins over the card's (lets one card power several bots).
            if persona.name != settings.persona_name:
                persona.alternate_names.append(persona.name)
            persona.name = settings.persona_name
    elif settings.persona_prompt:
        persona = Persona(name=fallback_name, description=settings.persona_prompt.strip(), source="PERSONA_PROMPT")
    else:
        persona = Persona(name=fallback_name, source="default")
        log.warning("no persona configured: set PERSONA_PROMPT or put a persona.md / character card into the data dir")
    if telegram_name and telegram_name not in persona.names:
        persona.alternate_names.append(telegram_name)
    log.info("persona loaded", extra={"persona": persona.name, "source": persona.source})
    return persona
