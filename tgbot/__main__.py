"""Entry point: ``python -m tgbot`` runs the bot; ``python -m tgbot <command>`` runs maintenance tasks.

Commands:
  run (default)    start the bot
  check            validate the configuration and the database, then exit
  healthcheck      exit 0 if the running bot's heartbeat is fresh (used by Docker)
  drop-legacy      delete the imported v1 history table and VACUUM the database to reclaim space
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from .config import Settings
from .logging_setup import setup_logging

log = logging.getLogger("tgbot")


def _load_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]  # values come from the environment
    except ValidationError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def healthcheck(path: Path, max_age: float = 120.0) -> int:
    try:
        age = time.time() - float(path.read_text().strip())
    except (OSError, ValueError):
        return 1
    return 0 if age < max_age else 1


def check(settings: Settings) -> int:
    import asyncio

    from .persona import load_persona
    from .providers.factory import ConfigError, build_provider
    from .storage.db import Database

    async def _run() -> None:
        db = await Database.open(settings.database_path)
        await db.close()
        provider = build_provider(settings)
        await provider.aclose()
        persona = load_persona(settings)
        print(f"OK: provider={provider.name} model={provider.model} persona={persona.name} ({persona.source})")

    try:
        asyncio.run(_run())
    except (ConfigError, ValueError, OSError) as exc:
        print(f"Problem: {exc}", file=sys.stderr)
        return 1
    return 0


def drop_legacy(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS legacy_conversation_histories")
        conn.commit()
        print("Dropped legacy_conversation_histories, running VACUUM (needs free disk space ~ DB size)...")
        conn.execute("VACUUM")
    finally:
        conn.close()
    print("Done.")
    return 0


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PTB_TIMEDELTA", "1")  # durations as timedelta (the future python-telegram-bot default)
    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else "run"
    if command == "healthcheck":
        return healthcheck(Path(os.environ.get("HEARTBEAT_FILE", "/tmp/tgbot-heartbeat")))
    settings = _load_settings()
    setup_logging(settings.log_level, settings.log_format, [settings.bot_token.get_secret_value()])
    if command == "run":
        from .app import run

        run(settings)
        return 0
    if command == "check":
        return check(settings)
    if command == "drop-legacy":
        return drop_legacy(settings.database_path)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
