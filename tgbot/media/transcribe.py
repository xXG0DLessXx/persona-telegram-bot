"""Speech to text through an OpenAI-compatible /audio/transcriptions endpoint (OpenAI, Groq, local
Whisper servers, ...). Enabled when STT_MODEL is set."""

from __future__ import annotations

import logging
import os

import openai
from openai import AsyncOpenAI

from ..config import Settings

log = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # OpenAI's upload limit


class Transcriber:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_settings(cls, settings: Settings) -> Transcriber | None:
        if not settings.stt_model:
            return None
        key = settings.stt_api_key
        if key is None and settings.stt_base_url is None and settings.llm_provider == "openai":
            key = settings.llm_api_key
        api_key = key.get_secret_value() if key else os.environ.get("OPENAI_API_KEY", "not-needed")
        client = AsyncOpenAI(api_key=api_key, base_url=settings.stt_base_url, timeout=120.0, max_retries=2)
        return cls(client, settings.stt_model)

    async def transcribe(self, data: bytes, file_name: str) -> str | None:
        if len(data) > MAX_AUDIO_BYTES:
            return None
        try:
            result = await self.client.audio.transcriptions.create(model=self.model, file=(file_name, data))
        except openai.OpenAIError as exc:
            log.warning("transcription failed: %s", exc)
            return None
        text = getattr(result, "text", None) or (result if isinstance(result, str) else "")
        return text.strip() or None
