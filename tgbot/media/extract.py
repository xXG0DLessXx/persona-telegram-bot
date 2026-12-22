"""Read what a Telegram message carries: images (and frames of animations/videos), voice, documents."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from telegram import Message as TgMessage

from ..providers.base import ImagePart
from . import documents, frames
from .transcribe import Transcriber

log = logging.getLogger(__name__)

HISTORY_DOC_CHARS = 2000


@dataclass(slots=True)
class MediaResult:
    images: list[ImagePart] = field(default_factory=list)
    # Text for the model in this turn (transcripts, document contents, notes about frames).
    model_text: list[str] = field(default_factory=list)
    # Shorter text kept in the history (no image data is ever stored).
    history_text: list[str] = field(default_factory=list)

    def extend(self, other: MediaResult) -> None:
        self.images.extend(other.images)
        self.model_text.extend(other.model_text)
        self.history_text.extend(other.history_text)


def describe(msg: TgMessage) -> str | None:
    """A short placeholder for non-text content, without downloading anything."""
    if msg.photo:
        return "[photo]"
    if msg.sticker:
        kind = "animated sticker" if msg.sticker.is_animated else "video sticker" if msg.sticker.is_video else "sticker"
        return f"[{kind} {msg.sticker.emoji or ''}]".replace(" ]", "]")
    if msg.animation:
        return "[GIF]"
    if msg.video_note:
        return "[round video message]"
    if msg.video:
        return f"[video{' ' + msg.video.file_name if msg.video.file_name else ''}]"
    if msg.voice:
        return "[voice message]"
    if msg.audio:
        title = " - ".join(p for p in (msg.audio.performer, msg.audio.title) if p) or msg.audio.file_name or ""
        return f"[audio{' ' + title if title else ''}]"
    if msg.document:
        return f"[file {msg.document.file_name or ''}]".replace(" ]", "]")
    if msg.poll:
        return f"[poll: {msg.poll.question}]"
    if msg.location:
        return f"[location {msg.location.latitude:.4f}, {msg.location.longitude:.4f}]"
    if msg.contact:
        return f"[contact {msg.contact.first_name}]"
    if msg.dice:
        return f"[{msg.dice.emoji} rolled {msg.dice.value}]"
    return None


class MediaReader:
    def __init__(
        self,
        download: Any,  # async (file_id) -> bytes
        *,
        max_bytes: int,
        max_frames: int,
        max_document_chars: int,
        vision: bool,
        transcriber: Transcriber | None,
    ) -> None:
        self.download = download
        self.max_bytes = max_bytes
        self.max_frames = max_frames
        self.max_document_chars = max_document_chars
        self.vision = vision
        self.transcriber = transcriber

    def _too_big(self, size: int | None) -> bool:
        return bool(size and size > self.max_bytes)

    async def _frames(self, fn: Any, data: bytes) -> list[ImagePart]:
        return await asyncio.to_thread(fn, data, self.max_frames)

    async def _transcribe(self, file_id: str, file_name: str, label: str, result: MediaResult) -> None:
        if self.transcriber is None:
            result.history_text.append(f"[{label}]")
            result.model_text.append(f"[{label} - you can't listen to it]")
            return
        data = await self.download(file_id)
        text = await self.transcriber.transcribe(data, file_name)
        if text:
            result.model_text.append(f'[{label}, transcribed: "{text}"]')
            result.history_text.append(f'[{label}: "{text}"]')
        else:
            result.model_text.append(f"[{label} - could not be transcribed]")
            result.history_text.append(f"[{label}]")

    async def read(self, msg: TgMessage) -> MediaResult:
        result = MediaResult()
        try:
            await self._read(msg, result)
        except Exception:
            log.exception("could not read media of message %s", msg.message_id)
            placeholder = describe(msg) or "[attachment]"
            result.model_text.append(f"{placeholder} (could not be opened)")
            result.history_text.append(placeholder)
        return result

    async def _visual(self, file_id: str, size: int | None, label: str, fn: Any, result: MediaResult) -> None:
        if not self.vision:
            result.history_text.append(f"[{label}]")
            result.model_text.append(f"[{label} - you can't see it]")
            return
        if self._too_big(size):
            result.history_text.append(f"[{label}]")
            result.model_text.append(f"[{label} - too large to look at]")
            return
        parts = await self._frames(fn, await self.download(file_id))
        result.images.extend(parts)
        result.history_text.append(f"[{label}]")
        if len(parts) > 1:
            result.model_text.append(f"[{label}: the {len(parts)} images are frames from it]")
        elif label != "photo":
            result.model_text.append(f"[{label}: shown as an image]")

    async def _read(self, msg: TgMessage, result: MediaResult) -> None:
        if msg.photo:
            photo = msg.photo[-1]
            await self._visual(photo.file_id, photo.file_size, "photo", frames.image_to_parts, result)
        if msg.sticker:
            s = msg.sticker
            emoji = f" {s.emoji}" if s.emoji else ""
            if s.is_animated:
                await self._visual(s.file_id, s.file_size, f"animated sticker{emoji}", frames.tgs_to_parts, result)
            elif s.is_video:
                await self._visual(s.file_id, s.file_size, f"video sticker{emoji}", frames.video_to_parts, result)
            else:
                await self._visual(s.file_id, s.file_size, f"sticker{emoji}", frames.image_to_parts, result)
        if msg.animation:
            a = msg.animation
            fn = frames.image_to_parts if (a.mime_type or "").startswith("image/") else frames.video_to_parts
            await self._visual(a.file_id, a.file_size, "GIF", fn, result)
        if msg.video:
            v = msg.video
            await self._visual(v.file_id, v.file_size, "video", frames.video_to_parts, result)
            if self.transcriber and not self._too_big(v.file_size):
                await self._transcribe(v.file_id, "video.mp4", "video sound", result)
        if msg.video_note:
            vn = msg.video_note
            await self._visual(vn.file_id, vn.file_size, "round video message", frames.video_to_parts, result)
            await self._transcribe(vn.file_id, "video_note.mp4", "what they said in it", result)
        if msg.voice:
            await self._transcribe(msg.voice.file_id, "voice.ogg", "voice message", result)
        if msg.audio:
            label = describe(msg) or "[audio]"
            await self._transcribe(msg.audio.file_id, msg.audio.file_name or "audio.mp3", label.strip("[]"), result)
        if msg.document:
            await self._document(msg, result)

    async def _document(self, msg: TgMessage, result: MediaResult) -> None:
        doc = msg.document
        assert doc is not None
        name = doc.file_name or "file"
        mime = doc.mime_type or ""
        if mime.startswith("image/"):
            await self._visual(doc.file_id, doc.file_size, f"image file {name}", frames.image_to_parts, result)
            return
        if mime.startswith("video/"):
            await self._visual(doc.file_id, doc.file_size, f"video file {name}", frames.video_to_parts, result)
            return
        if mime.startswith("audio/"):
            await self._transcribe(doc.file_id, name, f"audio file {name}", result)
            return
        if not documents.is_document_readable(mime, name):
            result.model_text.append(f"[file {name} - this kind of file can't be opened]")
            result.history_text.append(f"[file {name}]")
            return
        if self._too_big(doc.file_size):
            result.model_text.append(f"[file {name} - too large to read]")
            result.history_text.append(f"[file {name}]")
            return
        data = await self.download(doc.file_id)
        text = (await asyncio.to_thread(documents.extract_text, data, mime, name)).strip()
        if not text:
            result.model_text.append(f"[file {name} - no readable text]")
            result.history_text.append(f"[file {name}]")
            return
        cut = text[: self.max_document_chars]
        note = "" if len(text) <= self.max_document_chars else "\n[... cut off]"
        result.model_text.append(f"[file {name}]\n---\n{cut}{note}\n---")
        short = text[:HISTORY_DOC_CHARS] + ("…" if len(text) > HISTORY_DOC_CHARS else "")
        result.history_text.append(f"[file {name}]\n{short}")
