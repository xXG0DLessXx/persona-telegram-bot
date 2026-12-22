"""Media understanding with synthetic files generated in the test."""

from __future__ import annotations

import gzip
import io
import json
from datetime import UTC, datetime

import pytest
from PIL import Image
from telegram import Animation, Chat, Document, Message, PhotoSize, Sticker, Voice

from tgbot.media import documents, frames
from tgbot.media.extract import MediaReader, describe


def png(size: tuple[int, int] = (64, 48), color: str = "red") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def gif(frame_count: int = 10) -> bytes:
    buf = io.BytesIO()
    images = [Image.new("RGB", (20, 20), (i * 20, 0, 0)) for i in range(frame_count)]
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=50, loop=0)
    return buf.getvalue()


def video(frame_count: int = 24, fmt: str = "mp4", codec: str = "mpeg4") -> bytes:
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format=fmt) as container:
        stream = container.add_stream(codec, rate=12)
        cctx = stream.codec_context
        cctx.width, cctx.height, cctx.pix_fmt = 32, 32, "yuv420p"
        for i in range(frame_count):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (i * 10, 100, 50)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buf.getvalue()


def test_large_images_are_downscaled_to_jpeg() -> None:
    [part] = frames.image_to_parts(png((4000, 1000)), max_frames=5)
    assert part.mime_type == "image/jpeg"
    with Image.open(io.BytesIO(part.data)) as img:
        assert img.size == (frames.MAX_SIDE, 392)


def test_animated_gif_and_video_give_evenly_spaced_frames() -> None:
    assert len(frames.image_to_parts(gif(10), max_frames=4)) == 4
    parts = frames.video_to_parts(video(), max_frames=5)
    assert len(parts) == 5 and all(p.mime_type == "image/jpeg" for p in parts)
    # WebM (video stickers) usually has no frame count: sampled in one bounded pass.
    assert len(frames.video_to_parts(video(40, "webm", "libvpx"), max_frames=4)) == 4
    assert frames._evenly(10, 3) == [0, 4, 9] and frames._evenly(2, 5) == [0, 1]


def test_tgs_sticker_frames() -> None:
    lottie = {
        "v": "5.5.2", "fr": 30, "ip": 0, "op": 30, "w": 64, "h": 64, "layers": [{
            "ty": 4, "ind": 1, "ip": 0, "op": 30, "st": 0, "ks": {
                "o": {"a": 0, "k": 100}, "r": {"a": 0, "k": 0}, "p": {"a": 0, "k": [32, 32, 0]},
                "a": {"a": 0, "k": [0, 0, 0]}, "s": {"a": 0, "k": [100, 100, 100]}},
            "shapes": [{"ty": "rc", "p": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [30, 30]}, "r": {"a": 0, "k": 0}},
                       {"ty": "fl", "c": {"a": 0, "k": [1, 0, 0, 1]}, "o": {"a": 0, "k": 100}}]}],
    }  # fmt: skip
    parts = frames.tgs_to_parts(gzip.compress(json.dumps(lottie).encode()), max_frames=3)
    assert len(parts) == 3 and parts[0].mime_type == "image/png"  # stickers keep transparency


def test_documents() -> None:
    import docx

    d = docx.Document()
    d.add_paragraph("Hello from Word")
    buf = io.BytesIO()
    d.save(buf)
    assert documents.extract_text(buf.getvalue(), documents.DOCX, "a.docx") == "Hello from Word"
    assert documents.extract_text("Grüße".encode(), "text/plain", "a.txt") == "Grüße"
    assert documents.extract_text("Grüße".encode("latin-1"), "text/plain", "a.txt") == "Grüße"
    assert documents.is_document_readable("application/octet-stream", "notes.md")
    assert not documents.is_document_readable("application/zip", "x.zip")


def tg_message(**content) -> Message:
    return Message(message_id=1, date=datetime.now(UTC), chat=Chat(1, "private"), **content)


class FakeTranscriber:
    async def transcribe(self, data: bytes, file_name: str) -> str | None:
        return "see you at eight"


@pytest.fixture
def files() -> dict[str, bytes]:
    return {"photo": png(), "gif": gif(6), "doc": b"line one\nline two", "voice": b"OggS"}


def reader(files: dict[str, bytes], **kwargs) -> MediaReader:
    async def download(file_id: str) -> bytes:
        return files[file_id]

    options = {"max_bytes": 10_000_000, "max_frames": 3, "max_document_chars": 5, "vision": True, "transcriber": None}
    options.update(kwargs)
    return MediaReader(download, **options)


async def test_reader_photo_sticker_gif_document_voice(files: dict[str, bytes]) -> None:
    r = reader(files, transcriber=FakeTranscriber())
    photo = await r.read(tg_message(photo=(PhotoSize("photo", "u1", 64, 48, file_size=100),)))
    assert len(photo.images) == 1 and photo.history_text == ["[photo]"] and photo.model_text == []

    sticker = Sticker("photo", "u2", 64, 48, is_animated=False, is_video=False, type="regular", emoji="😺")
    result = await r.read(tg_message(sticker=sticker))
    assert result.history_text == ["[sticker 😺]"] and "shown as an image" in result.model_text[0]

    anim = Animation("gif", "u3", 20, 20, 1, mime_type="image/gif")
    result = await r.read(tg_message(animation=anim, document=Document("gif", "u3", mime_type="image/gif")))
    assert len(result.images) >= 3 and "frames" in result.model_text[0]

    doc = Document("doc", "u4", file_name="notes.txt", mime_type="text/plain", file_size=17)
    result = await r.read(tg_message(document=doc))
    assert result.model_text == ["[file notes.txt]\n---\nline \n[... cut off]\n---"]
    assert result.history_text == ["[file notes.txt]\nline one\nline two"]

    voice = await r.read(tg_message(voice=Voice("voice", "u5", 3)))
    assert voice.model_text == ['[voice message, transcribed: "see you at eight"]']


async def test_reader_limits_and_failures(files: dict[str, bytes]) -> None:
    big = tg_message(photo=(PhotoSize("photo", "u1", 64, 48, file_size=50_000_000),))
    assert "too large" in (await reader(files).read(big)).model_text[0]
    blind = await reader(files, vision=False).read(tg_message(photo=(PhotoSize("photo", "u1", 1, 1),)))
    assert blind.images == [] and "can't see" in blind.model_text[0]
    deaf = await reader(files).read(tg_message(voice=Voice("voice", "u5", 3)))
    assert "can't listen" in deaf.model_text[0]
    broken = await reader({"photo": b"not an image"}).read(tg_message(photo=(PhotoSize("photo", "u", 1, 1),)))
    assert broken.history_text == ["[photo]"] and "could not be opened" in broken.model_text[0]
    assert describe(tg_message(text="plain")) is None
