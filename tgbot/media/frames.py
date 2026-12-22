"""Turn images, GIFs, videos and stickers into a few JPEG/PNG frames a vision model can read.

Everything works on bytes in memory (no temp files in the working directory like v1)."""

from __future__ import annotations

import gzip
import io
import logging

from PIL import Image, ImageSequence

from ..providers.base import ImagePart

log = logging.getLogger(__name__)

MAX_SIDE = 1568  # larger images cost more tokens without helping much
MAX_DECODED_FRAMES = 3000  # stop decoding very long videos


def _evenly(count: int, wanted: int) -> list[int]:
    if count <= 0:
        return []
    wanted = min(wanted, count)
    if wanted == 1:
        return [0]
    return sorted({round(i * (count - 1) / (wanted - 1)) for i in range(wanted)})


def _encode(img: Image.Image) -> ImagePart:
    img = img.copy()
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        img.convert("RGBA").save(buf, format="PNG", optimize=True)
        return ImagePart(buf.getvalue(), "image/png")
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return ImagePart(buf.getvalue(), "image/jpeg")


def image_to_parts(data: bytes, max_frames: int) -> list[ImagePart]:
    """Still images become one part; animated GIF/WebP become up to ``max_frames`` parts."""
    with Image.open(io.BytesIO(data)) as img:
        frames = getattr(img, "n_frames", 1)
        if frames <= 1:
            return [_encode(img)]
        indices = set(_evenly(frames, max_frames))
        out = []
        for i, frame in enumerate(ImageSequence.Iterator(img)):
            if i in indices:
                out.append(_encode(frame.convert("RGBA")))
        return out


def video_to_parts(data: bytes, max_frames: int) -> list[ImagePart]:
    """MP4/WebM (videos, GIF animations, video stickers, round video notes) -> evenly spaced frames."""
    import av  # imported lazily: PyAV is the heaviest dependency

    out: list[ImagePart] = []
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        total = stream.frames or 0
        if total <= 0:
            # Unknown length (common for WebM): one pass, keeping an evenly thinned sample so memory stays
            # bounded at 2 * max_frames images.
            kept: list[Image.Image] = []
            stride = 1
            for index, frame in enumerate(container.decode(stream)):
                if index >= MAX_DECODED_FRAMES:
                    break
                if index % stride == 0:
                    kept.append(frame.to_image())
                    if len(kept) >= 2 * max_frames:
                        kept, stride = kept[::2], stride * 2
            return [_encode(kept[i]) for i in _evenly(len(kept), max_frames)]
        wanted = set(_evenly(total, max_frames))
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                out.append(_encode(frame.to_image()))
                if len(out) == len(wanted):
                    break
    return out


def tgs_to_parts(data: bytes, max_frames: int) -> list[ImagePart]:
    """Animated Telegram stickers (.tgs = gzipped Lottie JSON), rendered with rlottie."""
    from rlottie_python import LottieAnimation

    lottie_json = gzip.decompress(data).decode("utf-8")
    out = []
    with LottieAnimation.from_data(lottie_json) as anim:
        total = anim.lottie_animation_get_totalframe()
        for index in _evenly(total, max_frames):
            out.append(_encode(anim.render_pillow_frame(frame_num=index)))
    return out
